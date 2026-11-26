# Phase 3: Static Cell Features (OpenStreetMap + ACS + Community Areas)

**Depends on (Phase 2):** `data/processed/cells.parquet`, `src/config.py`, `src/geo.py`
**Gate to start:** `python checks\check_phase2.py` prints `PHASE 2 PASSED`
**Produces for later phases:** `data/processed/cell_static.parquet` (Phases 4, 5, 7, 9)
**Rubric:** Dataset and preprocessing (8). This phase also gives the "points of interest, industrial proximity, population density" node properties of the statement.

## Run the implemented phase

From the project root with the virtual environment active, install the pinned development dependencies and download the raw inputs when needed.

```bash
python -m pip install -r requirements-dev.txt
curl -fL 'https://data.cityofchicago.org/resource/igwz-8jzy.geojson' -o data/raw/community_areas.geojson
curl -fLG 'https://data.cityofchicago.org/resource/t68z-cikk.csv' --data-urlencode '$select=acs_year,community_area,total_population' -o data/raw/acs_community_areas.csv
curl -fL 'https://download.bbbike.org/osm/bbbike/Chicago/Chicago.osm.pbf' -o data/raw/chicago.osm.pbf
python checks/check_phase2.py
python -m src.static
python checks/check_phase3.py
```

The implemented build uses the local Chicago OpenStreetMap extract so it can run without Overpass. Save the extract to reproduce the same snapshot. Libosmium reads the tagged places, and OSMnx builds the driving network from the PBF. The build clips road geometries to the municipal boundary, counts each physical edge once, and assigns each resulting segment by its midpoint.

The Chicago ACS download identifies its 77 areas by name. The build validates the name join and uses the most recent ACS year in the downloaded file. The current file contains the 2019–2023 five-year estimates. Cell centers are assigned to the nearest community-area polygon in UTM coordinates. When polygons tie, the lower area ID wins. The report records how many cell centers fall outside their assigned polygon and how many cells have no graph path to industrial land.

The build writes `data/processed/cell_static.parquet` and `data/processed/static_report.txt`. The check writes `reports/phase3_gate.txt`.

## What you build

One row per node cell with these columns (none of them contain crime counts, so they cannot leak the target):

| Column | Meaning | Source |
|---|---|---|
| `community_area` | One of the 77 community areas the cell centre is in | Community Areas boundaries |
| `pop_density` | Community-area population divided by its area (people per km2) | ACS + boundaries |
| `n_school`, `n_hospital`, `n_bar` | Counts of places inside the cell (bars include pubs and nightclubs) | OpenStreetMap |
| `n_industrial` | Number of industrial land-use features inside the cell | OpenStreetMap |
| `road_km` | Total driving-road length with its midpoint inside the cell | OpenStreetMap |
| `industrial_hops` | Distance in cell hops to the nearest cell with industrial land | computed on the grid graph |

**Fairness note for the report.** Only density and places are used. Race and other demographic composition columns in the ACS file are deliberately ignored.

## Original design notes

The remaining examples show the original Overpass design. The runnable implementation and source commands above reflect the verified input schemas and the local OSM workflow.

### Step 1: Download the boundary and ACS tables

Open each page in your browser, click **Export**, and save into `data/raw/`:

1. Community area boundaries: https://data.cityofchicago.org/d/igwz-8jzy, Export as **GeoJSON**, save as `data/raw/community_areas.geojson`.
2. ACS 5-Year Data by Community Area: https://data.cityofchicago.org/api/views/t68z-cikk (the catalog page lets you export CSV), save as `data/raw/acs_community_areas.csv`.

If the second link does not open, search "ACS 5 Year Data by Community Area" on https://data.cityofchicago.org. The CMAP Community Data Snapshots are a backup source for population.

**Check the column names before running anything:**

```powershell
python -c "import pandas as pd; print(list(pd.read_csv('data/raw/acs_community_areas.csv').columns))"
python -c "import geopandas as gpd; print(list(gpd.read_file('data/raw/community_areas.geojson').columns))"
```

The script below looks for common names (for example `area_numbe` or `Community Area`, and a column containing "total" and "pop"). If it cannot find them it stops and prints the real column names. Then edit the `pick(...)` option lists, or set `POP_COL` by hand.

## Step 2: Create `src/static.py`

```python
import h3
import networkx as nx
import numpy as np
import pandas as pd
import geopandas as gpd
import osmnx as ox

from src.config import RAW, PROC, H3_RES
from src.geo import build_adjacency

PLACE = "Chicago, Illinois, USA"
BOUNDARY_FILE = RAW / "community_areas.geojson"
ACS_FILE = RAW / "acs_community_areas.csv"
POP_COL = None          # set to the exact ACS column name if auto-detection fails
UTM = 26916             # metric CRS for Chicago (UTM zone 16N)


def pick(cols, options):
    """Return the real column whose lower-case name matches one of the options."""
    low = {c.lower().strip(): c for c in cols}
    for o in options:
        if o in low:
            return low[o]
    raise KeyError(f"None of {options} found. Columns are: {list(cols)}")


def community_areas():
    ca = gpd.read_file(BOUNDARY_FILE)
    if ca.crs is None:
        ca = ca.set_crs(4326)
    idc = pick(ca.columns, ["area_numbe", "area_num_1", "area_number",
                            "community_area", "community area"])
    ca["ca_id"] = pd.to_numeric(ca[idc]).astype(int)
    ca = ca.to_crs(UTM)
    ca["area_km2"] = ca.geometry.area / 1e6
    return ca[["ca_id", "area_km2", "geometry"]]


def acs_population():
    acs = pd.read_csv(ACS_FILE)
    year_cols = [c for c in acs.columns if "year" in c.lower()]
    if year_cols:                                   # keep the latest ACS year only
        acs = acs[acs[year_cols[0]] == acs[year_cols[0]].max()]
    idc = pick(acs.columns, ["community area", "community_area",
                             "community area number", "area_number"])
    pop = POP_COL or next((c for c in acs.columns
                           if "total" in c.lower() and "pop" in c.lower()), None)
    if pop is None:
        raise KeyError(f"Set POP_COL. ACS columns are: {list(acs.columns)}")
    out = pd.DataFrame({"ca_id": pd.to_numeric(acs[idc], errors="coerce"),
                        "population": pd.to_numeric(acs[pop], errors="coerce")})
    return out.dropna().astype({"ca_id": int}).drop_duplicates("ca_id")


def assign_community_area(cells, ca):
    pts = gpd.GeoDataFrame(cells[["cell"]],
                           geometry=gpd.points_from_xy(cells["lng"], cells["lat"]),
                           crs=4326).to_crs(UTM)
    j = gpd.sjoin_nearest(pts, ca[["ca_id", "geometry"]], how="left")
    return j.drop_duplicates("cell")[["cell", "ca_id"]]


def osm_place_counts():
    tags = {"amenity": ["school", "hospital", "bar", "pub", "nightclub"],
            "landuse": ["industrial"]}
    feats = ox.features_from_place(PLACE, tags=tags)
    pts = feats.geometry.representative_point()
    amen = feats["amenity"] if "amenity" in feats else pd.Series(None, index=feats.index)
    land = feats["landuse"] if "landuse" in feats else pd.Series(None, index=feats.index)
    k = pd.DataFrame({"x": pts.x.values, "y": pts.y.values,
                      "n_school": (amen == "school").values,
                      "n_hospital": (amen == "hospital").values,
                      "n_bar": amen.isin(["bar", "pub", "nightclub"]).values,
                      "n_industrial": (land == "industrial").values})
    k["cell"] = [h3.latlng_to_cell(y, x, H3_RES) for x, y in zip(k["x"], k["y"])]
    return k.groupby("cell")[["n_school", "n_hospital", "n_bar", "n_industrial"]].sum()


def osm_road_km():
    G = ox.graph_from_place(PLACE, network_type="drive")
    edges = ox.graph_to_gdfs(G, nodes=False).reset_index(drop=True)
    mid = edges.to_crs(UTM).geometry.interpolate(0.5, normalized=True)
    mid = gpd.GeoSeries(mid, crs=UTM).to_crs(4326)
    edges["cell"] = [h3.latlng_to_cell(p.y, p.x, H3_RES) for p in mid]
    return (edges.groupby("cell")["length"].sum() / 1000).rename("road_km")


def industrial_hops(static):
    adj = build_adjacency(list(static["cell"]))
    Gc = nx.Graph()
    Gc.add_nodes_from(static["cell"])
    for c, nbrs in adj.items():
        for n in nbrs:
            Gc.add_edge(c, n)
    src = list(static.loc[static["n_industrial"] > 0, "cell"])
    assert src, "no industrial cells found; check the OSM download"
    dist = nx.multi_source_dijkstra_path_length(Gc, src)      # unit weights = hops
    hops = static["cell"].map(dist)
    return hops.fillna(hops.max() + 1)      # cells cut off from the grid: farthest + 1


def main():
    cells = pd.read_parquet(PROC / "cells.parquet")
    ca = community_areas()
    acs = acs_population()

    static = cells.merge(assign_community_area(cells, ca), on="cell", how="left")
    ca_info = ca[["ca_id", "area_km2"]].merge(acs, on="ca_id", how="left")
    ca_info["pop_density"] = ca_info["population"] / ca_info["area_km2"]
    static = static.merge(ca_info[["ca_id", "pop_density"]], on="ca_id", how="left")
    static = static.rename(columns={"ca_id": "community_area"})

    print("downloading OSM places (a few minutes the first time, then cached)...")
    static = static.merge(osm_place_counts(), on="cell", how="left")
    print("downloading OSM road network...")
    static = static.merge(osm_road_km(), on="cell", how="left")

    for c in ["n_school", "n_hospital", "n_bar", "n_industrial", "road_km"]:
        static[c] = static[c].fillna(0)
    static["pop_density"] = static["pop_density"].fillna(static["pop_density"].median())
    static["industrial_hops"] = industrial_hops(static)

    static.to_parquet(PROC / "cell_static.parquet", index=False)
    print(static.describe().round(2).T)
    print("Saved cell_static.parquet:", len(static), "cells")


if __name__ == "__main__":
    main()
```

## Step 3: Run it

```powershell
python -m src.static
```

The OSM downloads can take 2 to 10 minutes and need internet (osmnx caches them in a `cache` folder, so a rerun is fast). If your campus network blocks it, use a hotspot.

## Step 4: Gate check, create `checks/check_phase3.py`

```python
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))   # lets the check import src/ and splits.py
import pandas as pd

s = pd.read_parquet("data/processed/cell_static.parquet")
cells = pd.read_parquet("data/processed/cells.parquet")
cols = ["pop_density", "n_school", "n_hospital", "n_bar", "n_industrial", "road_km", "industrial_hops"]

assert set(s["cell"]) == set(cells["cell"]) and s["cell"].is_unique
assert s[cols].isna().sum().sum() == 0, s[cols].isna().sum()
assert (s["pop_density"] > 0).all()
assert s["n_industrial"].sum() > 0 and s["n_school"].sum() > 0
assert s["community_area"].between(1, 77).all()
print(s[cols].describe().round(1).T)
print("PHASE 3 PASSED")
```

```powershell
python checks\check_phase3.py
```

Sanity values: total schools in the city should be in the hundreds, `n_bar` in the hundreds to low thousands, `pop_density` between a few hundred and about 20,000 people per km2.

## Be ready to explain (viva)

- **Why is population density the same for all cells in a community area?** The ACS publishes figures per community area, not per hexagon. It is an estimate, which goes in the limitations section.
- **Why do we compute `industrial_hops` on the grid graph?** It is breadth-first distance on the same hexagon graph the patrol allocator uses, so "distance" means the same thing everywhere in the project.
- **Why no race or income columns?** Predictive policing can reinforce bias; using demographic composition as a predictor would encode it. Density and places describe the environment, not the residents.
- **Why do OSM counts contain no crime information?** They are geography. This is what keeps K-Means (Phase 4) clean of the target.

## Report text to save
Source table (4 sources, links, access date), how each column is computed, the ACS estimate caveat, the fairness decision, the `describe()` output.

## Common errors
- `KeyError: None of [...] found. Columns are: [...]`: copy the real column name into the `pick` option list (or `POP_COL`).
- `sjoin_nearest` import or rtree errors: `pip install rtree pyogrio` (or `pip install -U geopandas`).
- OSM `InsufficientResponseError` for a tag: remove that tag from `tags` and set the count to 0 for it.
- Very slow download: you can set `network_type="drive"` to `"drive_service"`, or skip roads by setting `road_km = 0` and remove it from the feature list in Phases 4 and 5.
