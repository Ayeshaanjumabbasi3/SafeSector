"""Export the compact, self-contained data used by the Streamlit app."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import osmium
import pandas as pd
import shapely
from shapely.geometry import mapping

from clean_data import REPORT, load_boundary
from fetch_data import CITY_BOUNDARY
from src.config import MODELS, PROC, RAW, REPORTS, ROOT
from src.features import FEATURE_FILE, TABLE_FILE, attach_observed_context
from verify_data import read_counts


MAJOR_HIGHWAYS = {"motorway", "trunk", "primary", "secondary", "tertiary"}


def major_road_paths():
    boundary = load_boundary(CITY_BOUNDARY)
    factory = osmium.geom.WKBFactory()
    source = RAW / "chicago.osm.pbf"
    reader = (osmium.FileProcessor(source).with_locations()
              .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
              .with_filter(osmium.filter.KeyFilter("highway")))
    paths = []
    for way in reader:
        if way.tags.get("highway", "").removesuffix("_link") not in MAJOR_HIGHWAYS:
            continue
        try:
            line = shapely.from_wkb(factory.create_linestring(way))
        except (osmium.InvalidLocationError, RuntimeError):
            continue
        if not boundary.intersects(line):
            continue
        if not boundary.covers(line):
            line = boundary.intersection(line)
        for part in shapely.get_parts(line):
            if part.geom_type == "LineString" and not part.is_empty:
                coordinates = np.round(np.asarray(part.simplify(0.00006).coords), 5).tolist()
                if len(coordinates) > 1 and len(set(map(tuple, coordinates))) > 1:
                    paths.append(coordinates)
    if not paths:
        raise ValueError("The source extract yielded no major Chicago road paths.")
    return pd.DataFrame({"path": paths})


def metadata(table):
    area_source = json.loads((RAW / "community_areas.geojson").read_text(encoding="utf-8"))
    areas = {}
    for feature in area_source["features"]:
        properties = feature["properties"]
        areas[str(int(properties["area_numbe"]))] = properties["community"].title()
    if set(areas) != {str(i) for i in range(1, 78)}:
        raise ValueError("Expected Chicago's 77 official community-area names.")
    split_rows = []
    for split in ("train", "val", "test", "unlabeled"):
        dates = table.loc[table["split"].eq(split), "week_start"]
        split_rows.append({"split": split, "first": dates.min().date().isoformat(),
                           "last": dates.max().date().isoformat(), "weeks": int(dates.nunique())})
    counts = read_counts(REPORT)
    return {
        "areas": areas,
        "city_geometry": mapping(load_boundary(CITY_BOUNDARY).simplify(0.0003, preserve_topology=True)),
        "raw_incidents": counts["Raw rows"],
        "clean_incidents": counts["Final rows"],
        "grid_cells": int(table["cell"].nunique()),
        "cleaning_steps": {name: count for name, count in counts.items()
                           if name not in {"Raw rows", "Final rows"} and not name.isdecimal()},
        "splits": split_rows,
    }


def main():
    table = pd.read_parquet(PROC / TABLE_FILE)
    features = json.loads((MODELS / FEATURE_FILE).read_text(encoding="utf-8"))
    history = table.loc[table["split"].eq("train")].groupby("cell")["count"].mean().rename("mean_count")
    observed = pd.read_parquet(PROC / "panel.parquet", columns=["cell", "week_start", "count"])
    app = attach_observed_context(table.loc[table["split"].isin(["val", "test", "unlabeled"])], observed)
    if set(history.index) != set(app["cell"]) or not np.isfinite(app[features].to_numpy()).all():
        raise ValueError("The export must contain complete model inputs for the training grid.")
    print("Extracting the major driving roads from the local OpenStreetMap snapshot.", flush=True)
    roads = major_road_paths()
    data_info = metadata(table)

    with TemporaryDirectory(prefix=".app-data-", dir=ROOT) as work_dir:
        stage = Path(work_dir)
        app.to_parquet(stage / "app_table.parquet", index=False)
        roads.to_parquet(stage / "app_roads.parquet", index=False)
        history.to_csv(stage / "hist_rank.csv")
        (stage / "app_metadata.json").write_text(json.dumps(data_info, indent=2) + "\n", encoding="utf-8")
        for name in ("app_table.parquet", "app_roads.parquet", "app_metadata.json"):
            (stage / name).replace(PROC / name)
        (stage / "hist_rank.csv").replace(REPORTS / "hist_rank.csv")
    print(f"Exported {len(app):,} forecast rows and {len(roads):,} road paths.", flush=True)


if __name__ == "__main__":
    main()
