# Phase 2: H3 Grid, Weekly Panel and Risk Labels

**Depends on (Phase 1):** `data/processed/crimes_clean.parquet`, `splits.py`
**Produces for later phases:** `data/processed/panel.parquet` (Phases 3, 5), `data/processed/cells.parquet` (Phase 3), `src/config.py` and `src/geo.py` (every later phase)
**Rubric:** Dataset and preprocessing (8), Algorithm understanding (20)

## Run the implemented phase

From the project root with the virtual environment active, run:

```bash
python verify_data.py
python -m src.grid
python checks/check_phase2.py
```

The implementation is in `src/config.py`, `src/geo.py`, `src/grid.py`, and `checks/check_phase2.py`. The snippets below show the original design. The implemented comparison uses training weeks only and the gate checks every row.

## What you build

1. **Cells.** Convert every incident's latitude/longitude to an H3 hexagon id. Resolution 8 is the default; the script also measures resolution 7 so you can *justify* your choice.
2. **Nodes.** Keep only cells with at least 5 incidents in the `history + train` weeks. The node list is decided from training data only, so it cannot leak test information.
3. **Weekly panel.** One row for every (cell, week) pair, with zeros filled in. The Phase 1 calendar yields `cells × 461 weeks` rows.
4. **Level.** For every cell and week, the relative level: Low / Medium / High (0 / 1 / 2), defined against the other cells in the **same week**.
5. **Label.** `next_level` = the level of the same cell in the following week. `next_count` is the following week's raw count (needed later for patrol coverage).

### Documented tie rule (put this in the report)
Many cells have zero incidents in a week. Cells are ranked within the week with the **average rank** method and converted to a percentile. Percentile up to 1/3 is Low, up to 2/3 is Medium, above that is High. All cells with the same count get the same class (no random tie-breaking), and no training statistic is needed, so the label cannot leak.

## Step 1: Create `src/config.py`

```python
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
for p in (RAW, PROC, MODELS, REPORTS):
    p.mkdir(parents=True, exist_ok=True)

H3_RES = 8                 # change to 7 for the live-modification drill
MIN_TRAIN_INCIDENTS = 5    # a cell must have this many incidents in history+train
LEVEL_NAMES = ["Low", "Medium", "High"]
RISK_WEIGHTS = (1, 2, 3)   # expected risk = P(L)*1 + P(M)*2 + P(H)*3
MULTIPLIERS = {0: 1.00, 1: 1.25, 2: 1.50}   # edge-cost multiplier by risk level
RANDOM_STATE = 42
```

## Step 2: Create `src/geo.py`

```python
import h3


def cell_center(cell):
    lat, lng = h3.cell_to_latlng(cell)
    return lat, lng


def cell_polygon(cell):
    """Shapely polygon of a cell (needs shapely; used in Phase 3)."""
    from shapely.geometry import Polygon
    boundary = h3.cell_to_boundary(cell)          # tuple of (lat, lng)
    return Polygon([(lng, lat) for lat, lng in boundary])


def build_adjacency(cells):
    """Neighbours of each cell, restricted to cells that exist (the nodes)."""
    cell_set = set(cells)
    adj = {}
    for c in cells:
        ring = set(h3.grid_disk(c, 1))
        ring.discard(c)
        adj[c] = sorted(ring & cell_set)
    return adj
```

## Step 3: Create `src/grid.py`

```python
import numpy as np
import pandas as pd
import h3

from src.config import PROC, H3_RES, MIN_TRAIN_INCIDENTS
from src.geo import cell_center
from splits import assign_split


def week_splits(all_weeks):
    """Split name of every week. Pass the COMPLETE week range, not a subset."""
    s = assign_split(pd.Series(all_weeks))
    return pd.Series(np.asarray(s), index=pd.DatetimeIndex(all_weeks))


def to_cells(df, res):
    return [h3.latlng_to_cell(la, lo, res)
            for la, lo in zip(df["latitude"].values, df["longitude"].values)]


def sparsity(df, res):
    """How empty are weekly counts at this resolution? (for choosing H3_RES)"""
    tmp = pd.DataFrame({"cell": to_cells(df, res), "week_start": df["week_start"].values})
    tot = tmp.groupby("cell").size()
    keep = tot[tot >= MIN_TRAIN_INCIDENTS].index
    n_weeks = tmp["week_start"].nunique()
    wk = tmp[tmp["cell"].isin(keep)].groupby(["cell", "week_start"]).size()
    cell_weeks = len(keep) * n_weeks
    return {"res": res, "cells": len(keep),
            "mean_incidents_per_cell_week": round(wk.sum() / cell_weeks, 2),
            "share_of_empty_cell_weeks": round(1 - len(wk) / cell_weeks, 3)}


def main():
    df = pd.read_parquet(PROC / "crimes_clean.parquet",
                         columns=["latitude", "longitude", "week_start"])
    df["week_start"] = pd.to_datetime(df["week_start"]).dt.normalize()
    report = []

    # 1. sparsity at both candidate resolutions
    for res in (7, 8):
        r = sparsity(df, res)
        print(r)
        report.append(str(r))

    # 2. cells at the chosen resolution
    df["cell"] = to_cells(df, H3_RES)
    all_weeks = pd.date_range(df["week_start"].min(), df["week_start"].max(), freq="7D")
    split_by_week = week_splits(all_weeks)
    print("weeks per split:\n", split_by_week.value_counts())

    # 3. node list from history+train only
    fit_weeks = split_by_week[split_by_week.isin(["history", "train"])].index
    train_counts = df[df["week_start"].isin(fit_weeks)].groupby("cell").size()
    nodes = sorted(train_counts[train_counts >= MIN_TRAIN_INCIDENTS].index)
    print(f"H3 resolution {H3_RES}: {len(nodes)} node cells")

    # 4. complete weekly panel with zeros
    idx = pd.MultiIndex.from_product([nodes, all_weeks], names=["cell", "week_start"])
    counts = df.groupby(["cell", "week_start"]).size().rename("count")
    panel = counts.reindex(idx, fill_value=0).reset_index()
    panel = panel.sort_values(["cell", "week_start"]).reset_index(drop=True)

    # 5. relative level inside each week (documented tie rule)
    panel["pct"] = panel.groupby("week_start")["count"].rank(method="average", pct=True)
    panel["level"] = np.select([panel["pct"] <= 1 / 3, panel["pct"] <= 2 / 3],
                               [0, 1], default=2).astype("int8")

    # 6. label = level (and count) of the SAME cell one week later
    g = panel.groupby("cell")
    panel["next_level"] = g["level"].shift(-1)
    panel["next_count"] = g["count"].shift(-1)
    panel["split"] = panel["week_start"].map(split_by_week)

    # 7. node table
    cells = pd.DataFrame({"cell": nodes})
    latlng = [cell_center(c) for c in nodes]
    cells["lat"] = [p[0] for p in latlng]
    cells["lng"] = [p[1] for p in latlng]

    # 8. report
    inside = panel["count"].sum() / len(df)
    report.append(f"nodes: {len(nodes)}, weeks: {len(all_weeks)}, rows: {len(panel):,}")
    report.append(f"share of incidents inside node cells: {inside:.4f}")
    report.append("level distribution (train rows):")
    report.append(str(panel[panel["split"] == "train"]["level"].value_counts(normalize=True).round(3)))
    report.append("share of zero-count cell-weeks (train): "
                  f"{(panel[panel['split'] == 'train']['count'] == 0).mean():.3f}")

    panel.to_parquet(PROC / "panel.parquet", index=False)
    cells.to_parquet(PROC / "cells.parquet", index=False)
    (PROC / "grid_report.txt").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print("Saved panel.parquet, cells.parquet, grid_report.txt")


if __name__ == "__main__":
    main()
```

## Step 4: Run it

```powershell
python -m src.grid
```

It prints the sparsity of resolutions 7 and 8. Typical expectation (check your own numbers): resolution 7 gives about 100 to 150 big cells with few empty weeks; resolution 8 gives roughly 600 to 900 cells with more empty weeks. Keep **8** unless the share of empty cell-weeks is above about 0.6; in that case switch `H3_RES = 7` in `config.py` and rerun. Write the choice and its reason in the report.

**Why 0.6?** In a week with `k` zero-count cells among `n` nodes, every zero-count cell has percentile `(k + 1) / (2n)`. When that exceeds 1/3, even the lowest count lands above the Low cutoff for that week. The 60% training threshold screens for high sparsity, and the gate separately checks that each training class exceeds 5% of rows.

## Step 5: Gate check, create `checks/check_phase2.py`

```python
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))   # lets the check import src/ and splits.py
import pandas as pd

panel = pd.read_parquet("data/processed/panel.parquet")
cells = pd.read_parquet("data/processed/cells.parquet")
inc = pd.read_parquet("data/processed/crimes_clean.parquet", columns=["id"])

n_cells, n_weeks = panel["cell"].nunique(), panel["week_start"].nunique()
assert len(panel) == n_cells * n_weeks, "panel is not complete"
assert set(panel["cell"]) == set(cells["cell"]), "cells and panel disagree"
assert panel["count"].min() >= 0
assert panel.groupby("week_start").size().nunique() == 1
last = panel["week_start"].max()
assert panel[panel["week_start"] == last]["next_level"].isna().all(), "last week must have no label"
assert panel.dropna(subset=["next_level"])["next_level"].isin([0, 1, 2]).all()

# label really is the next week's level of the same cell
sample = panel.sample(500, random_state=1).dropna(subset=["next_level"])
look = panel.set_index(["cell", "week_start"])["level"]
for r in sample.itertuples():
    assert look[(r.cell, r.week_start + pd.Timedelta(days=7))] == r.next_level

share = panel["count"].sum() / len(inc)
print("share of incidents inside node cells:", round(share, 4))
assert share > 0.95
print(panel["split"].value_counts())

levels = panel[panel["split"] == "train"]["level"].value_counts(normalize=True)
print(levels.round(3))
assert set(levels.index) == {0, 1, 2} and levels.min() > 0.05, (
    "a risk class is (almost) empty because too many cell-weeks are empty: set H3_RES = 7 in src/config.py and rerun")
print("PHASE 2 PASSED")
```

```powershell
python checks\check_phase2.py
```

You need `PHASE 2 PASSED`, and the split counts should be `train 342, val 52, test 52`. The implemented check saves its output to `reports/phase2_gate.txt`.

## Be ready to explain (viva)

- **Why hexagons?** All six neighbours are the same distance from the centre, so graph edges and coverage radii are fair. A square grid has diagonal neighbours that are farther away.
- **Why is the label relative, not an absolute count?** City-wide crime levels change between years (2020 dip, 2025-2026 lower). A relative level keeps the three classes balanced in every week and removes the level shift.
- **Why decide the node list from training weeks only?** Choosing cells using the test years would use future information.
- **What is a "complete panel" and why fill zeros?** A missing row means "zero crimes", not "unknown". Lags and rolling sums would be wrong if empty weeks were absent.
- **Why average-rank ties?** Equal counts must get equal classes; random tie-breaking would add noise to the label.

## Report text to save
Resolution choice with the sparsity table, the tie rule, the node-selection rule, `grid_report.txt`.

## Common errors
- `KeyError` or wrong split names: re-run the `assign_split` test in Phase 1 and compare the names with `"history"`, `"train"`.
- `AttributeError: module 'h3' has no attribute 'latlng_to_cell'`: you have h3 version 3. Run `pip install -U h3`.
- `ModuleNotFoundError: src`: run from the project root with `python -m src.grid`, and make sure `src\__init__.py` exists.
