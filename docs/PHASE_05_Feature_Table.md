# Phase 5: Feature Engineering and the Model Table

**Depends on:** Phase 2 `panel.parquet`, Phase 3 `cell_static.parquet`, Phase 4 `clusters.parquet` and `models/kmeans.joblib`
**Gate to start:** `python checks\check_phase4.py` prints `PHASE 4 PASSED`
**Produces for later phases:** `data/processed/model_table.parquet` (Phases 6, 7, 8, 9), `models/feature_list.json` (Phases 6, 8, 9)
**Rubric:** Model implementation (15) and "consistent preprocessing at inference"

## Run the implemented phase

From the project root with the virtual environment active, run the gate, build and verification in order.

```bash
python checks/check_phase4.py
python -m src.features
python checks/check_phase5.py
```

The build writes `data/processed/model_table.parquet` and `models/feature_list.json`. The manifest fixes the model input order for training and inference. The gate saves the class shares and cutoff replay results in `reports/phase5_gate.txt`. The code examples below show the original design.

## The forecasting setup (learn this sentence for the viva)

> One row = one cell at an **origin week t**. The features use only weeks up to and including t. The label is that cell's level in week **t + 1**.

## Features (all look backward only)

| Feature | Meaning |
|---|---|
| `cnt_1w` | incidents in the origin week t (lag 1) |
| `cnt_prev` | incidents in week t - 1 |
| `sum_4w`, `sum_12w` | incidents in the last 4 and 12 weeks (lags 4 and 12) |
| `trend` | `sum_4w / 4 - sum_12w / 12` (recent weekly rate minus the longer-run rate) |
| `level_1w` | relative level (0/1/2) in week t |
| `nbr_cnt_1w`, `nbr_sum_4w` | average count of the neighbouring cells in week t, and their 4-week sum |
| `city_cnt_1w` | incidents across the modeled grid in week t (captures the city-level trend) |
| `woy_sin`, `woy_cos` | week of year as a circle (summer vs winter) |
| 7 static features | from Phase 3 (no demographics) |
| `cl_0 ... cl_{k-1}` | one-hot of the K-Means cluster id (a cluster id is a category, not a quantity) |

The first 11 weeks of every cell have incomplete 12-week windows. The split reserves 12 history weeks, all of which are kept in the timeline when calculating features. Both gap weeks are also kept in the timeline. A cell with no graph neighbors has a neighbor count of zero.

Rows kept: `train`, `val`, `test` and `unlabeled` (the last origin week has no label but is used for a live forecast in the app). `history` and `gap` origin weeks are dropped.

## Step 1: Create `src/features.py`

```python
import json
import joblib
import numpy as np
import pandas as pd

from src.config import PROC, MODELS, STATIC_FEATURES
from src.geo import build_adjacency

STATIC = list(STATIC_FEATURES)
DYNAMIC = ["cnt_1w", "cnt_prev", "sum_4w", "sum_12w", "trend", "level_1w",
           "nbr_cnt_1w", "nbr_sum_4w", "city_cnt_1w", "woy_sin", "woy_cos"]


def dynamic_features(panel):
    """Backward-looking features for every (cell, week). Uses only weeks <= t."""
    C = panel.pivot(index="week_start", columns="cell", values="count").sort_index()
    L = panel.pivot(index="week_start", columns="cell", values="level").sort_index()
    cols = list(C.columns)

    # neighbour average: C @ A.T, where A[j, i] = 1/deg(j) if i is a neighbour of j
    adj = build_adjacency(cols)
    pos = {c: i for i, c in enumerate(cols)}
    A = np.zeros((len(cols), len(cols)))
    for c, nbrs in adj.items():
        for n in nbrs:
            A[pos[c], pos[n]] = 1.0 / len(nbrs)
    nbr = pd.DataFrame(C.values @ A.T, index=C.index, columns=C.columns)   # keeps the 'cell' column name

    sum4, sum12 = C.rolling(4).sum(), C.rolling(12).sum()
    mats = {"cnt_1w": C, "cnt_prev": C.shift(1), "sum_4w": sum4, "sum_12w": sum12,
            "trend": sum4 / 4 - sum12 / 12, "level_1w": L,
            "nbr_cnt_1w": nbr, "nbr_sum_4w": nbr.rolling(4).sum()}
    long = pd.concat({k: v.stack() for k, v in mats.items()}, axis=1).reset_index()

    out = panel.merge(long, on=["week_start", "cell"], how="left")
    city = C.sum(axis=1).rename("city_cnt_1w").reset_index()
    out = out.merge(city, on="week_start", how="left")
    woy = pd.to_datetime(out["week_start"]).dt.isocalendar().week.astype(int)
    out["woy_sin"] = np.sin(2 * np.pi * woy / 52)
    out["woy_cos"] = np.cos(2 * np.pi * woy / 52)
    return out


def build_table():
    panel = pd.read_parquet(PROC / "panel.parquet")
    static = pd.read_parquet(PROC / "cell_static.parquet")
    clusters = pd.read_parquet(PROC / "clusters.parquet")
    k = joblib.load(MODELS / "kmeans.joblib")["kmeans"].n_clusters

    df = dynamic_features(panel)
    df = df.merge(static[["cell"] + STATIC], on="cell").merge(clusters, on="cell")
    for i in range(k):
        df[f"cl_{i}"] = (df["cluster"] == i).astype("int8")
    feature_list = DYNAMIC + STATIC + [f"cl_{i}" for i in range(k)]

    df = df[df["split"].isin(["train", "val", "test", "unlabeled"])].copy()
    df[feature_list] = df[feature_list].astype("float32")
    keep = ["cell", "week_start", "split", "cluster", "count", "level",
            "next_level", "next_count"] + feature_list
    return df[keep].reset_index(drop=True), feature_list


def main():
    table, feature_list = build_table()
    table.to_parquet(PROC / "model_table.parquet", index=False)
    (MODELS / "feature_list.json").write_text(json.dumps(feature_list), encoding="utf-8")
    print("rows by split:\n", table["split"].value_counts())
    print("features:", len(feature_list), feature_list)
    print("missing values in features:", int(table[feature_list].isna().sum().sum()))
    print("Saved model_table.parquet and feature_list.json")


if __name__ == "__main__":
    main()
```

## Step 2: Run it

```powershell
python -m src.features
```

Expected: `train` has about `342 x n_cells` rows, `val` and `test` about `52 x n_cells`, `unlabeled` has `n_cells` rows, and **0 missing values in features**.

## Step 3: Gate check, create `checks/check_phase5.py`

The implemented gate checks both targets for every row against the following week in the panel. It also rebuilds the dynamic features using only observations through each of five forecast origins and compares them with the saved features for every cell. The cutoff test covers weekly incident data. The static ACS and OpenStreetMap fields use the fixed snapshots documented in Phase 3.

```python
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))   # lets the check import src/ and splits.py
import json
import numpy as np
import pandas as pd
from src.features import dynamic_features

panel = pd.read_parquet("data/processed/panel.parquet")
table = pd.read_parquet("data/processed/model_table.parquet")
feats = json.load(open("models/feature_list.json"))

assert table[feats].isna().sum().sum() == 0, "NaN in features"
assert set(table["split"]) == {"train", "val", "test", "unlabeled"}
assert table[table["split"] != "unlabeled"]["next_level"].notna().all()
assert table[table["split"] == "unlabeled"]["next_level"].isna().all()
assert not any(c in feats for c in ["next_level", "next_count", "count", "level"]), "label leaked into features"

# split order is strictly chronological
order = table.groupby("split")["week_start"].agg(["min", "max"])
assert order.loc["train", "max"] < order.loc["val", "min"] < order.loc["val", "max"] < order.loc["test", "min"]

# no-future test on three val/test weeks
cols = ["cnt_1w", "cnt_prev", "sum_4w", "sum_12w", "trend", "nbr_cnt_1w", "nbr_sum_4w", "city_cnt_1w", "level_1w"]
for w in table[table["split"].isin(["val", "test"])]["week_start"].drop_duplicates().sample(3, random_state=0):
    cut = dynamic_features(panel[panel["week_start"] <= w])
    a = cut[cut["week_start"] == w].set_index("cell")[cols].sort_index()
    b = table[table["week_start"] == w].set_index("cell")[cols].sort_index()
    assert np.allclose(a.values, b.values.astype(float), atol=1e-4), f"future information used at {w}"

# the label really is next week's level
look = panel.set_index(["cell", "week_start"])["level"]
for r in table[table["split"] != "unlabeled"].sample(300, random_state=2).itertuples():
    assert look[(r.cell, r.week_start + pd.Timedelta(days=7))] == r.next_level

print(table.groupby("split")["next_level"].value_counts(normalize=True).unstack().round(3))
print("PHASE 5 PASSED")
```

```powershell
python checks\check_phase5.py
```

Keep the printed output: it is your **leakage evidence** and your class balance table.

## Be ready to explain (viva)

- **Trace one row end to end:** cell X, origin week t. `cnt_1w` is its count in t; `sum_4w` adds t-3..t; the label is its level in t+1. Nothing after t enters a feature.
- **Why the cut-off test proves no leakage:** if features at week t were equal when the panel stops at t, they cannot depend on later weeks.
- **Why one-hot the cluster?** Cluster 3 is not "bigger" than cluster 1; a tree should not treat the id as an ordered number.
- **Why `level_1w` and `city_cnt_1w`?** The first is the "same level as last week" baseline signal itself, so the model must add value beyond it; the second tells the model what the whole city did.
- **Why sin/cos for week of year?** Week 52 and week 1 are neighbours in time; a plain number would make them far apart.

## Report text to save
The feature table above, the "origin week t, label t+1" sentence, the leakage test output, the class balance table.

## Common errors
- `KeyError: 'cell'` or `'week_start'` in the merge: print `long.columns`; the two index levels must be named `week_start` and `cell` (they are, because every matrix is built from the pivoted counts `C`).
- NaN in features: you did not drop the history rows. Check that the `split` column holds the names `train`, `val`, `test`, `unlabeled` (Phase 1 names check).
