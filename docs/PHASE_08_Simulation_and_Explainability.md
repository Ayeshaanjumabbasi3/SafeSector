# Phase 8: Weekly Simulation, Event Log and Explainability (SHAP-style)

**Depends on:** Phase 7 `src/city_graph.py` and `src/patrol.py`; Phase 6 `models/lgbm.joblib`; Phase 5 `model_table.parquet` and `feature_list.json`
**Gate to start:** `python checks\check_phase7.py` prints `PHASE 7 PASSED`
**Produces for later phases:** `src/simulate.py`, `src/explain.py` (used by the app, Phase 9), `reports/simulation_summary.csv`, `reports/event_log.txt`
**Rubric:** Model evaluation (12), Overall demonstration (10); this is the "System Integration" section of the statement.

## Run the implemented phase

From the project root with the virtual environment active, run the previous gate, replay and verification.

```bash
python checks/check_phase7.py
python -m src.simulate 12 10 1
python -m src.simulate --test-year
python checks/check_phase8.py
```

The arguments are weeks, units and coverage radius. The CLI replays the first test weeks and saves the per-week results to `reports/simulation_summary.csv`, the graph's events to `reports/event_log.txt`, and the baseline comparisons and explanation example to `reports/phase8_summary.txt`. It reports unreachable High cells separately from costs to reachable High cells.

The separate test-year command evaluates every held-out week and writes `reports/test_year_coverage.csv` and `reports/test_year_coverage.txt`.

The gate also exercises the final forecast week and checks that withholding actual incident counts preserves the patrol plan and leaves coverage blank. It verifies TreeSHAP additivity for all three classes and writes `reports/phase8_gate.txt`. The code excerpts below show the original design.

## What you build

**Simulation (statement Section 5).** Replay the test weeks. One step = one week. For each step:

1. Load the shared graph (one `CityGraph` object).
2. The classifier predicts next week's risk for every cell; node risk levels and edge costs are rewritten in the graph.
3. Greedy allocation plus local search is recomputed on the updated graph; moves go into the event log.
4. The actual incidents of the following week are revealed (`next_count`) and the coverage share is computed for the model-based plan and the three baselines.
5. Advance one week.

**Explainability.** For one cell, show which features pushed its prediction. LightGBM can return exact TreeSHAP contributions with `predict(..., pred_contrib=True)`, so you need no extra package. For each class the contributions plus the bias add up to the raw model score (the gate check proves it).

## Step 1: Create `src/simulate.py`

```python
import sys
import json
import joblib
import pandas as pd

from src.config import PROC, MODELS, REPORTS
from src.city_graph import CityGraph
from src.patrol import (greedy_allocate, local_search, objective, coverage_share,
                        top_k_cells, random_baseline)

PROB_COLS = ["p_low", "p_med", "p_high"]


def predict_week(model, feats, rows):
    proba = model.predict_proba(rows[feats].astype("float32"))
    return pd.DataFrame(proba, index=rows["cell"].values, columns=PROB_COLS)


def run_simulation(cg, model, feats, table, weeks, k, radius, hist):
    """Replay `weeks` (origin weeks) on the shared graph `cg`. Returns a DataFrame; events are in cg.events."""
    cg.events.clear()
    prev, records = [], []
    for step, w in enumerate(weeks, 1):
        rows = table[table["week_start"] == w]
        cg.set_week(rows)
        cg.set_risk(predict_week(model, feats, rows))
        n_high = sum(1 for _, d in cg.G.nodes(data=True) if d["risk_level"] == 2)
        cg.log(step, f"week of {pd.Timestamp(w):%Y-%m-%d} forecast updated: risk rewritten for "
                     f"{cg.G.number_of_nodes()} cells ({n_high} High)")
        cg.log(step, f"edge costs recomputed from risk multipliers "
                     f"(High x{cg.mult[2]}, Medium x{cg.mult[1]})")

        chosen = local_search(cg, greedy_allocate(cg, k, radius), radius)
        cg.set_patrols(chosen)
        gained = objective(cg, chosen, radius)
        added = [c for c in chosen if c not in prev]
        dropped = [c for c in prev if c not in chosen]
        if step == 1:
            cg.log(step, f"{len(chosen)} patrol units placed (expected risk covered {gained:.1f})")
        else:
            for a, b in zip(dropped, added):
                cg.log(step, f"patrol unit moved from {a} to {b}")
            for b in added[len(dropped):]:
                cg.log(step, f"patrol unit placed at {b}")
            if not added:
                cg.log(step, "allocation unchanged")
            cg.log(step, f"expected risk covered {gained:.1f}")
        prev = chosen

        actual = {c: float(v) for c, v in zip(rows["cell"], rows["next_count"]) if pd.notna(v)}
        last = dict(zip(rows["cell"], rows["cnt_1w"]))
        rec = {"step": step, "origin_week": pd.Timestamp(w).date(),
               "coverage_model": coverage_share(cg, chosen, radius, actual),
               "coverage_random": random_baseline(cg, k, radius, actual) if actual else float("nan"),
               "coverage_last_week_hot": coverage_share(cg, top_k_cells(last, k), radius, actual),
               "coverage_historical_hot": coverage_share(cg, top_k_cells(hist, k), radius, actual),
               "worst_high_response_cost": cg.worst_high_cost(chosen), "n_high_cells": n_high}
        cg.log(step, "actual incidents revealed: coverage of next week = "
                     + ("n/a (week not observed yet)" if not actual else f"{rec['coverage_model']:.3f}"))
        records.append(rec)
    return pd.DataFrame(records)


def default_weeks(table, steps):
    return sorted(table[table["split"] == "test"]["week_start"].unique())[:steps]


def main(steps=12, k=10, radius=1):
    table = pd.read_parquet(PROC / "model_table.parquet")
    feats = json.load(open(MODELS / "feature_list.json"))
    model = joblib.load(MODELS / "lgbm.joblib")
    static = pd.read_parquet(PROC / "cell_static.parquet").merge(
        pd.read_parquet(PROC / "clusters.parquet"), on="cell")
    cg = CityGraph(static)
    hist = table[table["split"] == "train"].groupby("cell")["count"].mean().to_dict()

    res = run_simulation(cg, model, feats, table, default_weeks(table, steps), k, radius, hist)
    res.to_csv(REPORTS / "simulation_summary.csv", index=False)
    (REPORTS / "event_log.txt").write_text("\n".join(cg.events), encoding="utf-8")
    print(res.round(3).to_string(index=False))
    print("\nmean coverage over", steps, "weeks")
    print(res[["coverage_model", "coverage_random", "coverage_last_week_hot",
               "coverage_historical_hot"]].mean().round(3))
    print("\nfirst log lines:\n" + "\n".join(cg.events[:8]))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(steps=int(a[0]) if len(a) > 0 else 12, k=int(a[1]) if len(a) > 1 else 10,
         radius=int(a[2]) if len(a) > 2 else 1)
```

```powershell
python -m src.simulate 12 10 1
```

The arguments are steps, patrol units, radius. The printed table and the four mean-coverage numbers are your **objective 2** evidence ("the allocation covers a larger share of next week's incidents than random and last-week-hotspot placements"). If the model does not beat one of the baselines, say so and discuss why (for example, last week's hottest cells are already strong predictors because crime persists).

## Step 2: Create `src/explain.py`

```python
import numpy as np
import pandas as pd


def explain_row(model, x_row, feats, class_idx=2, top=8):
    """Exact TreeSHAP contributions in raw-score units for one class.

    Returns (top-contributions Series, bias). Positive = pushes towards that class.
    """
    F = len(feats)
    contrib = np.asarray(model.predict(x_row[feats].astype("float32"), pred_contrib=True))[0]
    block = contrib[class_idx * (F + 1):(class_idx + 1) * (F + 1)]
    s = pd.Series(block[:F], index=feats)
    s = s.reindex(s.abs().sort_values(ascending=False).index).head(top)
    return s, float(block[F])
```

For a cell predicted High, `explain_row(model, row, feats, class_idx=2)` shows, for example, that a high `sum_4w` and `nbr_sum_4w` push the prediction up.

## Step 3: Gate check, create `checks/check_phase8.py`

```python
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))   # lets the check import src/ and splits.py
import json
import joblib
import numpy as np
import pandas as pd
from src.config import PROC, MODELS
from src.city_graph import CityGraph
from src.simulate import run_simulation, default_weeks
from src.explain import explain_row

table = pd.read_parquet(PROC / "model_table.parquet")
feats = json.load(open(MODELS / "feature_list.json"))
model = joblib.load(MODELS / "lgbm.joblib")
static = pd.read_parquet(PROC / "cell_static.parquet").merge(pd.read_parquet(PROC / "clusters.parquet"), on="cell")
cg = CityGraph(static)
hist = table[table["split"] == "train"].groupby("cell")["count"].mean().to_dict()

# 1. simulation on 3 test weeks plus the live-forecast week (no labels yet)
weeks = default_weeks(table, 3) + list(table[table["split"] == "unlabeled"]["week_start"].unique())
res = run_simulation(cg, model, feats, table, weeks, k=5, radius=1, hist=hist)
assert len(res) == 4
assert res["coverage_model"].iloc[:3].between(0, 1).all()
assert np.isnan(res["coverage_model"].iloc[3]), "unlabeled week must not have a coverage score"
text = "\n".join(cg.events)
for needle in ["forecast updated", "edge costs recomputed", "actual incidents revealed"]:
    assert needle in text, needle

# 2. the plan is stored in the shared graph, and a changed multiplier is seen at once
assert sum(d["patrol"] for _, d in cg.G.nodes(data=True)) == 5
before = cg.worst_high_cost([c for c, d in cg.G.nodes(data=True) if d["patrol"]])
cg.set_multipliers({0: 1.0, 1: 1.25, 2: 3.0})
after = cg.worst_high_cost([c for c, d in cg.G.nodes(data=True) if d["patrol"]])
assert after >= before

# 3. explanations add up to the raw model score (TreeSHAP property)
x = table[table["split"] == "test"].head(1)
F = len(feats)
contrib = np.asarray(model.predict(x[feats].astype("float32"), pred_contrib=True))[0]
raw = np.asarray(model.predict(x[feats].astype("float32"), raw_score=True))[0]
for k in range(3):
    assert abs(contrib[k * (F + 1):(k + 1) * (F + 1)].sum() - raw[k]) < 1e-3
top, bias = explain_row(model, x, feats, class_idx=2)
print(top.round(3))

# 4. same input, same output
p1 = model.predict_proba(x[feats].astype("float32"))
p2 = model.predict_proba(x[feats].astype("float32"))
assert np.allclose(p1, p2)
print("PHASE 8 PASSED")
```

```powershell
python checks\check_phase8.py
```

## Be ready to explain (viva)

- **Why a rolling-origin simulation?** It imitates real use: each week you only know the past, you forecast, you act, then reality is revealed.
- **How do you know the model did not see the answer?** Features at week t use only weeks up to t (Phase 5 leakage test), and the revealed `next_count` is used only for scoring.
- **SHAP idea:** each feature gets the average change it makes to the prediction over all orders in which features could be added (Shapley values from game theory). For tree models, TreeSHAP computes this exactly. For a chosen class, the sum of its feature contributions and bias equals its raw score before softmax.
- **Why compare with three baselines?** Random shows the model finds structure; "last week's hottest" is the obvious reactive policy; "historical hottest" is what a planner with a static crime map would do.
- **What does the unlabeled week show?** A forecast for the week after the retained data ends. Coverage is unavailable because the table has no observed target counts for that week.

## Report text to save
The mean-coverage table for the four strategies, the event-log excerpt, the response-cost summary, one SHAP-style explanation for a High cell, and your honest discussion of where the model does and does not beat the baselines.

## Common errors
- `pred_contrib` shape error: update lightgbm; for multiclass the output has `n_classes x (n_features + 1)` columns.
- The simulation is slow: lower the steps or the radius; `local_search` is the slow part (`max_rounds=1` in `patrol.py`).
