# Phase 9: Streamlit Application and Deployment

**Depends on:** everything before it: `models/lgbm.joblib`, `models/feature_list.json`, `data/processed/model_table.parquet`, `cell_static.parquet`, `clusters.parquet`, `reports/*.json`, and the code in `src/city_graph.py`, `src/patrol.py`, `src/simulate.py`, `src/explain.py`
**Gate to start:** `python checks\check_phase8.py` prints `PHASE 8 PASSED`
**Produces for Phase 10:** `app.py`, `src/validation.py`, `src/make_app_data.py`, `requirements.txt`, a public Streamlit URL
**Rubric:** Streamlit application (20, of which deployment is 5), Model implementation (15)

## Run the implemented phase

From the project root with the Python 3.12 virtual environment active, run the commands below. The app runs directly from the included compact exports. Run the exporter when rebuilding them from the earlier phases.

```bash
python -m pip install -r requirements-dev.txt
python -m src.make_app_data
python -m src.simulate --test-year
python checks/check_phase9.py
python -m streamlit run app.py
```

The app keeps the selected origin and a single city graph per session. A plan stays visible across views of the same origin and is cleared when moving to a different origin. The simulation updates the event log as each week completes. The Altair map layers use the actual patrol radius, bundled city outline and exported major roads.

See the [deployment file list](../README.md#streamlit-community-cloud) for the runtime bundle. The local gate is saved to `reports/phase9_gate.txt`. The examples below show the original design.

## What the app must do (from the statement)

- Take input (week, patrol units 1-20, radius), run the **real trained model** and show an understandable result.
- Use the same preprocessing as training. Here the features are already built by `src/features.py` (Phase 5) and stored in the app table, so the app feeds the model exactly the same columns in the same order (`feature_list.json`).
- Reject invalid input with clear messages.
- Pages: Overview, Risk Map, Predict a Cell, Patrol Allocation, Simulation, Model Evaluation.
- One shared `CityGraph` object in `st.session_state`; every page reads it, so a changed multiplier or risk is visible everywhere.

## Step 1: Small data for the app, create `src/make_app_data.py`

The deployed app must not need the big files. This keeps only validation, test and live-forecast rows.

```python
import pandas as pd
from src.config import PROC, REPORTS


def main():
    t = pd.read_parquet(PROC / "model_table.parquet")
    hist = (t[t["split"] == "train"].groupby("cell")["count"].mean()
            .rename("mean_count").reset_index())
    hist.to_csv(REPORTS / "hist_rank.csv", index=False)

    app = t[t["split"].isin(["val", "test", "unlabeled"])].copy()
    app.to_parquet(PROC / "app_table.parquet", index=False)
    mb = (PROC / "app_table.parquet").stat().st_size / 1e6
    print(f"app_table.parquet: {len(app):,} rows, {mb:.1f} MB")


if __name__ == "__main__":
    main()
```

```powershell
python -m src.make_app_data
```

Expect a few MB (well under GitHub's 100 MB limit).

## Step 2: Input validation, create `src/validation.py`

```python
import pandas as pd

MAX_UNITS = 20
MAX_RADIUS = 3
MAX_STEPS = 20


def _to_int(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a whole number, not True/False.")
    if value is None or str(value).strip() == "":
        raise ValueError(f"{name} is empty. Enter a whole number.")
    try:
        f = float(str(value).strip())
    except ValueError:
        raise ValueError(f"{name} must be a number (got '{value}').")
    if f != int(f):
        raise ValueError(f"{name} must be a whole number (got {value}).")
    return int(f)


def validate_units(value):
    n = _to_int(value, "Patrol units")
    if not 1 <= n <= MAX_UNITS:
        raise ValueError(f"Patrol units must be between 1 and {MAX_UNITS} (got {n}).")
    return n


def validate_radius(value):
    n = _to_int(value, "Coverage radius")
    if not 1 <= n <= MAX_RADIUS:
        raise ValueError(f"Coverage radius must be between 1 and {MAX_RADIUS} hops (got {n}).")
    return n


def validate_steps(value):
    n = _to_int(value, "Simulation steps")
    if not 1 <= n <= MAX_STEPS:
        raise ValueError(f"Simulation steps must be between 1 and {MAX_STEPS} (got {n}).")
    return n


def validate_week(week, available):
    if week is None:
        raise ValueError("Choose a week.")
    w = pd.Timestamp(week)
    avail = sorted(pd.Timestamp(a) for a in available)
    if w not in avail:
        raise ValueError(f"Week {w.date()} is outside the data range "
                         f"({avail[0].date()} to {avail[-1].date()}) or is not a Monday.")
    return w


def validate_cell(cell, available):
    if not cell:
        raise ValueError("Select a cell.")
    if cell not in set(available):
        raise ValueError("That cell is not part of the city graph.")
    return cell
```

## Step 3: The app, create `app.py` in the project root

```python
import json
from pathlib import Path

import joblib
import pandas as pd
import pydeck as pdk
import streamlit as st

from src.city_graph import CityGraph
from src.patrol import (greedy_allocate, local_search, coverage_share, top_k_cells,
                        random_baseline, covered_cells)
from src.simulate import predict_week, run_simulation
from src.explain import explain_row
from src.validation import (validate_units, validate_radius, validate_steps,
                            validate_week, validate_cell)

ROOT = Path(__file__).parent
LEVELS = ["Low", "Medium", "High"]
COLORS = {0: [70, 170, 90, 150], 1: [240, 190, 40, 170], 2: [210, 45, 40, 200]}
PALETTE = [[31, 119, 180, 170], [255, 127, 14, 170], [44, 160, 44, 170], [148, 103, 189, 170],
           [140, 86, 75, 170], [227, 119, 194, 170], [127, 127, 127, 170], [23, 190, 207, 170]]

st.set_page_config(page_title="CityMind-Risk", layout="wide")


@st.cache_resource
def load_assets():
    model = joblib.load(ROOT / "models" / "lgbm.joblib")
    feats = json.load(open(ROOT / "models" / "feature_list.json"))
    table = pd.read_parquet(ROOT / "data" / "processed" / "app_table.parquet")
    static = pd.read_parquet(ROOT / "data" / "processed" / "cell_static.parquet").merge(
        pd.read_parquet(ROOT / "data" / "processed" / "clusters.parquet"), on="cell")
    hist = pd.read_csv(ROOT / "reports" / "hist_rank.csv").set_index("cell")["mean_count"].to_dict()
    val = json.load(open(ROOT / "reports" / "val_metrics.json"))
    test = json.load(open(ROOT / "reports" / "test_metrics.json"))
    return model, feats, table, static, hist, val, test


model, feats, table, static, hist, val_m, test_m = load_assets()
weeks = sorted(table["week_start"].unique())
labeled_weeks = sorted(table[table["split"] != "unlabeled"]["week_start"].unique())

if "cg" not in st.session_state:                    # THE shared graph
    st.session_state.cg = CityGraph(static)
cg = st.session_state.cg

# ---------------- sidebar ----------------
st.sidebar.title("CityMind-Risk")
page = st.sidebar.radio("Page", ["Overview", "Risk Map", "Predict a Cell", "Patrol Allocation",
                                 "Simulation", "Model Evaluation"])
st.sidebar.markdown("**Risk multipliers (edge cost)**")
m_med = st.sidebar.slider("Medium", 1.0, 3.0, float(cg.mult[1]), 0.05)
m_high = st.sidebar.slider("High", 1.0, 3.0, float(cg.mult[2]), 0.05)
if (m_med, m_high) != (cg.mult[1], cg.mult[2]):
    cg.set_multipliers({0: 1.0, 1: m_med, 2: max(m_high, m_med)})


def pick_week(label="Origin week (forecast is for the following week)", key="week"):
    options = [pd.Timestamp(w) for w in weeks]
    default = len(options) - 1
    w = st.selectbox(label, options, index=default, key=key,
                     format_func=lambda d: f"{d:%Y-%m-%d}" + (" (live forecast)" if d == options[-1] else ""))
    try:
        return validate_week(w, weeks)
    except ValueError as e:
        st.error(str(e))
        st.stop()


def forecast(w):
    rows = table[table["week_start"] == w]
    probs = predict_week(model, feats, rows)
    cg.set_week(rows)
    cg.set_risk(probs)
    return rows, probs


def hex_layer(df, color_col, extra=None):
    return pdk.Layer("H3HexagonLayer", df, get_hexagon="cell", get_fill_color=color_col,
                     extruded=False, pickable=True, opacity=0.75, stroked=True,
                     get_line_color=[40, 40, 40, 120], line_width_min_pixels=1)


def show_map(layers):
    view = pdk.ViewState(latitude=41.84, longitude=-87.68, zoom=9.2)
    st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view,
                             tooltip={"text": "{cell}\nRisk: {risk}"}))


def map_df():
    df = pd.DataFrame([{"cell": c, "risk": LEVELS[d["risk_level"]], "lat": d["lat"], "lng": d["lng"],
                        "color": COLORS[d["risk_level"]], "cluster_color": PALETTE[d["cluster"] % len(PALETTE)],
                        "patrol": d["patrol"]} for c, d in cg.G.nodes(data=True)])
    return df


# ---------------- pages ----------------
if page == "Overview":
    st.title("CityMind-Risk: Weekly Patrol Planner")
    st.write("Forecasts next-week violent-crime risk (High / Medium / Low) for every H3 hexagon of "
             "Chicago and allocates patrol units to cover as much predicted risk as possible. "
             "It supports human planners; it does not replace them.")
    st.markdown("**Data:** Chicago Police Department, Crimes 2001 to Present (City of Chicago Data Portal), "
                "violent types only, 730,528 incidents from 2018-01-01 to 2026-11-01, plus community-area "
                "boundaries, ACS population and OpenStreetMap places.")
    st.markdown("**Time split:** train to 2024-10-07, validation 2024-10-21 to 2025-10-13, test 2025-10-27 to 2026-10-19.")
    st.warning("Reported crime reflects where police are and what people report. Patrolling more can raise "
               "recorded incidents (feedback effect). Demographic composition is not used as a feature.")

elif page == "Risk Map":
    st.title("Risk Map")
    w = pick_week()
    forecast(w)
    overlays = st.multiselect("Overlays", ["Crime risk heatmap", "Cluster view", "Patrol coverage"],
                              default=["Crime risk heatmap"])
    df = map_df()
    layers = []
    if "Cluster view" in overlays:
        layers.append(hex_layer(df, "cluster_color"))
    elif "Crime risk heatmap" in overlays:
        layers.append(hex_layer(df, "color"))
    if "Patrol coverage" in overlays:
        p = [c for c, d in cg.G.nodes(data=True) if d["patrol"]]
        if not p:
            st.info("No patrol plan yet. Run an allocation on the Patrol Allocation page.")
        else:
            cov = df[df["cell"].isin(covered_cells(cg, p, 1))].copy()
            cov["c"] = [[0, 90, 200, 70]] * len(cov)
            layers.append(pdk.Layer("H3HexagonLayer", cov, get_hexagon="cell",
                                    get_fill_color="c", extruded=False, opacity=0.5))
            layers.append(pdk.Layer("ScatterplotLayer", df[df["patrol"]], get_position="[lng, lat]",
                                    get_radius=450, get_fill_color=[0, 0, 0, 255]))
    show_map(layers)
    st.caption("Green = Low, yellow = Medium, red = High. Black dots (P) = patrol units.")

elif page == "Predict a Cell":
    st.title("Predict a Cell")
    w = pick_week()
    rows, probs = forecast(w)
    try:
        cell = validate_cell(st.selectbox("Cell", sorted(rows["cell"])), rows["cell"])
    except ValueError as e:
        st.error(str(e)); st.stop()
    row = rows[rows["cell"] == cell]
    p = probs.loc[cell].to_numpy()
    st.subheader(f"Predicted: {LEVELS[int(p.argmax())].upper()}")
    st.bar_chart(pd.DataFrame({"probability": p}, index=LEVELS))
    cls = st.selectbox("Explain class", LEVELS, index=int(p.argmax()))
    top, bias = explain_row(model, row, feats, class_idx=LEVELS.index(cls))
    st.write(f"Top feature contributions for **{cls}** in raw-score units. Positive values raise its score.")
    st.bar_chart(top)
    st.dataframe(row[feats].T.rename(columns={row.index[0]: "value"}).head(12))

elif page == "Patrol Allocation":
    st.title("Patrol Allocation")
    w = pick_week()
    c1, c2 = st.columns(2)
    units_txt = c1.text_input("Patrol units (1-20)", "10")
    radius_txt = c2.text_input("Coverage radius in hops (1-3)", "1")
    if st.button("Run allocation"):
        try:
            k, r = validate_units(units_txt), validate_radius(radius_txt)
        except ValueError as e:
            st.error(str(e)); st.stop()
        rows, _ = forecast(w)
        chosen = local_search(cg, greedy_allocate(cg, k, r), r)
        cg.set_patrols(chosen)
        st.session_state["last_plan"] = (w, k, r, chosen)
    if "last_plan" in st.session_state:
        pw, k, r, chosen = st.session_state["last_plan"]
        rows = table[table["week_start"] == pw]
        df = map_df()
        show_map([hex_layer(df, "color"),
                  pdk.Layer("ScatterplotLayer", df[df["patrol"]], get_position="[lng, lat]",
                            get_radius=450, get_fill_color=[0, 0, 0, 255])])
        actual = {c: float(v) for c, v in zip(rows["cell"], rows["next_count"]) if pd.notna(v)}
        st.metric("Worst response cost to a High-risk cell", f"{cg.worst_high_cost(chosen):.2f}")
        if actual:
            last = dict(zip(rows["cell"], rows["cnt_1w"]))
            res = pd.DataFrame({"share of next week's incidents covered": {
                "Model-based plan": coverage_share(cg, chosen, r, actual),
                "Random placement": random_baseline(cg, k, r, actual),
                "Last week's hottest cells": coverage_share(cg, top_k_cells(last, k), r, actual),
                "Historical hottest cells": coverage_share(cg, top_k_cells(hist, k), r, actual)}})
            st.dataframe(res.style.format("{:.1%}"))
        else:
            st.info("This is the live forecast week: the following week has not happened, so no coverage score.")

elif page == "Simulation":
    st.title("Simulation (replay of the test weeks)")
    c1, c2, c3 = st.columns(3)
    s_txt = c1.text_input("Steps (1-20)", "12")
    u_txt = c2.text_input("Patrol units (1-20)", "10")
    r_txt = c3.text_input("Radius (1-3)", "1")
    if st.button("Run simulation"):
        try:
            steps, k, r = validate_steps(s_txt), validate_units(u_txt), validate_radius(r_txt)
        except ValueError as e:
            st.error(str(e)); st.stop()
        test_weeks = sorted(table[table["split"] == "test"]["week_start"].unique())[:steps]
        res = run_simulation(cg, model, feats, table, test_weeks, k, r, hist)
        st.line_chart(res.set_index("origin_week")[["coverage_model", "coverage_random",
                                                      "coverage_last_week_hot", "coverage_historical_hot"]])
        st.dataframe(res.round(3))
        st.subheader("Live event log")
        st.text("\n".join(cg.events))

else:
    st.title("Model Evaluation")
    rows = []
    for split, m in [("validation", val_m), ("test", test_m)]:
        for name in ["baseline_last_week_level", "logistic_regression", "lightgbm"]:
            if name in m:
                rows.append({"split": split, "model": name, "macro_F1": m[name]["macro_f1"],
                             "accuracy": m[name]["accuracy"], "ordinal_error": m[name]["ordinal_mae"],
                             "severe_error_rate": m[name]["severe_error_rate"]})
    st.dataframe(pd.DataFrame(rows))
    t = test_m["lightgbm"]
    st.write("Per-class recall (test):", t["recall"])
    cm = pd.DataFrame(t["confusion_matrix_rows_true_cols_pred"],
                      index=[f"true {l}" for l in LEVELS], columns=[f"pred {l}" for l in LEVELS])
    st.write("Confusion matrix (test)")
    st.dataframe(cm)
    for f, title in [("feature_importance.csv", "Feature importance (gain)"),
                     ("error_by_cluster.csv", "Error analysis by cluster (test)"),
                     ("worst_cells.csv", "Most error-prone cells (test)")]:
        p = ROOT / "reports" / f
        if p.exists():
            st.write(title)
            st.dataframe(pd.read_csv(p))
```

## Step 4: Run it locally

```powershell
pip install streamlit pydeck
streamlit run app.py
```

Click through **every page**. Try these on purpose, because the grader will:
- Patrol units `0`, `21`, `abc`, `2.5`, empty: each must show a clear red message.
- The last week in the dropdown (live forecast): allocation works, coverage says "not observed yet".
- Move the High multiplier slider: the worst response cost changes immediately (shared graph).

Take screenshots of each page. They are testing evidence for Phase 10.

## Step 5: Requirements and deployment

Create two files.

**`requirements.txt`** (what the deployed app needs; geopandas and osmnx are NOT needed online):

```
streamlit
pandas
numpy
scikit-learn
lightgbm
h3
networkx
pydeck
joblib
pyarrow
```

Then **pin versions** (a missing or newer package is the most common deployment failure):

```powershell
pip freeze | findstr /i "streamlit pandas numpy scikit-learn lightgbm h3 networkx pydeck joblib pyarrow"
```

Copy the exact `name==version` lines it prints into `requirements.txt`.
Create `requirements-dev.txt` with the extra offline packages (`geopandas`, `shapely`, `osmnx`, `matplotlib`, `pytest`) for your team.

**GitHub.** Create a new public repository, then in the project folder:

```powershell
git init
git add app.py requirements.txt src models reports data/processed/app_table.parquet data/processed/cell_static.parquet data/processed/clusters.parquet checks tests README.md
git commit -m "CityMind-Risk"
git branch -M main
git remote add origin https://github.com/<your-user>/citymind-risk.git
git push -u origin main
```

Check that no file is over 100 MB and that `data/raw/` and `crimes_clean.parquet` are not pushed (the `.gitignore` from Phase 1 handles this).

**Streamlit Community Cloud.**
1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app**, choose your repository, branch `main`, main file `app.py`.
3. Under **Advanced settings**, choose the same Python version you use locally (run `python --version`).
4. Deploy and wait a few minutes. Open the URL, click through every page, and put the URL in the report and slides.

If the build fails, the log names the missing package or the version problem; fix `requirements.txt`, push, and it redeploys.

## Gate check for Phase 9

Create `checks/check_phase9.py`:

```python
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))   # lets the check import src/ and splits.py
import pytest
from src.validation import validate_units, validate_radius, validate_steps, validate_week

assert validate_units("10") == 10 and validate_units(1) == 1 and validate_units(20) == 20
for bad in [0, 21, -3, "abc", "", None, 2.5, True]:
    with pytest.raises(ValueError):
        validate_units(bad)
for bad in [0, 4, "x"]:
    with pytest.raises(ValueError):
        validate_radius(bad)
import pandas as pd
avail = list(pd.date_range("2025-10-27", periods=5, freq="7D"))
assert validate_week(avail[0], avail) == avail[0]
with pytest.raises(ValueError):
    validate_week("2020-01-06", avail)
print("PHASE 9 PASSED (now click through the app and confirm the URL works)")
```

```powershell
pip install pytest
python checks\check_phase9.py
```

## Be ready to explain (viva)

- **Trace one input through the app:** week selected, rows of the app table for that week (features built offline by the same `features.py`), `model.predict_proba` on the columns in `feature_list.json`, probabilities written into the shared graph, risk level = argmax, allocation reads the graph.
- **Why is preprocessing consistent between training and prediction?** One function built the feature table for every split, one `feature_list.json` fixes the column order, and the cluster ids come from the saved `kmeans.joblib`.
- **Why text inputs instead of sliders for units and radius?** So that invalid input (letters, decimals, empty) can be rejected with a message, as the statement requires.
- **Why does the app not retrain?** Models are loaded from `models/`; the app only runs inference (small files, quick start on Community Cloud).

## Common errors
- `ModuleNotFoundError: src` on Streamlit Cloud: make sure `src/__init__.py` is committed.
- `FileNotFoundError` for a parquet or json: that file was not committed (check `git status` and `.gitignore`).
- For a blank map, check that the app export contains valid boundary geometry and the forecast table contains all H3 cells.
- App too slow on first load: that is the model and graph being built once; they are cached afterwards.
