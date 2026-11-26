# Phase 10: Testing, Evidence, Report, Slides and Viva Preparation

**Depends on:** the deployed app and every earlier phase (`src/validation.py`, `src/city_graph.py`, `src/patrol.py`, `src/simulate.py`, `models/lgbm.joblib`, `reports/*`)
**Gate to start:** `python checks\check_phase9.py` prints `PHASE 9 PASSED` and your Streamlit URL opens
**Produces:** `tests/`, `test_log.txt`, screenshots, the report, the slides, the submission zip
**Rubric:** Testing and reliability (12), Individual viva (10), Live modification (10), Report/code/presentation (12), Overall demonstration (10)
**Planned days:** 4 Dec testing, 5 Dec report/slides/viva, 6 Dec final checks and submission

---

## Local implementation and evidence

- [Automated test log](../test_log.txt) with 53 passing tests.
- [Manual acceptance cases](../reports/manual_test_cases.txt) with 13 scenarios and exact expected values.
- [October patrol allocation screenshot](../reports/screenshots/10-october-allocation.png), [final forecast screenshot](../reports/screenshots/11-final-forecast.png), [invalid-input screenshot](../reports/screenshots/12-invalid-patrol-units.png), [cell explanation screenshot](../reports/screenshots/13-high-cell-shap.png), and [test-year coverage screenshot](../reports/screenshots/14-test-year-coverage.png).
- [Project report](../submission/Safe_Sector_Report.pdf), [slides](../submission/Safe_Sector_Slides.pptx), and [viva sheet](../submission/Safe_Sector_Viva_Cheat_Sheet.pdf).

The local app passed verification. The public URL, every member's demo rehearsal, and GCR upload are pending.

## Part A: Automated tests (4 Dec)

Create three files in `tests/`. Run all with `python -m pytest -v` from the project root.

### `tests/test_validation.py`

```python
import pandas as pd
import pytest
from src.validation import validate_units, validate_radius, validate_steps, validate_week, validate_cell


@pytest.mark.parametrize("v, expected", [("10", 10), (1, 1), (20, 20), ("7.0", 7)])
def test_units_valid(v, expected):
    assert validate_units(v) == expected          # representative and boundary values


@pytest.mark.parametrize("bad", [0, 21, -1, 500, "abc", "", "  ", None, 2.5, True])
def test_units_invalid(bad):
    with pytest.raises(ValueError):
        validate_units(bad)


@pytest.mark.parametrize("bad", [0, 4, "x", None])
def test_radius_invalid(bad):
    with pytest.raises(ValueError):
        validate_radius(bad)


def test_steps_boundaries():
    assert validate_steps(1) == 1 and validate_steps(20) == 20
    for bad in (0, 21):
        with pytest.raises(ValueError):
            validate_steps(bad)


def test_week_range():
    avail = list(pd.date_range("2025-10-27", periods=5, freq="7D"))
    assert validate_week(avail[2], avail) == avail[2]
    for bad in ("2020-01-06", None, "2025-10-28"):      # outside range, missing, not a Monday
        with pytest.raises(ValueError):
            validate_week(bad, avail)


def test_cell():
    assert validate_cell("a", ["a", "b"]) == "a"
    for bad in ("", None, "zzz"):
        with pytest.raises(ValueError):
            validate_cell(bad, ["a", "b"])
```

### `tests/test_graph_patrol.py`

```python
import h3
import numpy as np
import pandas as pd
import pytest
from src.city_graph import CityGraph
from src.patrol import greedy_allocate, local_search, objective, coverage_share


@pytest.fixture()
def city():
    center = h3.latlng_to_cell(41.88, -87.63, 8)
    cells = sorted(h3.grid_disk(center, 3))
    static = pd.DataFrame({"cell": cells, "lat": [h3.cell_to_latlng(c)[0] for c in cells],
                           "lng": [h3.cell_to_latlng(c)[1] for c in cells], "cluster": 0})
    cg = CityGraph(static)
    p = np.random.default_rng(0).dirichlet([1, 1, 1], size=len(cells))
    cg.set_risk(pd.DataFrame(p, index=cells, columns=["p_low", "p_med", "p_high"]))
    return cg, cells


def test_greedy_basic(city):
    cg, cells = city
    g = greedy_allocate(cg, 3, 1)
    assert len(g) == 3 and len(set(g)) == 3


def test_local_search_never_worse(city):
    cg, _ = city
    g = greedy_allocate(cg, 3, 1)
    assert objective(cg, local_search(cg, g, 1), 1) >= objective(cg, g, 1) - 1e-9


def test_more_units_never_cover_less(city):
    cg, _ = city
    assert objective(cg, greedy_allocate(cg, 5, 1), 1) >= objective(cg, greedy_allocate(cg, 3, 1), 1)


def test_larger_radius_never_covers_less(city):
    cg, _ = city
    g = greedy_allocate(cg, 3, 1)
    assert objective(cg, g, 2) >= objective(cg, g, 1)


def test_boundary_more_units_than_cells(city):
    cg, cells = city
    assert len(greedy_allocate(cg, 1000, 1)) <= len(cells)


def test_shared_graph_multiplier_is_immediate(city):
    cg, _ = city
    cg.set_multipliers({0: 1.0, 1: 1.25, 2: 2.5})
    hi = next(v for v, d in cg.G.nodes(data=True) if d["risk_level"] == 2)
    u = next(iter(cg.G.predecessors(hi)))
    assert cg.G[u][hi]["cost"] == 2.5


def test_coverage_share_edges(city):
    cg, cells = city
    g = greedy_allocate(cg, 3, 1)
    assert abs(coverage_share(cg, cells, 1, {c: 1 for c in cells}) - 1.0) < 1e-9
    assert np.isnan(coverage_share(cg, g, 1, {c: 0 for c in cells}))
```

### `tests/test_model.py`

```python
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
needed = [ROOT / "models" / "lgbm.joblib", ROOT / "models" / "feature_list.json",
          ROOT / "data" / "processed" / "app_table.parquet"]
pytestmark = pytest.mark.skipif(not all(p.exists() for p in needed), reason="model files missing")


@pytest.fixture(scope="module")
def assets():
    model = joblib.load(ROOT / "models" / "lgbm.joblib")
    feats = json.load(open(ROOT / "models" / "feature_list.json"))
    table = pd.read_parquet(ROOT / "data" / "processed" / "app_table.parquet")
    return model, feats, table


def test_probabilities_valid(assets):
    model, feats, table = assets
    p = model.predict_proba(table[feats].head(200).astype("float32"))
    assert p.shape[1] == 3 and np.allclose(p.sum(axis=1), 1, atol=1e-5) and (p >= 0).all()


def test_same_input_same_output(assets):
    model, feats, table = assets
    x = table[feats].head(20).astype("float32")
    assert np.allclose(model.predict_proba(x), model.predict_proba(x))


def test_feature_order_matches_training(assets):
    model, feats, _ = assets
    assert model.n_features_in_ == len(feats)


def test_hotter_history_does_not_lower_high_probability(assets):
    """Sanity: a cell with many recent incidents should not be less likely High than the same cell with none."""
    model, feats, table = assets
    x = table[feats].head(1).astype("float32").copy()
    cold, hot = x.copy(), x.copy()
    for c in ["cnt_1w", "sum_4w", "sum_12w", "nbr_cnt_1w", "nbr_sum_4w"]:
        cold[c], hot[c] = 0.0, 50.0
    assert model.predict_proba(hot)[0, 2] >= model.predict_proba(cold)[0, 2]
```

Run and **save the log as evidence**:

```powershell
pip install pytest
python -m pytest -v > test_log.txt
type test_log.txt
```

If `test_hotter_history...` fails, it is a real finding about your model (it learned a non-monotone pattern); keep it in the report as an observation rather than deleting it.

## Part B: Manual testing in the app (screenshots)

Fill this table while using the deployed URL. The screenshot or log of each row is your evidence (12 marks).

| # | Type | Input | Expected | Actual | Screenshot |
|---|---|---|---|---|---|
| 1 | Representative | Last test week, 10 units, radius 1 | Map, plan, coverage table with 4 strategies | | |
| 2 | Representative | Live forecast week, 10 units | Plan shown; "not observed yet" message | | |
| 3 | Representative | Predict a Cell, a High cell, explain class High | Probabilities + contribution chart | | |
| 4 | Boundary | Units = 1 | One patrol unit | | |
| 5 | Boundary | Units = 20, radius 3 | Works, large coverage | | |
| 6 | Invalid | Units = 0 | Red message: between 1 and 20 | | |
| 7 | Invalid | Units = 21 or 500 | Red message | | |
| 8 | Invalid | Units = `abc`, empty, `2.5` | Red message each | | |
| 9 | Invalid | Radius = 0 or 4 | Red message | | |
| 10 | Invalid | Simulation steps = 0 or 21 | Red message | | |
| 11 | Integration | Move the High multiplier slider, rerun allocation | Worst response cost changes immediately | | |
| 12 | Consistency | Same inputs twice | Identical result | | |
| 13 | Simulation | 12 steps, 10 units, radius 1 | Chart, table, event log with moves | | |

Add a short "bugs found and fixed" list. Graders like honest testing.

## Part C: Report outline (5 Dec), one section per rubric row

Use the Markdown statement (`00_...md`) and your phase notes. Suggested chapters:

1. **Problem definition and justification** (6): users, input, output, measurable objectives (Section 1.1 of the statement).
2. **Dataset and preprocessing** (8): sources and links, access date, cleaning report with all counts, violent-only decision, node and cell construction (Phase 2), label definition and tie rule, features and target table (Phase 5), time split with leakage rules and the leakage test output.
3. **Methodology and algorithms** (20): pipeline diagram (Figure 1 of the statement), K-Means (Phase 4) with k selection, LightGBM and Logistic Regression (Phase 6), greedy coverage and local search, Dijkstra (Phase 7). For each: why chosen, one alternative considered and why not.
4. **Implementation** (15): project structure, shared graph design, how preprocessing is kept consistent at inference, deployment.
5. **Testing** (12): Part A log and Part B table with screenshots.
6. **Results** (12): validation and test tables, confusion matrix, per-class recall, ordinal error, baseline comparison, error analysis by cluster and by cell, the simulation results with the four strategies, SHAP-style explanation. Interpret honestly, including where the model fails.
7. **Ethics, limitations and fairness**: reported crime is not actual crime; **feedback loop** of predictive policing; demographic features excluded and why; block-level locations; ACS estimates; level shift between training and test years; Chicago only; human decision support, not replacement.
8. **Conclusion and future work**: for example hourly resolution, more features, calibration, fairness audit across community areas.
9. **References**: the dataset citation (access date 25 November 2026), LightGBM, H3, OSMnx, SHAP papers, scikit-learn.

**Slides (about 12):** problem and motivation; data and cleaning; split and leakage control; grid and label; features; K-Means; classifier and results; patrol allocation; simulation and results; app screenshots and URL; testing; limitations and ethics; conclusion.

## Part D: Viva preparation (every member must pass)

Each member should be able to trace **one input** from raw data to the screen: incident row, H3 cell, weekly count, features at week t (cnt_1w, sum_4w, neighbours, cluster one-hot), `predict_proba`, risk written into the shared graph, greedy allocation, coverage against next week's actual count.

Practise answering these without looking at the code.

| Question | Short answer |
|---|---|
| Why is this machine learning and not a rule-based program? | The classifier learns the mapping from history and place features to next-week risk from labelled data; the risk is never hard-coded. |
| Why time-based split? | The model forecasts the future; random splitting trains on weeks after the test weeks (leakage). |
| How did you prevent leakage? | History weeks reserved, gaps between splits, node list and scalers from training only, backward-only features, cut-off test, test scored once. |
| Why is the label relative to the week? | Absolute levels shifted between years; relative classes stay balanced; ties get the same class. |
| K-Means steps and why standardise? | Assign to nearest centre, recompute means, repeat; distance-based so scales must match. |
| Silhouette score? | (b - a) / max(a, b), cohesion versus separation. |
| How does gradient boosting work? | Sequentially fits small trees to the errors of the current ensemble, adds them with a learning rate; softmax over three classes. |
| Why macro-F1 and ordinal error? | Class-balanced score; High-as-Low is worse than High-as-Medium. |
| Why does greedy coverage work well? | Coverage is monotone submodular; greedy gives at least 1 - 1/e of optimum. |
| Dijkstra complexity and why valid here? | O((V + E) log V) with a heap; all edge costs positive. |
| Did you beat the baseline? | Answer with your real numbers and what they mean, including where you did not. |
| What are the ethical risks? | Feedback loop, reporting bias, misuse as sole decision maker; mitigated by excluding demographics and keeping a human in the loop. |
| What would you change with more time? | Hourly resolution, calibration, community-level fairness audit, more years of OSM history. |

## Part E: Live-modification drills (practise each; time yourself)

The examiner will change a constraint on the spot. For each, know **which file and which value**, what to rerun, and what to say about the effect.

| Change requested | Where | Rerun | Effect to explain |
|---|---|---|---|
| Patrol units 10 to 15 | app input or `k` in `simulate.py` | allocation / simulation | Coverage rises with diminishing returns |
| Coverage radius 1 to 2 | app input or `RADIUS` | allocation | Each unit covers about 19 cells instead of 7 |
| Risk multipliers 1.25/1.5 to 1.5/2.0 | sidebar sliders or `MULTIPLIERS` in `config.py` | response costs | Worst-case response cost to High cells grows; allocation unchanged because it uses risk scores, not costs |
| Risk score weights 1/2/3 to 1/3/9 | `RISK_WEIGHTS` in `config.py` | allocation (re-instantiate the graph) | Allocation shifts towards High cells |
| H3 resolution 8 to 7 | `H3_RES` in `config.py` | Phases 2, 3, 4, 5, 6 in order (about 30 minutes; do not do this live unless you scripted it, or explain the chain) | Fewer, larger cells, fewer empty weeks |
| Label definition: top third to top quarter High | the `np.select` thresholds in `src/grid.py` | Phases 2, 5, 6 | Rarer High class, lower recall for High |
| Split dates | `splits.py` | Phases 2, 5, 6 | Different train/val/test, new metrics |
| Different crime types (for example only ROBBERY and HOMICIDE) | `VIOLENT` in `clean_data.py` | Phase 1 onward | Sparser counts, harder task |
| Add or remove a feature | `DYNAMIC` / `STATIC` in `src/features.py` | Phases 5, 6 | Show the macro-F1 change on validation |

Write a **one-page cheat sheet** with this table for each member. Rehearse at least three drills on your own laptop before 7 December.

## Part F: Final checklist (6 Dec)

- [ ] Source code zipped, organised, commented; `README.md` explains how to run (`pip install -r requirements.txt`, `streamlit run app.py`)
- [ ] Report (PDF) with all chapters above
- [ ] Slides
- [ ] Evidence folder: `test_log.txt`, test screenshots, cleaning report, leakage-check output, metrics JSON, simulation summary
- [ ] Streamlit URL works on a phone and a laptop; URL in the report and slides
- [ ] Every member has the project **running locally on their own laptop** (-20% if not)
- [ ] Everything submitted on GCR as one zip before the deadline (6 Dec)
- [ ] Demo rehearsal: open app, run allocation, run simulation, explain a High cell, show metrics (under 5 minutes)

## Common problems
- A test fails: read the assertion, fix the bug or document the finding; do not delete the test.
- Cloud app sleeps: open it a few minutes before your demo slot to wake it, and keep the local copy running as the backup.
