"""Exercise the deployable dashboard and its shared graph with Streamlit AppTest."""

import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.config import MODELS, OBSERVED_CONTEXT, PROC, REPORTS, ROOT
from src.validation import validate_cell, validate_radius, validate_steps, validate_units, validate_week


def check_inputs():
    for value, expected in [("10", 10), (1, 1), (20, 20), ("7.0", 7)]:
        assert validate_units(value) == expected
    for value in (0, 21, -1, "abc", "", None, 2.5, True, "NaN", "Inf"):
        with pytest.raises(ValueError):
            validate_units(value)
    for validator, limit in ((validate_radius, 3), (validate_steps, 20)):
        assert validator(limit) == limit
        for value in (0, limit + 1, "bad", None):
            with pytest.raises(ValueError):
                validator(value)
    weeks = pd.date_range("2025-10-27", periods=5, freq="W-MON")
    assert validate_week(weeks[0], weeks) == weeks[0]
    for value in ("2020-01-06", None, "2025-10-28", "bad date"):
        with pytest.raises(ValueError):
            validate_week(value, weeks)
    assert validate_cell("a", ["a"]) == "a"
    for value in ("", None, "zzz"):
        with pytest.raises(ValueError):
            validate_cell(value, ["a"])


def check_exports():
    full = pd.read_parquet(PROC / "model_table.parquet")
    exported = pd.read_parquet(PROC / "app_table.parquet")
    expected = full.loc[full["split"].isin(["val", "test", "unlabeled"])]
    pd.testing.assert_frame_equal(exported[full.columns], expected.reset_index(drop=True))
    assert set(OBSERVED_CONTEXT).isdisjoint(json.loads((MODELS / "feature_list.json").read_text()))
    panel = pd.read_parquet(PROC / "panel.parquet", columns=["cell", "week_start", "count"])
    counts = panel.set_index(["cell", "week_start"])["count"]
    for lag in (1, 4, 12):
        keys = pd.MultiIndex.from_arrays(
            [exported["cell"], exported["week_start"] - pd.Timedelta(7 * (lag - 1), unit="D")])
        assert (exported[f"lag_{lag}w"].to_numpy() == counts.reindex(keys).to_numpy()).all()
    assert (exported["mean_4w"] == exported["sum_4w"] / 4).all()
    ranks = pd.read_csv(REPORTS / "hist_rank.csv").set_index("cell")["mean_count"]
    training_mean = full.loc[full["split"].eq("train")].groupby("cell")["count"].mean()
    pd.testing.assert_series_equal(ranks, training_mean.rename("mean_count"))
    roads = pd.read_parquet(PROC / "app_roads.parquet")["path"]
    assert len(roads) > 0 and roads.map(len).ge(2).all()
    meta = json.loads((PROC / "app_metadata.json").read_text(encoding="utf-8"))
    assert len(meta["areas"]) == 77 and meta["grid_cells"] == exported["cell"].nunique()
    assert meta["city_geometry"]["type"] in {"Polygon", "MultiPolygon"}
    assert all(path.stat().st_size < 100_000_000 for path in (
        PROC / "app_table.parquet", PROC / "app_roads.parquet", MODELS / "lgbm.joblib"
    ))


def open_page(app, name, title=None):
    app.sidebar.radio(key="page").set_value(name).run()
    assert not app.exception and not app.error
    assert app.title[0].value == (title or name)


def labeled(elements, label):
    return next(element for element in elements if element.label == label)


def check_app():
    app = AppTest.from_file(ROOT / "app.py", default_timeout=30).run()
    assert not app.exception and not app.error
    open_page(app, "Overview", "Chicago weekly patrol planning")
    graph = app.session_state["cg"]
    assert any(metric.label == "Cleaned incidents" for metric in app.metric)

    open_page(app, "Patrol Allocation")
    app.text_input(key="allocation_units").set_value("abc")
    labeled(app.button, "Run allocation").click().run()
    assert not app.exception and any("must be a number" in message.value for message in app.error)
    assert not graph.patrol_cells()

    app.text_input(key="allocation_units").set_value("5")
    app.text_input(key="allocation_radius").set_value("2")
    labeled(app.button, "Run allocation").click().run()
    assert not app.exception and not app.error and len(graph.patrol_cells()) == 5
    assert graph.G.graph["patrol_radius"] == 2
    assert any("Coverage is unavailable" in message.value for message in app.info)
    before = float(labeled(app.metric, "Worst reachable High cost").value)
    labeled(app.sidebar.slider, "High multiplier").set_value(3.0).run()
    assert not app.exception and graph.mult[2] == 3.0
    assert float(labeled(app.metric, "Worst reachable High cost").value) > before

    open_page(app, "Risk Map")
    labeled(app.checkbox, "Road network").check()
    labeled(app.checkbox, "Patrol coverage").check().run()
    assert not app.exception and not app.error and app.session_state["cg"] is graph
    chart = app.get("vega_lite_chart")[0].proto
    layers = {layer["name"]: layer for layer in json.loads(chart.spec)["layer"]}
    assert {"city-outline", "cell-shading", "major-roads", "patrol-covered", "patrol-markers"}.issubset(layers)
    labeled(app.radio, "Cell shading").set_value("Neighborhood clusters").run()
    assert not app.exception and any("neighborhood groups" in item.value for item in app.caption)
    assert any(item.label == "Neighborhood group profiles" for item in app.expander)

    open_page(app, "Predict a Cell")
    labeled(app.selectbox, "Community area").set_value(1).run()
    assert not app.exception and not app.error
    cell = labeled(app.selectbox, "Cell").value
    assert graph.G.nodes[cell]["community_area"] == 1
    assert set(OBSERVED_CONTEXT + ("road_km_per_km2",)).issubset(graph.G.nodes[cell])
    assert len([metric for metric in app.metric if metric.label.endswith("probability")]) == 3
    assert any("TreeSHAP" in item.value for item in app.caption)

    open_page(app, "Simulation")
    app.text_input(key="simulation_steps").set_value("3")
    app.text_input(key="simulation_units").set_value("4")
    app.text_input(key="simulation_radius").set_value("2")
    labeled(app.button, "Run simulation").click().run()
    assert not app.exception and not app.error and app.session_state["cg"] is graph
    assert len(app.session_state["simulation_result"]) == 3 and len(graph.patrol_cells()) == 4
    assert graph.G.graph["patrol_radius"] == 2
    assert app.sidebar.selectbox(key="origin_week").value == graph.G.graph["week_start"]
    assert any("actual incidents revealed" in element.value for element in app.code)

    open_page(app, "Patrol Allocation")
    assert len(graph.patrol_cells()) == 4
    assert any(item.value == "Observed coverage comparison" for item in app.subheader)
    open_page(app, "Model Evaluation")
    assert any(item.value == "Test confusion matrix" for item in app.subheader)
    assert any(item.label == "Patrol coverage across the test year" for item in app.expander)


if __name__ == "__main__":
    check_inputs()
    check_exports()
    check_app()
    report = (
        "Verified input limits, forecast dates and community/cell selections.\n"
        "Verified the compact deployment table, road paths and training-average baseline.\n"
        "All six pages passed Streamlit AppTest using the saved LightGBM model.\n"
        "Verified map layers, invalid inputs, forecast-only allocation, multiplier changes and replay state.\n"
        "PHASE 9 PASSED (local application)\n"
    )
    (REPORTS / "phase9_gate.txt").write_text(report, encoding="utf-8")
    print(report, end="")
