"""Compare the running app's outputs with the frozen Phase 10 examples."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.config import ROOT
from src.simulate import COVERAGE_COLUMNS


EXPECTED = json.loads((Path(__file__).parent / "fixtures" / "phase10_expected.json").read_text(encoding="utf-8"))


@pytest.fixture
def app():
    demo = AppTest.from_file(ROOT / "app.py", default_timeout=45).run()
    assert not demo.exception
    return demo


def widget(elements, label):
    return next(element for element in elements if element.label == label)


def frame(app, column):
    return next(element.value for element in app.dataframe if column in element.value.columns)


def navigate(app, page, origin=None):
    app.sidebar.radio(key="page").set_value(page)
    if origin:
        app.sidebar.selectbox(key="origin_week").set_value(pd.Timestamp(origin))
    app.run()
    assert not app.exception and not app.error


def allocate(app, case):
    navigate(app, "Patrol Allocation", case["origin"])
    app.text_input(key="allocation_units").set_value(str(case["units"]))
    app.text_input(key="allocation_radius").set_value(str(case["radius"]))
    widget(app.button, "Run allocation").click().run()
    assert not app.exception and not app.error


def check_allocation(app, case):
    plan = frame(app, "H3 cell")
    assert plan["H3 cell"].to_list() == case["patrol_cells"]
    assert plan["Community area"].to_list() == case["communities"]
    assert int(widget(app.metric, "Patrol units").value) == case["units"]
    assert float(widget(app.metric, "Worst reachable High cost").value) == case["worst_reachable_high_cost"]
    assert int(widget(app.metric, "Unreachable High cells").value) == case["unreachable_high"]
    assert any(f"Expected risk covered {case['expected_risk']:.1f}" in caption.value for caption in app.caption)
    if case["coverage"] is None:
        assert any("Coverage is unavailable" in item.value for item in app.info)
        assert not any("Observed incidents covered" in item.value.columns for item in app.dataframe)
    else:
        coverage = frame(app, "Observed incidents covered")["Observed incidents covered"]
        assert coverage.to_list() == pytest.approx(list(case["coverage"].values()), abs=1e-12)


@pytest.mark.parametrize("name", ["first_test", "last_test", "forecast_only", "one_unit", "twenty_units"])
def test_allocation_matches_exact_cells_and_scores(app, name):
    case = EXPECTED["allocations"][name]
    allocate(app, case)
    check_allocation(app, case)


def test_repeat_allocation_and_live_cost_change(app):
    case = EXPECTED["allocations"]["first_test"]
    allocate(app, case)
    graph = app.session_state["cg"]
    widget(app.button, "Run allocation").click().run()
    check_allocation(app, case)
    widget(app.sidebar.slider, "High multiplier").set_value(3.0).run()
    assert app.session_state["cg"] is graph
    check_allocation(app, EXPECTED["allocations"]["higher_multiplier"])


@pytest.mark.parametrize("field,value,message", [
    ("allocation_units", "0", "Patrol units must be between 1 and 20."),
    ("allocation_units", "21", "Patrol units must be between 1 and 20."),
    ("allocation_units", "500", "Patrol units must be between 1 and 20."),
    ("allocation_units", "abc", "Patrol units must be a number."),
    ("allocation_units", "", "Enter a whole number for patrol units."),
    ("allocation_units", "2.5", "Patrol units must be a finite whole number."),
    ("allocation_radius", "0", "Coverage radius must be between 1 and 3 hops."),
    ("allocation_radius", "4", "Coverage radius must be between 1 and 3 hops."),
])
def test_invalid_allocation_shows_exact_error(app, field, value, message):
    navigate(app, "Patrol Allocation")
    app.text_input(key=field).set_value(value)
    widget(app.button, "Run allocation").click().run()
    assert not app.exception
    assert [item.value for item in app.error] == [message]
    assert app.session_state["cg"].patrol_cells() == []


@pytest.mark.parametrize("value", ["0", "21"])
def test_invalid_simulation_shows_exact_error(app, value):
    navigate(app, "Simulation")
    app.text_input(key="simulation_steps").set_value(value)
    widget(app.button, "Run simulation").click().run()
    assert not app.exception
    assert [item.value for item in app.error] == ["Simulation steps must be between 1 and 20."]


def test_cell_probabilities_and_explanation(app):
    expected = EXPECTED["cell_prediction"]
    navigate(app, "Predict a Cell", expected["origin"])
    widget(app.selectbox, "Community area").set_value(expected["area_id"]).run()
    widget(app.selectbox, "Cell").set_value(expected["cell"]).run()
    widget(app.selectbox, "Explain class").set_value(2).run()
    assert not app.exception and not app.error
    assert f"{expected['level']} risk · {expected['community']}" in [item.value for item in app.subheader]
    for label, probability in expected["probabilities"].items():
        assert widget(app.metric, f"{label} probability").value == f"{probability:.1%}"
    contributions = frame(app, "Feature").set_index("Feature")["contribution"].to_dict()
    assert contributions == pytest.approx(expected["top_high_contributions"], abs=1e-10)
    assert frame(app, "Measure")["Value"].iloc[:4].to_list() == list(expected["observed"].values())


def test_simulation_replay_and_evaluation(app):
    navigate(app, "Simulation")
    widget(app.button, "Run simulation").click().run()
    assert not app.exception and not app.error
    result = app.session_state["simulation_result"]
    expected = EXPECTED["simulation"]
    assert len(result) == expected["steps"] and result["patrol_moves"].sum() == expected["moves"]
    assert result["origin_week"].iloc[-1].isoformat() == expected["last_origin"]
    assert result["target_week"].iloc[-1].isoformat() == expected["last_target"]
    assert result[COVERAGE_COLUMNS].mean().to_dict() == pytest.approx(expected["mean_coverage"], abs=1e-12)
    assert result[COVERAGE_COLUMNS].iloc[0].to_dict() == pytest.approx(expected["first"], abs=1e-12)
    assert result[COVERAGE_COLUMNS].iloc[-1].to_dict() == pytest.approx(expected["last"], abs=1e-12)
    assert any("patrol unit moved" in event.value for event in app.code)
    navigate(app, "Model Evaluation")
    metrics = frame(app, "Macro-F1")
    test = metrics.loc[metrics["Split"].eq("Test")].set_index("Model")
    assert test.loc["LightGBM", "Macro-F1"] == EXPECTED["evaluation"]["model"]["macro_f1"]
    assert test.loc["Last-week baseline", "Macro-F1"] == EXPECTED["evaluation"]["baseline_macro_f1"]
    np.testing.assert_array_equal(frame(app, "Predicted High"), EXPECTED["evaluation"]["model"][
        "confusion_matrix_rows_true_cols_pred"])
    assert any(f"{EXPECTED['evaluation']['year_weeks']} held-out weeks" in note.value for note in app.caption)
