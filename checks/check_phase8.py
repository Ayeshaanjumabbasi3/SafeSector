"""Verify replay state, observed coverage and multiclass TreeSHAP additivity."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import LEVEL_NAMES, REPORTS
from src.explain import explain_row
from src.simulate import (COVERAGE_COLUMNS, WEEK, default_weeks, load_replay_inputs, predict_week,
                          run_simulation)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_saved_run():
    dates = ["origin_week", "target_week"]
    result = pd.read_csv(REPORTS / "simulation_summary.csv", parse_dates=dates)
    events = (REPORTS / "event_log.txt").read_text(encoding="utf-8").splitlines()
    require(1 <= len(result) <= 20 and result["step"].to_list() == list(range(1, len(result) + 1)),
            "Missing replay steps in the report.")
    require(result["origin_week"].diff().dropna().eq(WEEK).all() and
            result["target_week"].eq(result["origin_week"] + WEEK).all(),
            "The saved replay calendar or next-week alignment is incorrect.")
    require(result[COVERAGE_COLUMNS].apply(lambda column: column.between(0, 1)).to_numpy().all(),
            "The held-out replay must include all four coverage measures for every observed week.")
    require(np.array_equal(np.isinf(result["worst_high_response_cost"]), result["unreachable_high_cells"].gt(0)),
            "Unreachable High cells must be reflected in the worst response cost.")
    for step in result["step"]:
        messages = [event for event in events if event.startswith(f"Step {step} |")]
        milestones = ["forecast updated", "edge costs recomputed", "expected risk", "actual incidents revealed",
                      "response-cost check"]
        positions = [next((i for i, message in enumerate(messages) if mark in message), -1)
                     for mark in milestones]
        require(positions[0] >= 0 and all(first < second for first, second in zip(positions, positions[1:])),
                f"Missing or out-of-order milestones at step {step}.")
    require(sum("patrol unit moved" in event for event in events) == result["patrol_moves"].sum(),
            "Patrol movement totals differ from the event log.")
    require((REPORTS / "phase8_summary.txt").stat().st_size > 0, "Missing replay interpretation.")
    return result


def check():
    saved = check_saved_run()
    cg, model, feats, table, hist = load_replay_inputs()
    year = pd.read_csv(REPORTS / "test_year_coverage.csv", parse_dates=["origin_week", "target_week"])
    year_weeks = pd.DatetimeIndex(table.loc[table["split"].eq("test"), "week_start"].unique()).sort_values()
    require(pd.DatetimeIndex(year["origin_week"]).equals(year_weeks) and
            year["target_week"].eq(year["origin_week"] + WEEK).all() and
            year[COVERAGE_COLUMNS].apply(lambda column: column.between(0, 1)).to_numpy().all(),
            "Full-year coverage must include all strategies on every test origin.")
    graph, events = cg.G, cg.events
    test_weeks = default_weeks(table, 3)
    latest = table.loc[table["split"].eq("unlabeled"), "week_start"].max()
    result = run_simulation(cg, model, feats, table, [*test_weeks, latest], 5, 1, hist)
    require(cg.G is graph and cg.events is events and cg.G.graph["week_start"] == latest,
            "Replay did not keep and advance the caller's shared graph.")
    require(result["patrol_units"].eq(5).all() and len(cg.patrol_cells()) == 5,
            "Expected five patrol flags at every step.")
    require(result[COVERAGE_COLUMNS].iloc[:3].apply(lambda column: column.between(0, 1)).to_numpy().all() and
            result[COVERAGE_COLUMNS].iloc[-1].isna().all(), "Live and observed coverage are inconsistent.")
    require(any("actual incidents not yet observed" in event for event in cg.events),
            "The event log did not distinguish the unlabeled forecast.")

    live = table.loc[table["week_start"].eq(latest)]
    forecast = predict_week(model, feats, live)
    pd.testing.assert_frame_equal(forecast, predict_week(model, feats, live))
    np.testing.assert_allclose([graph.nodes[cell]["p"] for cell in forecast.index], forecast.to_numpy())
    cell = forecast["p_high"].idxmax()
    row = live.loc[live["cell"].eq(cell)]
    raw = model.predict(row[feats], raw_score=True, validate_features=True)[0]
    max_error = 0.0
    for class_idx in range(len(LEVEL_NAMES)):
        contributions, bias = explain_row(model, row, feats, class_idx, top=len(feats))
        top, same_bias = explain_row(model, row, feats, class_idx)
        require(set(contributions.index) == set(feats) and same_bias == bias and top.equals(contributions.head(8)),
                "TreeSHAP feature order or bias differs between explanation views.")
        error = abs((contributions.sum() + bias) - raw[class_idx])
        require(error < 1e-8, f"TreeSHAP contributions do not recover class {class_idx}'s raw score.")
        max_error = max(max_error, error)

    before = cg.response_costs()
    cg.set_multipliers({0: 1.0, 1: 1.25, 2: 3.0})
    after = cg.response_costs()
    require(cg.G is graph and after.keys() == before.keys() and
            all(after[cell] >= before[cell] for cell in before) and
            any(after[cell] > before[cell] for cell in before),
            "Changing the High multiplier did not update response costs on the same graph.")

    first_week = table.loc[table["week_start"].eq(test_weeks[0])].copy()
    observed = run_simulation(cg, model, feats, first_week, test_weeks[:1], 5, 1, hist)
    actual_plan = cg.patrol_cells()
    first_week["next_count"] = np.nan
    withheld = run_simulation(cg, model, feats, first_week, test_weeks[:1], 5, 1, hist)
    require(actual_plan == cg.patrol_cells() and
            observed["expected_risk_covered"].equals(withheld["expected_risk_covered"]) and
            withheld[COVERAGE_COLUMNS].isna().to_numpy().all(),
            "Withholding next-week outcomes changed the plan or revealed coverage.")
    means = saved[COVERAGE_COLUMNS].mean()
    return "\n".join([
        f"Verified the saved event and coverage reports for {len(saved)} weekly steps.",
        f"Verified coverage for every origin in the {len(year)}-week held-out year.",
        "One graph serves replay, forecast probabilities, patrol flags and response costs.",
        "Withholding actual counts preserves the forecast allocation and suppresses coverage.",
        f"All three TreeSHAP contribution blocks recover raw scores (max error {max_error:.2e}).",
        f"Mean model coverage {means['coverage_model']:.2%} | Random {means['coverage_random']:.2%} | "
        f"Last week {means['coverage_last_week_hot']:.2%} | Training average {means['coverage_historical_hot']:.2%}",
        "PHASE 8 PASSED",
    ]) + "\n"


if __name__ == "__main__":
    report = check()
    (REPORTS / "phase8_gate.txt").write_text(report, encoding="utf-8")
    print(report, end="")
