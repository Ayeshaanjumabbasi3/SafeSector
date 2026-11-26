"""Replay weekly forecasts, patrol allocation and observed coverage on one city graph."""

import argparse
import json
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from src.city_graph import PROB_COLS, CityGraph
from src.config import LEVEL_NAMES, MODELS, PROC, REPORTS, ROOT
from src.explain import explain_row
from src.patrol import coverage_share, greedy_allocate, local_search, objective, random_baseline, top_k_cells


COVERAGE_COLUMNS = ["coverage_model", "coverage_random", "coverage_last_week_hot", "coverage_historical_hot"]
STRATEGIES = ["Model-based allocation", "Random placement (200 trials)", "Last-week hotspots",
              "Training-average hotspots"]
WEEK = pd.Timedelta(7, unit="D")


def predict_week(model, feats, rows):
    """Return class probabilities in graph order using the saved feature order."""
    if rows.empty or not rows["cell"].is_unique:
        raise ValueError("Expected one forecast row per cell.")
    if list(model.classes_) != list(range(len(PROB_COLS))) or list(model.feature_name_) != list(feats):
        raise ValueError("The model classes or feature order do not match the forecast interface.")
    if {"next_count", "next_level"} & set(feats):
        raise ValueError("Forecast features cannot include next-week outcomes.")
    values = model.predict_proba(rows[list(feats)].astype("float32"), validate_features=True)
    return pd.DataFrame(values, index=pd.Index(rows["cell"], name="cell"), columns=PROB_COLS)


def validate_options(steps, k, radius):
    for name, value, maximum in (("steps", steps, 20), ("patrol units", k, 20), ("radius", radius, 3)):
        if isinstance(value, bool) or not isinstance(value, Integral) or not 1 <= value <= maximum:
            raise ValueError(f"Enter {name} as an integer from 1 to {maximum}.")


def record_moves(cg, step, previous, selected):
    added = sorted(selected - previous)
    dropped = sorted(previous - selected)
    moved = min(len(added), len(dropped))
    for old, new in zip(dropped, added):
        cg.log(step, f"patrol unit moved from {old} to {new}")
    for new in added[moved:]:
        cg.log(step, f"patrol unit placed at {new}")
    for old in dropped[moved:]:
        cg.log(step, f"patrol unit removed from {old}")
    if not added and not dropped:
        cg.log(step, "allocation unchanged")
    return moved


def run_simulation(cg, model, feats, table, weeks, k, radius, hist, *, on_step=None):
    """Replay the supplied origins in order and update the caller's graph in place."""
    origins = pd.DatetimeIndex(weeks)
    validate_options(len(origins), k, radius)
    return replay(cg, model, feats, table, origins, k, radius, hist, on_step=on_step)


def replay(cg, model, feats, table, origins, k, radius, hist, *, on_step=None):
    if (origins.hasnans or not origins.is_unique or not origins.is_monotonic_increasing or
            not origins.isin(table["week_start"]).all()):
        raise ValueError("Choose distinct forecast origins from the data in chronological order.")
    if set(hist) != set(cg.G) or not all(np.isfinite(v) and v >= 0 for v in hist.values()):
        raise ValueError("Expected a finite training mean for every graph cell.")
    by_week = table.loc[table["week_start"].isin(origins)].groupby("week_start", sort=False)
    if any(not rows["cell"].is_unique or set(rows["cell"]) != set(cg.G) for _, rows in by_week):
        raise ValueError("Every selected week must contain one row for every graph cell.")

    cg.events.clear()
    historical_plan = top_k_cells(hist, k)
    records = []
    for step, origin in enumerate(origins, start=1):
        rows = by_week.get_group(origin)
        previous = set(cg.patrol_cells()) if step > 1 else set()
        forecast = predict_week(model, feats, rows)
        cg.set_week(rows)
        cg.set_risk(forecast)
        high_cells = {cell for cell, node in cg.G.nodes(data=True) if node["risk_level"] == 2}
        cg.log(step, f"Origin {origin.date()} forecast updated for {len(rows)} cells ({len(high_cells)} High)")
        cg.log(step, f"edge costs recomputed (Low ×{cg.mult[0]}, Medium ×{cg.mult[1]}, High ×{cg.mult[2]})")

        selected = local_search(cg, greedy_allocate(cg, k, radius), radius)
        cg.set_patrols(selected, radius=radius)
        patrol = cg.patrol_cells()
        moved = record_moves(cg, step, previous, set(patrol))
        expected_risk = objective(cg, patrol, radius)
        cg.log(step, f"{len(patrol)} patrol units at radius {radius} covered {expected_risk:.2f} expected risk")

        actual = rows.set_index("cell")["next_count"]
        if actual.isna().any() and actual.notna().any():
            raise ValueError(f"Next-week counts are incomplete for origin {origin.date()}.")
        observed = actual.dropna()
        if not np.isfinite(observed.to_numpy()).all() or observed.lt(0).any():
            raise ValueError(f"Invalid observed counts for origin {origin.date()}.")
        incidents = observed.to_dict()
        last = {cell: node["count"] for cell, node in cg.G.nodes(data=True)}
        model_coverage = coverage_share(cg, patrol, radius, incidents)
        if observed.empty:
            cg.log(step, "actual incidents not yet observed for the target week")
        elif actual.sum() == 0:
            cg.log(step, "actual incidents revealed as zero for the target week")
        else:
            cg.log(step, f"actual incidents revealed with {model_coverage:.2%} coverage")

        costs = cg.response_costs()
        unreachable = high_cells - costs.keys()
        reachable_costs = [costs[cell] for cell in high_cells & costs.keys()]
        worst_reachable = max(reachable_costs, default=float("nan"))
        worst = float("inf") if unreachable else max(reachable_costs, default=0.0)
        cg.log(step, f"response-cost check found {len(unreachable)} unreachable High cells")
        records.append({
            "step": step,
            "origin_week": origin.date(),
            "target_week": (origin + WEEK).date(),
            "patrol_units": len(patrol),
            "radius": radius,
            "patrol_moves": moved,
            "expected_risk_covered": expected_risk,
            "coverage_model": model_coverage,
            "coverage_random": random_baseline(cg, k, radius, incidents),
            "coverage_last_week_hot": coverage_share(cg, top_k_cells(last, k), radius, incidents),
            "coverage_historical_hot": coverage_share(cg, historical_plan, radius, incidents),
            "worst_high_response_cost": worst,
            "worst_reachable_high_response_cost": worst_reachable,
            "n_high_cells": len(high_cells),
            "unreachable_high_cells": len(unreachable),
        })
        if on_step is not None:
            on_step(step)
    return pd.DataFrame(records)


def default_weeks(table, steps):
    validate_options(steps, 1, 1)
    weeks = sorted(table.loc[table["split"].eq("test"), "week_start"].unique())
    if len(weeks) < steps:
        raise ValueError("The requested replay exceeds the available test weeks.")
    return weeks[:steps]


def load_replay_inputs():
    from src.features import attach_observed_context

    observed = pd.read_parquet(PROC / "panel.parquet", columns=["cell", "week_start", "count"])
    table = attach_observed_context(pd.read_parquet(PROC / "model_table.parquet"), observed)
    feats = json.loads((MODELS / "feature_list.json").read_text(encoding="utf-8"))
    model = joblib.load(MODELS / "lgbm.joblib")
    static = pd.read_parquet(PROC / "cell_static.parquet").merge(
        pd.read_parquet(PROC / "clusters.parquet"), on="cell", validate="one_to_one")
    hist = table.loc[table["split"].eq("train")].groupby("cell")["count"].mean().to_dict()
    return CityGraph(static), model, feats, table, hist


def summarize(cg, model, feats, table, result):
    means = result[COVERAGE_COLUMNS].mean()
    reachable = result["worst_reachable_high_response_cost"].max()
    high = {cell for cell, node in cg.G.nodes(data=True) if node["risk_level"] == 2}
    candidates = high or set(cg.G)
    example = min(candidates, key=lambda cell: (-cg.G.nodes[cell]["p"][2], cell))
    origin = cg.G.graph["week_start"]
    row = table.loc[table["week_start"].eq(origin) & table["cell"].eq(example)]
    contributions, bias = explain_row(model, row, feats, class_idx=2, top=len(feats))
    lines = [
        "CityMind-Risk Phase 8 weekly replay and explanation",
        f"Origins {result['origin_week'].iloc[0]} through {result['origin_week'].iloc[-1]} | "
        f"{len(result)} steps | {result['patrol_units'].iloc[0]} units | radius {result['radius'].iloc[0]}",
        "Mean observed incident coverage per week",
        *(f"  {name} {mean:.2%}" for name, mean in zip(STRATEGIES, means)),
        "Model-based coverage differences in percentage points",
        *(f"  Compared with {name.lower()} {(means.iloc[0] - mean) * 100:+.2f}"
          for name, mean in zip(STRATEGIES[1:], means.iloc[1:])),
        f"Weeks with unreachable High cells {result['unreachable_high_cells'].gt(0).sum()} of {len(result)}",
        f"Maximum response cost among reachable High cells {reachable:.2f} cost units",
        "TreeSHAP example for the final origin",
        f"  Cell {example} | Origin {origin.date()} | Predicted {LEVEL_NAMES[cg.G.nodes[example]['risk_level']]}",
        f"  High probability {cg.G.nodes[example]['p'][2]:.2%}",
        f"  High class bias {bias:+.4f} | Raw score from all contributions and bias {contributions.sum() + bias:+.4f}",
        "  Largest contributions in raw-score units",
        *(f"    {feature} {value:+.4f}" for feature, value in contributions.head(8).items()),
    ]
    return "\n".join(lines) + "\n"


def main(steps=12, k=10, radius=1):
    validate_options(steps, k, radius)
    cg, model, feats, table, hist = load_replay_inputs()
    result = run_simulation(cg, model, feats, table, default_weeks(table, steps), k, radius, hist)
    report = summarize(cg, model, feats, table, result)
    with TemporaryDirectory(prefix=".replay-", dir=ROOT) as staged:
        stage = Path(staged)
        result.to_csv(stage / "simulation_summary.csv", index=False)
        (stage / "event_log.txt").write_text("\n".join(cg.events) + "\n", encoding="utf-8")
        (stage / "phase8_summary.txt").write_text(report, encoding="utf-8")
        for item in stage.iterdir():
            item.replace(REPORTS / item.name)
    print(result[["step", "origin_week", *COVERAGE_COLUMNS, "unreachable_high_cells"]].round(4)
          .to_string(index=False))
    print(report, end="")


def evaluate_test_year(k=10, radius=1):
    """Evaluate every held-out origin while keeping the interactive replay limit."""
    validate_options(1, k, radius)
    cg, model, feats, table, hist = load_replay_inputs()
    origins = pd.DatetimeIndex(table.loc[table["split"].eq("test"), "week_start"].unique()).sort_values()
    if origins.empty or not origins.equals(pd.date_range(origins[0], origins[-1], freq="W-MON")):
        raise ValueError("The test split must contain a complete weekly calendar.")
    result = replay(cg, model, feats, table, origins, k, radius, hist)
    means = result[COVERAGE_COLUMNS].mean()
    lines = [
        f"Held-out coverage across {len(result)} test weeks with {k} units and a {radius}-hop radius",
        *(f"{name} {mean:.2%}" for name, mean in zip(STRATEGIES, means)),
        *(f"Model coverage exceeded {name.lower()} in "
          f"{result['coverage_model'].gt(result[column]).sum()} of {len(result)} weeks."
          for name, column in zip(STRATEGIES[1:], COVERAGE_COLUMNS[1:])),
        f"Weeks with unreachable High-risk cells {result['unreachable_high_cells'].gt(0).sum()}",
    ]
    report = "\n".join(lines) + "\n"
    result.to_csv(REPORTS / "test_year_coverage.csv", index=False)
    (REPORTS / "test_year_coverage.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steps", type=int, nargs="?", default=12)
    parser.add_argument("units", type=int, nargs="?", default=10)
    parser.add_argument("radius", type=int, nargs="?", default=1)
    parser.add_argument("--test-year", action="store_true", help="Evaluate all held-out weeks offline.")
    args = parser.parse_args()
    try:
        if args.test_year:
            evaluate_test_year(args.units, args.radius)
        else:
            main(args.steps, args.units, args.radius)
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
