"""Run the shared graph and allocation demonstration for one held-out week."""

import argparse
import json

import joblib
import pandas as pd

from src.city_graph import PROB_COLS, CityGraph
from src.config import MODELS, PROC, REPORTS
from src.features import attach_observed_context
from src.patrol import (coverage_share, greedy_allocate, local_search, objective, random_baseline,
                        top_k_cells)


def demo(week=None, k=10, radius=1):
    table = pd.read_parquet(PROC / "model_table.parquet")
    features = json.loads((MODELS / "feature_list.json").read_text(encoding="utf-8"))
    model = joblib.load(MODELS / "lgbm.joblib")
    static = pd.read_parquet(PROC / "cell_static.parquet").merge(
        pd.read_parquet(PROC / "clusters.parquet"), on="cell", validate="one_to_one")
    cg = CityGraph(static)

    test = table.loc[table["split"].eq("test")]
    week = test["week_start"].min() if week is None else pd.Timestamp(week)
    rows = test.loc[test["week_start"].eq(week)]
    if rows.empty:
        raise ValueError("Choose a Monday in the held-out test split.")

    observed = pd.read_parquet(PROC / "panel.parquet", columns=["cell", "week_start", "count"])
    rows = attach_observed_context(rows, observed)
    cg.set_week(rows)
    probabilities = model.predict_proba(rows[features].astype("float32"), validate_features=True)
    cg.set_risk(pd.DataFrame(probabilities, index=rows["cell"], columns=PROB_COLS))
    cg.log(1, f"Forecast updated for {len(rows):,} cells from origin {week.date()}.")
    cg.log(1, "Edge costs recomputed using the destination risk multipliers.")
    greedy = greedy_allocate(cg, k, radius)
    selected = local_search(cg, greedy, radius)
    cg.set_patrols(selected)
    cg.log(1, f"Placed {len(cg.patrol_cells())} units at radius {radius}.")

    actual = rows.set_index("cell")["next_count"].to_dict()
    last = {cell: node["count"] for cell, node in cg.G.nodes(data=True)}
    historical = table.loc[table["split"].eq("train")].groupby("cell")["count"].mean().to_dict()
    coverage = {
        "Model-based plan": coverage_share(cg, cg.patrol_cells(), radius, actual),
        "Random placement, mean of 200 trials": random_baseline(cg, k, radius, actual),
        "Last-week hotspots": coverage_share(cg, top_k_cells(last, k), radius, actual),
        "Training-average hotspots": coverage_share(cg, top_k_cells(historical, k), radius, actual),
    }
    costs = cg.response_costs()
    high = {cell for cell, node in cg.G.nodes(data=True) if node["risk_level"] == 2}
    cg.log(1, f"Next-week incident coverage measured at {coverage['Model-based plan']:.2%}.")
    return cg, greedy, coverage, high, costs


def main(week=None, k=10, radius=1):
    cg, greedy, coverage, high, costs = demo(week, k, radius)
    origin = cg.G.graph["week_start"]
    target = origin + pd.Timedelta(7, unit="D")
    worst_reachable = max((costs[cell] for cell in high & costs.keys()), default=None)
    reachable_display = "n/a" if worst_reachable is None else f"{worst_reachable:.2f} cost units"
    worst = cg.worst_high_cost()
    worst_display = "unreachable" if worst == float("inf") else f"{worst:.2f} cost units"
    lines = [
        "CityMind-Risk Phase 7 held-out week demonstration",
        f"Origin {origin.date()} | Target {target.date()} | Units {k} | Radius {radius}",
        f"Shared grid {cg.G.number_of_nodes():,} cells and {cg.G.number_of_edges():,} directed edges",
        f"Expected risk covered by greedy {objective(cg, greedy, radius):.2f}, "
        f"after swaps {objective(cg, cg.patrol_cells(), radius):.2f}",
        "Share of observed next-week incidents covered",
        *(f"  {name} {share:.2%}" for name, share in coverage.items()),
        f"Predicted High cells {len(high)} | Unreachable High cells {len(high - costs.keys())}",
        f"Worst response cost to a High cell {worst_display}",
        f"Worst response cost among reachable High cells {reachable_display}",
        "Patrol cells " + ", ".join(cg.patrol_cells()),
        "Event log",
        *cg.events,
    ]
    report = "\n".join(lines) + "\n"
    (REPORTS / "phase7_demo.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("week", nargs="?", help="Origin date in YYYY-MM-DD format.")
    parser.add_argument("--units", type=int, choices=range(1, 21), default=10)
    parser.add_argument("--radius", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    try:
        main(args.week, args.units, args.radius)
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
