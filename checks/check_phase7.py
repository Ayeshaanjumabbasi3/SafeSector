"""Verify shared graph mutations, allocator invariants and the real-week integration."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h3
import numpy as np
import pandas as pd

from src.city_graph import PROB_COLS, WEEK_FIELDS, CityGraph
from src.config import OBSERVED_CONTEXT, REPORTS, RISK_WEIGHTS, STATIC_FEATURES
from src.demo_week import demo
from src.patrol import (coverage_share, greedy_allocate, local_search, objective, random_baseline,
                        top_k_cells)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_toy_city():
    center = h3.latlng_to_cell(41.88, -87.63, 8)
    cells = sorted(h3.grid_disk(center, 3))
    static = pd.DataFrame([(cell, *h3.cell_to_latlng(cell), 0) for cell in cells],
                          columns=["cell", "lat", "lng", "cluster"])
    cg = CityGraph(static, multipliers={0: 1.1, 1: 1.25, 2: 1.5})
    graph = cg.G
    neighbor = next(iter(graph.predecessors(center)))
    require(graph[neighbor][center]["cost"] == 1.1, "Initial costs ignore custom multipliers.")

    initial = np.random.default_rng(0).dirichlet([1, 1, 1], size=len(cells))
    cg.set_risk(pd.DataFrame(initial, index=cells, columns=PROB_COLS))
    for index, cell in enumerate(cells):
        node = graph.nodes[cell]
        require(node["risk_level"] == initial[index].argmax() and
                np.isclose(node["risk_score"], initial[index] @ RISK_WEIGHTS), "Incorrect stored risk.")
    for _, destination, edge in graph.edges(data=True):
        require(edge["cost"] == edge["base"] * cg.mult[graph.nodes[destination]["risk_level"]],
                "An edge uses the wrong destination multiplier.")

    k, radius = 3, 1
    greedy = greedy_allocate(cg, k, radius)
    chosen = local_search(cg, greedy, radius)
    rng = np.random.default_rng(1)
    random_score = np.mean([objective(cg, rng.choice(cells, k, replace=False), radius) for _ in range(300)])
    require(len(set(chosen)) == k and objective(cg, chosen, radius) >= objective(cg, greedy, radius)
            >= random_score, "Weighted coverage failed the toy comparison.")
    require(len(greedy_allocate(cg, 1_000, 9)) == len(cells), "Saturated coverage dropped units.")
    require(greedy_allocate(cg, 0, radius) == [], "Zero units must produce an empty plan.")
    counts = dict.fromkeys(cells, 1)
    require(coverage_share(cg, cells, radius, counts) == 1 and
            np.isnan(coverage_share(cg, chosen, radius, {})) and
            np.isnan(random_baseline(cg, k, radius, dict.fromkeys(cells, 0))),
            "Coverage failed for full coverage or unobserved incidents.")
    require(top_k_cells({cells[1]: 3, cells[0]: 3}, 1) == cells[:1], "Hotspot ranking is not deterministic.")

    low = pd.DataFrame(np.tile([1.0, 0.0, 0.0], (len(cells), 1)), index=cells, columns=PROB_COLS)
    cg.set_risk(low)
    high = pd.DataFrame([[0.0, 0.0, 1.0]], index=[center], columns=PROB_COLS)
    cg.set_risk(high)
    require(greedy_allocate(cg, 1, 0) == [center], "Allocation did not see a change in graph risk.")
    cg.set_patrols([neighbor])
    require(cg.response_costs()[neighbor] == 0 and cg.worst_high_cost() == 1.5,
            "Dijkstra did not read the stored patrol and destination cost.")
    cg.set_multipliers({0: 1.0, 1: 1.25, 2: 2.5})
    require(cg.G is graph and cg.worst_high_cost() == 2.5, "Changing risk costs replaced or bypassed the graph.")
    cg.set_patrols([])
    require(np.isinf(cg.worst_high_cost()) and cg.response_costs() == {},
            "A High cell with no reachable patrol must have infinite response cost.")
    try:
        cg.set_risk(high * 2)
    except ValueError:
        require(graph.nodes[center]["p"] == (0.0, 0.0, 1.0), "Invalid probabilities partially mutated the graph.")
    else:
        raise ValueError("The graph accepted invalid probabilities.")


def check_real_week():
    cg, greedy, coverage, _, costs = demo()
    selected = cg.patrol_cells()
    require(len(selected) == 10 and all(costs.get(cell) == 0 for cell in selected),
            "The real forecast must place ten units in the shared graph.")
    require(objective(cg, selected, 1) >= objective(cg, greedy, 1), "Local search lowered the real objective.")
    require(len(coverage) == 4 and all(0 <= value <= 1 for value in coverage.values()),
            "The real-week coverage comparison is incomplete.")
    nodes = pd.DataFrame.from_dict(dict(cg.G.nodes(data=True)), orient="index").sort_index()
    require(set(STATIC_FEATURES + tuple(WEEK_FIELDS) + OBSERVED_CONTEXT + ("road_km_per_km2",))
            .issubset(nodes.columns) and
            "next_count" not in nodes and "next_level" not in nodes, "The graph lacks observed features or exposes targets.")
    saved = pd.read_parquet(REPORTS / "predictions_test.parquet")
    saved = saved.loc[saved["week_start"].eq(cg.G.graph["week_start"])].set_index("cell").sort_index()
    require(nodes.index.equals(saved.index), "Graph nodes differ from the Phase 6 forecast cohort.")
    np.testing.assert_allclose(np.asarray(nodes["p"].tolist()), saved[PROB_COLS], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(nodes["risk_level"], saved["pred"])
    require(len(cg.events) == 4 and all(event.startswith("Step 1 |") for event in cg.events),
            "The shared graph is missing demonstration events.")
    return cg


def main():
    check_toy_city()
    graph = check_real_week()
    report = "\n".join([
        "Toy graph passed risk and cost updates, weighted coverage, local search, and Dijkstra checks.",
        f"Real forecast matched Phase 6 probabilities for all {graph.G.number_of_nodes():,} cells.",
        "Observed lags and ten patrol flags are stored on the shared graph.",
        "All three coverage baselines ran against the same graph and coverage radius.",
        "PHASE 7 PASSED",
    ]) + "\n"
    (REPORTS / "phase7_gate.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
