import h3
import numpy as np
import pandas as pd
import pytest

from src.city_graph import PROB_COLS, CityGraph
from src.patrol import coverage_share, greedy_allocate, local_search, objective


@pytest.fixture
def city():
    center = h3.latlng_to_cell(41.88, -87.63, 8)
    cells = sorted(h3.grid_disk(center, 3))
    static = pd.DataFrame([(cell, *h3.cell_to_latlng(cell), 0) for cell in cells],
                          columns=["cell", "lat", "lng", "cluster"])
    graph = CityGraph(static)
    probabilities = np.random.default_rng(0).dirichlet([1, 1, 1], size=len(cells))
    graph.set_risk(pd.DataFrame(probabilities, index=cells, columns=PROB_COLS))
    return graph, cells


def test_greedy_places_distinct_units(city):
    graph, cells = city
    plan = greedy_allocate(graph, 3, 1)
    assert len(plan) == len(set(plan)) == 3
    assert set(plan).issubset(cells)


def test_local_search_preserves_or_improves_objective(city):
    graph, _ = city
    plan = greedy_allocate(graph, 3, 1)
    improved = local_search(graph, plan, 1)
    assert len(improved) == 3
    assert objective(graph, improved, 1) >= objective(graph, plan, 1) - 1e-9


def test_more_units_cannot_reduce_greedy_coverage(city):
    graph, _ = city
    assert objective(graph, greedy_allocate(graph, 5, 1), 1) >= objective(graph, greedy_allocate(graph, 3, 1), 1)


def test_larger_radius_cannot_reduce_coverage(city):
    graph, _ = city
    plan = greedy_allocate(graph, 3, 1)
    assert objective(graph, plan, 2) >= objective(graph, plan, 1)


def test_seats_cap_at_graph_size(city):
    graph, cells = city
    assert len(greedy_allocate(graph, 1000, 9)) == len(cells)


def test_multiplier_sets_incoming_cost_and_response_immediately(city):
    graph, _ = city
    destination = next(cell for cell, node in graph.G.nodes(data=True) if node["risk_level"] == 2)
    origin = next(iter(graph.G.predecessors(destination)))
    graph.set_patrols([origin])
    graph.set_multipliers({0: 1.0, 1: 1.25, 2: 2.5})
    assert graph.G[origin][destination]["cost"] == 2.5
    assert graph.response_costs()[destination] == 2.5
    assert graph.response_costs()[origin] == 0.0


def test_complete_and_unobserved_coverage(city):
    graph, cells = city
    assert coverage_share(graph, cells, 1, dict.fromkeys(cells, 1)) == 1.0
    assert np.isnan(coverage_share(graph, cells, 1, dict.fromkeys(cells, 0)))


def test_exact_coverage_fraction(city):
    graph, cells = city
    observed = {cells[0]: 3, cells[1]: 7}
    assert coverage_share(graph, [cells[0]], 0, observed) == 0.3
