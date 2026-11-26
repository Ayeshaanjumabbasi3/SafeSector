"""Store the grid topology, weekly state and event log in one shared graph."""

from numbers import Integral
from types import MappingProxyType

import h3
import networkx as nx
import numpy as np
import pandas as pd

from src.config import MULTIPLIERS, OBSERVED_CONTEXT, RISK_WEIGHTS
from src.geo import build_adjacency


PROB_COLS = ["p_low", "p_med", "p_high"]
WEEK_FIELDS = ["count", "level", "cnt_prev", "sum_4w", "sum_12w"]


class CityGraph:
    """Keep current predictions, edge costs and patrol flags on H3 nodes and edges."""

    def __init__(self, static, multipliers=None):
        required = {"cell", "lat", "lng", "cluster"}
        if not required.issubset(static.columns) or static.empty or not static["cell"].is_unique:
            raise ValueError("Expected one static row per cell with coordinates and a cluster.")
        self.G = nx.DiGraph()
        for record in static.to_dict(orient="records"):
            cell = record.pop("cell")
            if "road_km" in record:
                record["road_km_per_km2"] = record["road_km"] / h3.cell_area(cell, unit="km^2")
            record.update(p=(1.0, 0.0, 0.0), risk_level=0, risk_score=float(RISK_WEIGHTS[0]),
                          patrol=False)
            self.G.add_node(cell, **record)
        for cell, neighbors in build_adjacency(self.G.nodes).items():
            for neighbor in neighbors:
                self.G.add_edge(cell, neighbor, base=1.0)
        nx.freeze(self.G)
        self.events = []
        self._cover = {}
        self.set_multipliers(MULTIPLIERS if multipliers is None else multipliers)

    def set_week(self, rows):
        """Load observed counts, current levels and lags for one forecast origin."""
        weeks = rows["week_start"].drop_duplicates()
        if (len(weeks) != 1 or pd.isna(weeks.iloc[0]) or not rows["cell"].is_unique or
                set(rows["cell"]) != set(self.G)):
            raise ValueError("Expected one observed origin-week row for every graph cell.")
        optional = [name for name in OBSERVED_CONTEXT if name in rows]
        history = rows.set_index("cell")[WEEK_FIELDS + optional]
        if (not np.isfinite(history.to_numpy(dtype=float)).all() or history.lt(0).to_numpy().any() or
                not history["level"].isin(MULTIPLIERS).all()):
            raise ValueError("Expected finite nonnegative counts and lags, and a valid observed risk level.")
        nx.set_node_attributes(self.G, history.to_dict(orient="index"))
        self.G.graph["week_start"] = pd.Timestamp(weeks.iloc[0])

    def set_risk(self, probs):
        """Update distinct, known cells from a frame indexed by H3 cell."""
        if not probs.index.is_unique or not set(probs.index).issubset(self.G):
            raise ValueError("Risk probabilities must identify distinct graph cells.")
        values = probs.loc[:, PROB_COLS].to_numpy(dtype=float)
        if (not np.isfinite(values).all() or (values < 0).any() or (values > 1).any() or
                not np.allclose(values.sum(axis=1), 1.0, rtol=0, atol=1e-6)):
            raise ValueError("Risk probabilities must be finite, between zero and one, and sum to one.")
        for cell, row in zip(probs.index, values):
            self.G.nodes[cell].update(p=tuple(map(float, row)),
                                      risk_level=int(row.argmax()), risk_score=float(row @ RISK_WEIGHTS))
        self.recompute_costs()

    def set_multipliers(self, mult):
        values = {level: float(value) for level, value in mult.items()}
        if (values.keys() != MULTIPLIERS.keys() or
                not all(np.isfinite(v) and v > 0 for v in values.values())):
            raise ValueError("Provide a positive, finite cost multiplier for each risk level.")
        self._multipliers = values
        self.recompute_costs()

    @property
    def mult(self):
        return MappingProxyType(self._multipliers)

    def recompute_costs(self):
        for _, destination, edge in self.G.edges(data=True):
            edge["cost"] = edge["base"] * self._multipliers[self.G.nodes[destination]["risk_level"]]

    def set_patrols(self, cells, *, radius=None):
        selected = set(cells)
        if not selected.issubset(self.G):
            raise ValueError("Patrols must be placed on graph cells.")
        if radius is not None and (not isinstance(radius, Integral) or radius < 0):
            raise ValueError("Coverage radius must be a nonnegative integer.")
        for cell, node in self.G.nodes(data=True):
            node["patrol"] = cell in selected
        if selected and radius is not None:
            self.G.graph["patrol_radius"] = radius
        elif not selected:
            self.G.graph.pop("patrol_radius", None)

    def risk_scores(self):
        return nx.get_node_attributes(self.G, "risk_score")

    def cover_sets(self, radius):
        """Cache topology-only coverage, including each origin cell."""
        if not isinstance(radius, Integral) or radius < 0:
            raise ValueError("Coverage radius must be a nonnegative integer.")
        if radius not in self._cover:
            coverage = {
                cell: frozenset(nx.single_source_shortest_path_length(self.G, cell, cutoff=radius))
                for cell in self.G
            }
            self._cover[radius] = coverage
        return MappingProxyType(self._cover[radius])

    def patrol_cells(self):
        return sorted(cell for cell, node in self.G.nodes(data=True) if node["patrol"])

    def response_costs(self, patrol_cells=None):
        sources = set(self.patrol_cells() if patrol_cells is None else patrol_cells)
        if not sources:
            return {}
        return nx.multi_source_dijkstra_path_length(self.G, sources, weight="cost")

    def worst_high_cost(self, patrol_cells=None):
        costs = self.response_costs(patrol_cells)
        high_costs = (costs.get(cell, float("inf")) for cell, node in self.G.nodes(data=True)
                      if node["risk_level"] == 2)
        return max(high_costs, default=0.0)

    def log(self, step, message):
        self.events.append(f"Step {step} | {message}")
