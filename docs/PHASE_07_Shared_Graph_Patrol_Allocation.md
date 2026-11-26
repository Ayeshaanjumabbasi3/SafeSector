# Phase 7: Shared City Graph and Patrol Allocation

**Depends on:** Phase 3 `cell_static.parquet`, Phase 4 `clusters.parquet`, Phase 5 `model_table.parquet` and `feature_list.json`, Phase 6 `models/lgbm.joblib`
**Gate to start:** `python checks\check_phase6.py` prints `PHASE 6 PASSED`
**Produces for later phases:** `src/city_graph.py` and `src/patrol.py` (used by Phases 8, 9, 10)
**Rubric:** Algorithm understanding (20: greedy coverage, Dijkstra), Model implementation (15), Overall demonstration (10)

## Run the implemented phase

From the project root with the virtual environment active, run the classifier gate, the real-week demo and the graph gate.

```bash
python checks/check_phase6.py
python -m src.demo_week
python checks/check_phase7.py
```

The demo uses the first held-out origin week, ten units and a one-hop radius by default. To choose a different setup, pass an origin date and flags such as `python -m src.demo_week 2025-10-27 --units 5 --radius 2`.

`CityGraph.set_week` stores the observed count, level and lags on the shared nodes. The classifier writes the next-week probabilities to those nodes and incoming edge costs update immediately. The report gives the worst High-cell response cost and reports the worst reachable High-cell cost separately when parts of the H3 graph are disconnected. Coverage uses the same hop radius for every plan.

The demo and verification results are written to `reports/phase7_demo.txt` and `reports/phase7_gate.txt`. The gate checks a small graph and verifies the real graph against the Phase 6 forecast. The examples below show the original design.

## What you build

1. **`CityGraph`**: ONE `networkx` directed graph. Each node is an H3 cell holding its static properties, its predicted probabilities, its risk level and a patrol flag. Each edge has a base cost of 1.0 and an effective `cost = base x multiplier[risk level of the destination cell]`. It also holds the event log. Every other module receives this one object; none makes its own copy of the city.
2. **Greedy patrol allocation:** place `k` units so the *expected risk covered* is maximal. A unit covers its own cell and all cells within `r` hops. Cell risk score = `P(Low) x 1 + P(Medium) x 2 + P(High) x 3`.
3. **Local-search swaps:** try replacing each chosen cell by any other cell; keep a swap if the covered risk rises.
4. **Dijkstra response cost:** multi-source Dijkstra from the patrol cells over the effective edge costs; report the worst case over cells predicted High.
5. **Baselines to beat:** random placement (average of 200 trials), last week's `k` hottest cells, the historical `k` hottest cells (training average). All use the same coverage radius, so the comparison is fair.

## Step 1: Create `src/city_graph.py`

```python
import networkx as nx
import numpy as np

from src.config import MULTIPLIERS, RISK_WEIGHTS
from src.geo import build_adjacency


class CityGraph:
    """The single source of truth for the whole system."""

    def __init__(self, static, multipliers=None):
        # static needs columns: cell, lat, lng, cluster
        self.G = nx.DiGraph()
        for r in static.itertuples():
            self.G.add_node(r.cell, lat=float(r.lat), lng=float(r.lng),
                            cluster=int(r.cluster), p=(1.0, 0.0, 0.0),
                            risk_level=0, risk_score=float(RISK_WEIGHTS[0]), patrol=False)
        adj = build_adjacency(list(static["cell"]))
        for c, nbrs in adj.items():
            for n in nbrs:
                self.G.add_edge(c, n, base=1.0, cost=1.0)
        self.mult = dict(multipliers or MULTIPLIERS)
        self.events = []
        self._cover = {}

    # ----- writing risk into the graph -----
    def set_risk(self, probs):
        """probs: DataFrame indexed by cell with columns p_low, p_med, p_high."""
        w = RISK_WEIGHTS
        for cell, (pl, pm, ph) in zip(probs.index, probs[["p_low", "p_med", "p_high"]].to_numpy()):
            if cell in self.G:
                self.G.nodes[cell].update(
                    p=(float(pl), float(pm), float(ph)),
                    risk_level=int(np.argmax([pl, pm, ph])),
                    risk_score=float(pl * w[0] + pm * w[1] + ph * w[2]))
        self.recompute_costs()

    def set_multipliers(self, mult):
        self.mult = dict(mult)
        self.recompute_costs()

    def recompute_costs(self):
        for u, v, d in self.G.edges(data=True):
            d["cost"] = d["base"] * self.mult[self.G.nodes[v]["risk_level"]]

    def set_patrols(self, cells):
        cells = set(cells)
        for c, d in self.G.nodes(data=True):
            d["patrol"] = c in cells

    # ----- reading from the graph -----
    def risk_scores(self):
        return {c: d["risk_score"] for c, d in self.G.nodes(data=True)}

    def cover_sets(self, radius):
        """Cells within `radius` hops of each cell (topology is fixed, so cache it)."""
        if radius not in self._cover:
            self._cover[radius] = {c: set(nx.single_source_shortest_path_length(self.G, c, cutoff=radius))
                                   for c in self.G.nodes}
        return self._cover[radius]

    def response_costs(self, patrol_cells):
        if not patrol_cells:
            return {}
        return dict(nx.multi_source_dijkstra_path_length(self.G, set(patrol_cells), weight="cost"))

    def worst_high_cost(self, patrol_cells):
        costs = self.response_costs(patrol_cells)
        high = [c for c, d in self.G.nodes(data=True) if d["risk_level"] == 2]
        if not high:
            return 0.0
        return max(costs.get(c, float("inf")) for c in high)

    def log(self, step, message):
        self.events.append(f"Step {step} | {message}")
```

## Step 2: Create `src/patrol.py`

```python
import numpy as np


def covered_cells(cg, cells, radius):
    cover = cg.cover_sets(radius)
    out = set()
    for c in cells:
        out |= cover[c]
    return out


def objective(cg, cells, radius):
    score = cg.risk_scores()
    return sum(score[c] for c in covered_cells(cg, cells, radius))


def greedy_allocate(cg, k, radius):
    """Greedy maximum coverage: repeatedly add the cell with the largest uncovered risk."""
    cover, score = cg.cover_sets(radius), cg.risk_scores()
    chosen, covered = [], set()
    for _ in range(min(k, len(cover))):
        best, best_gain = None, 0.0
        for c in sorted(cover):                       # sorted: deterministic ties
            if c in chosen:
                continue
            gain = sum(score[x] for x in cover[c] if x not in covered)
            if gain > best_gain:
                best, best_gain = c, gain
        if best is None:
            break
        chosen.append(best)
        covered |= cover[best]
    return chosen


def local_search(cg, chosen, radius, max_rounds=3):
    """Swap one chosen cell for any other cell whenever it increases covered risk."""
    cover = cg.cover_sets(radius)
    chosen = list(chosen)
    best = objective(cg, chosen, radius)
    for _ in range(max_rounds):
        improved = False
        for i in range(len(chosen)):
            for c in sorted(cover):
                if c in chosen:
                    continue
                trial = chosen[:i] + [c] + chosen[i + 1:]
                val = objective(cg, trial, radius)
                if val > best + 1e-9:
                    chosen, best, improved = trial, val, True
        if not improved:
            break
    return chosen


def coverage_share(cg, cells, radius, actual):
    """Share of next week's actual incidents that fall inside covered cells."""
    total = float(sum(actual.values()))
    if total == 0:
        return float("nan")
    covered = covered_cells(cg, cells, radius)
    return sum(v for c, v in actual.items() if c in covered) / total


def top_k_cells(values, k):
    """values: dict cell -> number. Highest k, ties broken by cell id."""
    return [c for c, _ in sorted(values.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def random_baseline(cg, k, radius, actual, trials=200, seed=0):
    rng = np.random.default_rng(seed)
    nodes = list(cg.G.nodes)
    shares = [coverage_share(cg, list(rng.choice(nodes, size=min(k, len(nodes)), replace=False)),
                             radius, actual) for _ in range(trials)]
    return float(np.nanmean(shares))
```

## Step 3: Demo on one real test week, create `src/demo_week.py`

```python
import sys
import json
import joblib
import pandas as pd

from src.config import PROC, MODELS
from src.city_graph import CityGraph
from src.patrol import (greedy_allocate, local_search, coverage_share,
                        top_k_cells, random_baseline)

K, RADIUS = 10, 1


def main(week=None):
    table = pd.read_parquet(PROC / "model_table.parquet")
    feats = json.load(open(MODELS / "feature_list.json"))
    model = joblib.load(MODELS / "lgbm.joblib")
    static = pd.read_parquet(PROC / "cell_static.parquet").merge(
        pd.read_parquet(PROC / "clusters.parquet"), on="cell")
    cg = CityGraph(static)

    test = table[table["split"] == "test"]
    week = pd.Timestamp(week) if week else test["week_start"].min()
    rows = test[test["week_start"] == week]
    proba = model.predict_proba(rows[feats].astype("float32"))
    cg.set_risk(pd.DataFrame(proba, index=rows["cell"].values, columns=["p_low", "p_med", "p_high"]))

    chosen = local_search(cg, greedy_allocate(cg, K, RADIUS), RADIUS)
    actual = dict(zip(rows["cell"], rows["next_count"]))
    hist = table[table["split"] == "train"].groupby("cell")["count"].mean().to_dict()
    last = dict(zip(rows["cell"], rows["cnt_1w"]))

    print("origin week:", week.date(), "| units:", K, "| radius:", RADIUS)
    print("model-based allocation :", round(coverage_share(cg, chosen, RADIUS, actual), 3))
    print("random placement       :", round(random_baseline(cg, K, RADIUS, actual), 3))
    print("last week's hottest    :", round(coverage_share(cg, top_k_cells(last, K), RADIUS, actual), 3))
    print("historical hottest     :", round(coverage_share(cg, top_k_cells(hist, K), RADIUS, actual), 3))
    cg.set_patrols(chosen)
    print("worst response cost to a High cell:", round(cg.worst_high_cost(chosen), 2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
```

```powershell
python -m src.demo_week
```

Expected: the model-based coverage is above random. Whether it beats "last week's hottest" and "historical hottest" is a **result** (Phase 8 averages it over 12 weeks); report it honestly either way.

## Step 4: Gate check, create `checks/check_phase7.py`

Tests the graph and allocator on a tiny 37-cell toy city so it needs no data:

```python
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))   # lets the check import src/ and splits.py
import h3
import numpy as np
import pandas as pd
from src.city_graph import CityGraph
from src.patrol import (greedy_allocate, local_search, objective, coverage_share,
                        random_baseline, top_k_cells)

center = h3.latlng_to_cell(41.88, -87.63, 8)
cells = sorted(h3.grid_disk(center, 3))
static = pd.DataFrame({"cell": cells,
                       "lat": [h3.cell_to_latlng(c)[0] for c in cells],
                       "lng": [h3.cell_to_latlng(c)[1] for c in cells],
                       "cluster": 0})
cg = CityGraph(static)
p = np.random.default_rng(0).dirichlet([1, 1, 1], size=len(cells))
cg.set_risk(pd.DataFrame(p, index=cells, columns=["p_low", "p_med", "p_high"]))

# 1. levels and costs live in the one graph
for c, d in cg.G.nodes(data=True):
    assert d["risk_level"] == int(np.argmax(d["p"]))
for u, v, d in cg.G.edges(data=True):
    assert d["cost"] == cg.mult[cg.G.nodes[v]["risk_level"]]

# 2. changing a multiplier is visible immediately
cg.set_multipliers({0: 1.0, 1: 1.25, 2: 2.0})
hi = [v for v, d in cg.G.nodes(data=True) if d["risk_level"] == 2][0]
u = next(iter(cg.G.predecessors(hi)))
assert cg.G[u][hi]["cost"] == 2.0

# 3. greedy beats random placement and local search never makes it worse
k, r = 3, 1
g = greedy_allocate(cg, k, r)
assert len(g) == k and len(set(g)) == k
rng = np.random.default_rng(1)
rand = np.mean([objective(cg, list(rng.choice(cells, k, replace=False)), r) for _ in range(300)])
assert objective(cg, g, r) >= rand
assert objective(cg, local_search(cg, g, r), r) >= objective(cg, g, r) - 1e-9

# 4. boundaries
assert len(greedy_allocate(cg, 1000, r)) <= len(cells)
actual = {c: 1 for c in cells}
assert abs(coverage_share(cg, cells, r, actual) - 1.0) < 1e-9
assert 0 <= coverage_share(cg, g, r, actual) <= 1
assert np.isnan(coverage_share(cg, g, r, {c: 0 for c in cells}))

# 5. Dijkstra: zero cost at a patrol cell, higher multipliers never lower the cost
costs = cg.response_costs(g)
assert all(costs[c] == 0 for c in g)
before = cg.worst_high_cost(g)
cg.set_multipliers({0: 1.0, 1: 2.0, 2: 3.0})
assert cg.worst_high_cost(g) >= before
print("PHASE 7 PASSED")
```

```powershell
python checks\check_phase7.py
```

## Be ready to explain (viva)

- **Greedy maximum coverage:** at each of `k` rounds, choose the cell that adds the most *new* uncovered risk. Coverage of weighted elements is monotone and submodular (the more already covered, the less a new cell adds), and for such objectives greedy is guaranteed to reach at least `1 - 1/e` (about 63 percent) of the optimum.
- **Why not an exact ILP or a genetic algorithm?** ILP is heavy to set up and unnecessary at this size; a GA is slower, random and harder to justify (that was the original CityMind brief's approach).
- **Local search:** a cheap improvement step; it can only keep or raise the objective.
- **Dijkstra:** repeatedly settles the unvisited node with the smallest known distance; correct because all edge costs are positive (1.0 to 1.5). Multi-source means all patrol cells start at distance 0, so each cell gets the cost from its *nearest* patrol unit.
- **Risk multipliers:** High-risk destination cells cost 1.5 to enter, so response times in dangerous areas are longer in the model.
- **Why one shared graph?** Change the multiplier or the risk once and the map, allocation, response cost and event log all see it (the gate check proves this).
- **Risk score weights 1/2/3:** a design choice (expected class value); a live-modification drill is to change them to 1/3/9 and show the allocation shift towards High cells.

## Report text to save
The graph schema (node and edge attributes), the multiplier table, the greedy pseudo-code and guarantee, the baselines definition, the demo output.

## Common errors
- `KeyError: cluster`: merge `clusters.parquet` into the static table before `CityGraph(...)`, as the demo does.
- Very slow `local_search` on a large graph: lower `max_rounds` to 1 or skip it.
