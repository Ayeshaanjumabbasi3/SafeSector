"""Allocate patrols by weighted coverage and evaluate plans on observed counts."""

from collections import Counter
from math import fsum
from numbers import Integral

import numpy as np


def unit_count(k, size):
    if not isinstance(k, Integral) or k < 0:
        raise ValueError("The number of patrol units must be a nonnegative integer.")
    return min(k, size)


def covered_cells(cg, cells, radius):
    cover = cg.cover_sets(radius)
    return set().union(*(cover[cell] for cell in cells))


def objective(cg, cells, radius):
    scores = cg.risk_scores()
    return fsum(scores[cell] for cell in covered_cells(cg, cells, radius))


def greedy_allocate(cg, k, radius):
    """Add the cell with the largest marginal covered risk at each step."""
    cover, scores = cg.cover_sets(radius), cg.risk_scores()
    candidates, covered, chosen = sorted(cover), set(), []
    for _ in range(unit_count(k, len(candidates))):
        best = max(candidates, key=lambda cell: fsum(scores[x] for x in cover[cell] - covered))
        chosen.append(best)
        covered.update(cover[best])
        candidates.remove(best)
    return chosen


def local_search(cg, chosen, radius, max_rounds=3):
    """Accept improving one-for-one swaps and keep the number of units fixed."""
    cover, scores = cg.cover_sets(radius), cg.risk_scores()
    chosen = list(chosen)
    selected = set(chosen)
    if len(selected) != len(chosen) or not selected.issubset(cover):
        raise ValueError("A plan must contain distinct, known patrol cells.")
    candidates = sorted(cover)
    counts = Counter(x for cell in chosen for x in cover[cell])
    for _ in range(max_rounds):
        improved = False
        for i, old in enumerate(chosen):
            exclusive = {cell for cell in cover[old] if counts[cell] == 1}
            loss = fsum(scores[cell] for cell in exclusive)
            replacement, best_gain = None, 1e-9
            for candidate in candidates:
                if candidate in selected:
                    continue
                gain = fsum(scores[cell] for cell in cover[candidate]
                            if counts[cell] == 0 or cell in exclusive) - loss
                if gain > best_gain:
                    replacement, best_gain = candidate, gain
            if replacement is not None:
                counts.subtract(cover[old])
                counts.update(cover[replacement])
                selected.remove(old)
                selected.add(replacement)
                chosen[i] = replacement
                improved = True
        if not improved:
            break
    return chosen


def coverage_share(cg, cells, radius, actual):
    total = fsum(actual.values())
    if total == 0:
        return float("nan")
    return fsum(actual.get(cell, 0) for cell in covered_cells(cg, cells, radius)) / total


def top_k_cells(values, k):
    return sorted(values, key=lambda cell: (-values[cell], cell))[:unit_count(k, len(values))]


def random_baseline(cg, k, radius, actual, trials=200, seed=0):
    if not isinstance(trials, Integral) or trials < 1:
        raise ValueError("Random placement requires at least one trial.")
    nodes = sorted(cg.G)
    k = unit_count(k, len(nodes))
    total = fsum(actual.values())
    if total == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    covered_incidents = (
        fsum(actual.get(cell, 0) for cell in covered_cells(cg, rng.choice(nodes, k, replace=False), radius))
        for _ in range(trials)
    )
    return fsum(covered_incidents) / (trials * total)
