"""Build the weekly H3 panel and next-week targets from cleaned incidents."""

from pathlib import Path
from tempfile import TemporaryDirectory

import h3
import numpy as np
import pandas as pd

from splits import assign_split
from src.config import H3_RES, LEVEL_NAMES, MIN_TRAIN_INCIDENTS, PROC
from src.geo import cell_center


RESOLUTIONS = (7, 8)
MAX_EMPTY_SHARE = 0.60
MIN_CLASS_SHARE = 0.05


def week_splits(all_weeks):
    """Index the Phase 1 split names by the Monday dates."""
    return assign_split(pd.Series(all_weeks, index=all_weeks))


def to_cells(incidents, resolution):
    return [h3.latlng_to_cell(lat, lng, resolution)
            for lat, lng in zip(incidents["latitude"], incidents["longitude"])]


def count_incidents(incidents, resolution):
    locations = pd.DataFrame({"cell": to_cells(incidents, resolution),
                              "week_start": incidents["week_start"]})
    return locations.groupby(["cell", "week_start"]).size().rename("count")


def select_nodes(counts, splits):
    fit_weeks = splits.index[splits.isin(["history", "train"])]
    past = counts[counts.index.get_level_values("week_start").isin(fit_weeks)]
    totals = past.groupby(level="cell").sum()
    return totals.index[totals.ge(MIN_TRAIN_INCIDENTS)].sort_values()


def weekly_levels(counts, nodes, weeks):
    pairs = pd.MultiIndex.from_product([nodes, weeks], names=["cell", "week_start"])
    panel = counts.reindex(pairs, fill_value=0).reset_index()
    panel["pct"] = panel.groupby("week_start")["count"].rank(method="average", pct=True)
    panel["level"] = np.select([panel["pct"].le(1 / 3), panel["pct"].le(2 / 3)],
                               [0, 1], default=2).astype("int8")
    return panel


def build_panel(counts, nodes, splits):
    panel = weekly_levels(counts, nodes, splits.index)
    by_cell = panel.groupby("cell", sort=False)
    panel["next_level"] = by_cell["level"].shift(-1)
    panel["next_count"] = by_cell["count"].shift(-1)
    panel["split"] = panel["week_start"].map(splits)
    return panel


def class_shares(levels):
    return levels.value_counts(normalize=True).reindex(range(len(LEVEL_NAMES)), fill_value=0)


def build(output_dir=PROC, resolution=H3_RES):
    if resolution not in RESOLUTIONS:
        raise ValueError(f"H3 resolution must be one of {RESOLUTIONS}.")
    incidents = pd.read_parquet(output_dir / "crimes_clean.parquet",
                                columns=["latitude", "longitude", "week_start"])
    all_weeks = pd.date_range(incidents["week_start"].min(), incidents["week_start"].max(),
                              freq="W-MON")
    splits = week_splits(all_weeks)
    results = {}
    train_weeks = splits.index[splits.eq("train")]
    lines = [
        "CityMind-Risk Phase 2 grid report",
        f"Nodes require at least {MIN_TRAIN_INCIDENTS} incidents in history or training weeks.",
        "Resolution comparison uses training weeks only.",
        "Resolution | Nodes | Mean weekly incidents per cell | Empty cell-weeks | Low / Medium / High",
    ]
    for candidate in RESOLUTIONS:
        counts = count_incidents(incidents, candidate)
        nodes = select_nodes(counts, splits)
        if nodes.empty:
            raise ValueError(f"No cells meet the history and training threshold at H3 {candidate}.")
        train = weekly_levels(counts, nodes, train_weeks)
        empty_share = train["count"].eq(0).mean()
        shares = class_shares(train["level"])
        shares_text = " / ".join(f"{share:.2%}" for share in shares)
        lines.append(f"{candidate} | {len(nodes):,} | {train['count'].mean():.2f} | "
                     f"{empty_share:.2%} | {shares_text}")
        results[candidate] = counts, nodes, empty_share, shares.min()

    counts, nodes, empty_share, min_share = results[resolution]
    panel = build_panel(counts, nodes, splits)
    recommended = 7
    finer_empty_share, finer_min_share = results[8][2:]
    if finer_empty_share <= MAX_EMPTY_SHARE and finer_min_share > MIN_CLASS_SHARE:
        recommended = 8
    coverage = panel["count"].sum() / len(incidents)
    cells = pd.DataFrame([cell_center(cell) for cell in nodes], columns=["lat", "lng"])
    cells.insert(0, "cell", nodes)
    lines.extend([
        f"Selected H3 resolution: {resolution}",
        f"Recommended H3 resolution: {recommended} (prefer 8 when training emptiness is at most "
        f"{MAX_EMPTY_SHARE:.0%} and each class exceeds {MIN_CLASS_SHARE:.0%}).",
        f"Selected resolution training emptiness: {empty_share:.2%}",
        f"Selected resolution smallest training class: {min_share:.2%}",
        f"Nodes: {len(nodes):,} | Weeks: {len(all_weeks):,} | Panel rows: {len(panel):,}",
        f"Incidents inside node cells: {panel['count'].sum():,} / {len(incidents):,} ({coverage:.4%})",
        "Weekly ties use average count rank divided by the number of nodes. "
        "The cut points are 1/3 and 2/3.",
        "Next-week count and level are shifted per cell. "
        "Both targets are missing from the final week.",
    ])
    report = "\n".join(lines) + "\n"

    with TemporaryDirectory(prefix=".grid-", dir=output_dir) as staged:
        stage = Path(staged)
        panel.to_parquet(stage / "panel.parquet", index=False)
        cells.to_parquet(stage / "cells.parquet", index=False)
        (stage / "grid_report.txt").write_text(report, encoding="utf-8")
        for artifact in stage.iterdir():
            artifact.replace(output_dir / artifact.name)
    print(report, end="")


if __name__ == "__main__":
    build()
