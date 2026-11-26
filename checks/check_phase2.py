"""Verify the persisted H3 grid, incident counts, splits and labels."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h3
import numpy as np
import pandas as pd
from shapely.geometry import Point

from splits import assign_split
from src.config import H3_RES, LEVEL_NAMES, MIN_TRAIN_INCIDENTS, PROC, REPORTS
from src.geo import build_adjacency, cell_center, cell_polygon
from src.grid import MIN_CLASS_SHARE, class_shares, count_incidents
from verify_data import EXPECTED_SPLITS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(data_dir=PROC):
    panel = pd.read_parquet(data_dir / "panel.parquet")
    cells = pd.read_parquet(data_dir / "cells.parquet")
    incidents = pd.read_parquet(data_dir / "crimes_clean.parquet",
                                columns=["latitude", "longitude", "week_start"])
    require(not panel.empty and not cells.empty and not incidents.empty, "Phase 2 inputs are empty.")
    weeks = pd.DatetimeIndex(incidents["week_start"].unique()).sort_values()
    split_dates = assign_split(pd.Series(weeks, index=weeks))
    require(split_dates.value_counts().to_dict() == EXPECTED_SPLITS, "Unexpected split totals.")
    require(weeks.equals(pd.date_range(weeks[0], weeks[-1], freq="W-MON")),
            "The weekly calendar has a gap.")
    supervised = ["train", "val", "test"]
    targets = {split: weeks[split_dates.eq(split)] + pd.Timedelta(7, unit="D")
               for split in supervised}
    for previous, following in zip(supervised, supervised[1:]):
        require(targets[previous][-1] < weeks[split_dates.eq(following)][0],
                f"The final {previous} target overlaps the {following} origin weeks.")
    require(targets["test"][-1] == weeks[-1], "The final test target must use the last observed week.")

    nodes = pd.Index(cells["cell"], name="cell")
    require(nodes.is_unique and all(h3.is_valid_cell(cell) and h3.get_resolution(cell) == H3_RES
                                    for cell in nodes), "Expected unique H3 cells at the configured resolution.")
    np.testing.assert_allclose(cells[["lat", "lng"]].to_numpy(), [cell_center(cell) for cell in nodes],
                               rtol=0, atol=1e-10, err_msg="Cell centroids differ from H3 centers.")
    sample_polygon = cell_polygon(nodes[0])
    sample_center = Point(cells["lng"].iloc[0], cells["lat"].iloc[0])
    require(sample_polygon.is_valid and sample_polygon.covers(sample_center),
            "Invalid cell polygon or coordinate order.")
    neighbors = build_adjacency(nodes)
    require(any(neighbors.values()) and all(
        set(adjacent) == (set(h3.grid_disk(cell, 1)) & neighbors.keys()) - {cell}
        for cell, adjacent in neighbors.items()
    ), "H3 adjacency does not match the exported cells.")

    raw_counts = count_incidents(incidents, H3_RES)
    fit_weeks = split_dates.index[split_dates.isin(["history", "train"])]
    fit_counts = raw_counts.loc[raw_counts.index.get_level_values("week_start").isin(fit_weeks)]
    fit_totals = fit_counts.groupby(level="cell").sum()
    require(set(nodes) == set(fit_totals[fit_totals >= MIN_TRAIN_INCIDENTS].index),
            "Nodes differ from the history and training incident threshold.")
    pairs = pd.MultiIndex.from_product([nodes.sort_values(), weeks], names=["cell", "week_start"])
    panel = panel.set_index(["cell", "week_start"]).sort_index()
    require(panel.index.equals(pairs), "Expected exactly one row per cell and week.")
    require(pd.api.types.is_integer_dtype(panel["count"]) and panel["count"].ge(0).all(),
            "Weekly counts must be nonnegative integers.")
    np.testing.assert_array_equal(panel["count"], raw_counts.reindex(pairs, fill_value=0),
                                  err_msg="Weekly counts disagree with the incident data.")
    split_by_row = panel.index.get_level_values("week_start").map(split_dates)
    np.testing.assert_array_equal(panel["split"], split_by_row, err_msg="A weekly split is incorrect.")

    rank = panel.groupby(level="week_start")["count"].rank(method="average")
    np.testing.assert_allclose(panel["pct"], rank / len(nodes), rtol=0, atol=1e-12,
                               err_msg="Weekly percentiles do not preserve average-rank ties.")
    expected_levels = rank.gt(len(nodes) / 3).astype("int8") + rank.gt(2 * len(nodes) / 3)
    np.testing.assert_array_equal(panel["level"], expected_levels, err_msg="Risk levels are incorrect.")
    for column in ("level", "count"):
        following = panel.groupby(level="cell")[column].shift(-1)
        np.testing.assert_array_equal(panel[f"next_{column}"], following,
                                      err_msg=f"Incorrect next-week {column}, including final-week nulls.")

    coverage = panel["count"].sum() / len(incidents)
    require(coverage > 0.95, "Node cells must contain more than 95% of cleaned incidents.")
    shares = class_shares(panel.loc[panel["split"].eq("train"), "level"])
    require(shares.gt(MIN_CLASS_SHARE).all(), "Every training risk level must exceed 5% of rows.")
    lines = [
        f"H3 resolution {H3_RES} | {len(nodes):,} cells | {len(weeks)} weeks | {len(panel):,} rows",
        f"Share of incidents inside node cells: {coverage:.4%}",
        "Weeks per split: " + ", ".join(f"{split} {count}" for split, count in EXPECTED_SPLITS.items()),
        "Next-week targets respect both split gaps and end on the last observed Monday.",
        "Training risk levels: " + ", ".join(f"{name} {share:.2%}"
                                               for name, share in zip(LEVEL_NAMES, shares)),
        "PHASE 2 PASSED",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    report = check()
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "phase2_gate.txt").write_text(report, encoding="utf-8")
    print(report, end="")
