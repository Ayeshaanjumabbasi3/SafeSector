"""Validate the model table, its saved schema and the time boundary of each feature."""

import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd

from splits import assign_split
from src.cluster import MODEL_FILE
from src.config import LEVEL_NAMES, MODELS, PROC, REPORTS
from src.features import (DYNAMIC, FEATURE_FILE, ORIGIN_SPLITS, OUTPUT_COLUMNS, PANEL_COLUMNS, STATIC,
                          TABLE_FILE, TARGET_COLUMNS, dynamic_features)
from src.geo import build_adjacency
from verify_data import EXPECTED_SPLITS


KEY = ["cell", "week_start"]
WEEK = pd.Timedelta(7, unit="D")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_lookback(panel, table):
    history = panel[["cell", "week_start", "count", "level"]]
    counts = history.pivot(index="week_start", columns="cell", values="count").sort_index()
    adjacency = build_adjacency(counts.columns)
    checked_cells = {max(adjacency, key=lambda cell: len(adjacency[cell])),
                     min(adjacency, key=lambda cell: len(adjacency[cell]))}
    origin_dates = table[["week_start", "split"]].drop_duplicates()
    origins = [
        (f"first {split}", origin_dates.loc[origin_dates["split"].eq(split), "week_start"].min())
        for split in ORIGIN_SPLITS
    ]
    origins.append(("last test", origin_dates.loc[origin_dates["split"].eq("test"), "week_start"].max()))

    for name, week in origins:
        prefix = history.loc[history["week_start"].le(week)]
        from_prefix = dynamic_features(prefix)
        from_prefix = from_prefix.loc[from_prefix["week_start"].eq(week)].set_index("cell").sort_index()
        saved = table.loc[table["week_start"].eq(week)].set_index("cell").sort_index()
        pd.testing.assert_frame_equal(from_prefix[DYNAMIC].astype("float32"), saved[DYNAMIC],
                                      obj=f"dynamic features for {name} using only the calendar through {week.date()}")

        last12 = counts.loc[week - 11 * WEEK:week]
        require(len(last12) == 12, f"Missing lookback weeks at {week.date()}.")
        last4 = last12.iloc[-4:]
        angle = 2 * np.pi * week.isocalendar().week / 52
        for cell in checked_cells:
            neighbors = adjacency[cell]
            neighbor_average = last4[neighbors].mean(axis=1) if neighbors else np.zeros(4)
            sum4, sum12 = last4[cell].sum(), last12[cell].sum()
            reference = [counts.loc[week, cell], counts.loc[week - WEEK, cell], sum4, sum12,
                         sum4 / 4 - sum12 / 12, from_prefix.loc[cell, "level"],
                         np.asarray(neighbor_average)[-1], np.asarray(neighbor_average).sum(),
                         counts.loc[week].sum(), np.sin(angle), np.cos(angle)]
            np.testing.assert_array_equal(saved.loc[cell, DYNAMIC].to_numpy(dtype="float32"),
                                          np.asarray(reference, dtype="float32"),
                                          err_msg=f"Lookback formula differs for {cell} at {week.date()}.")
    return origins


def check():
    table = pd.read_parquet(PROC / TABLE_FILE)
    panel = pd.read_parquet(PROC / "panel.parquet", columns=PANEL_COLUMNS)
    static = pd.read_parquet(PROC / "cell_static.parquet").set_index("cell")
    clusters = pd.read_parquet(PROC / "clusters.parquet").set_index("cell")
    saved_features = json.loads((MODELS / FEATURE_FILE).read_text(encoding="utf-8"))
    k = joblib.load(MODELS / MODEL_FILE)["kmeans"].n_clusters
    one_hot = [f"cl_{i}" for i in range(k)]
    features = DYNAMIC + STATIC + one_hot
    require(saved_features == features and table.columns.to_list() == OUTPUT_COLUMNS + features,
            "The feature manifest or saved column order differs from the Phase 6 input contract.")
    require(table[features].dtypes.eq(np.dtype("float32")).all() and
            np.isfinite(table[features].to_numpy()).all(), "Expected finite float32 model inputs.")

    n_cells = panel["cell"].nunique()
    expected_counts = {split: n_cells * EXPECTED_SPLITS[split] for split in ORIGIN_SPLITS}
    require(table["split"].value_counts().to_dict() == expected_counts, "Unexpected origin row totals.")
    require(not table.duplicated(KEY).any(), "A cell and origin week appear more than once.")
    np.testing.assert_array_equal(table["split"], assign_split(table["week_start"]))
    weeks = table.groupby("split")["week_start"].agg(["min", "max"])
    for previous, following in zip(ORIGIN_SPLITS, ORIGIN_SPLITS[1:]):
        latest_target = weeks.loc[previous, "max"] + WEEK
        earliest_origin = weeks.loc[following, "min"]
        require(latest_target <= earliest_origin, f"The {previous} targets overlap {following} origins.")
        if following != "unlabeled":
            require(latest_target < earliest_origin, f"The gap before {following} is missing.")

    eligible = panel.loc[panel["split"].isin(ORIGIN_SPLITS), PANEL_COLUMNS]
    pd.testing.assert_frame_equal(table[PANEL_COLUMNS].set_index(KEY).sort_index(),
                                  eligible.set_index(KEY).sort_index())
    future_keys = pd.MultiIndex.from_arrays([table["cell"], table["week_start"] + WEEK], names=KEY)
    actual = panel.set_index(KEY).reindex(future_keys)
    np.testing.assert_array_equal(table["next_level"], actual["level"])
    np.testing.assert_array_equal(table["next_count"], actual["count"])
    require(table[TARGET_COLUMNS].isna().eq(table["split"].eq("unlabeled"), axis=0).to_numpy().all(),
            "The final forecast week must be the only week with missing targets.")

    np.testing.assert_array_equal(table[STATIC].to_numpy(), static.loc[table["cell"], STATIC].to_numpy("float32"))
    np.testing.assert_array_equal(table["cluster"], clusters.loc[table["cell"], "cluster"])
    require(table["cluster"].isin(range(k)).all(), "An origin has an invalid cluster ID.")
    expected_one_hot = table["cluster"].to_numpy()[:, None] == np.arange(k)
    np.testing.assert_array_equal(table[one_hot].to_numpy(), expected_one_hot)

    verified_origins = check_lookback(panel, table)
    labeled = table.loc[table["split"].ne("unlabeled")]
    shares = (labeled.groupby("split")["next_level"].value_counts(normalize=True).unstack(fill_value=0)
              .reindex(index=ORIGIN_SPLITS[:-1], columns=range(len(LEVEL_NAMES)), fill_value=0))
    shares.columns = LEVEL_NAMES
    lines = [
        f"Verified {len(table):,} origin rows and {len(features)} finite ordered float32 features.",
        "Rows by split " + ", ".join(f"{split} {count:,}" for split, count in expected_counts.items()),
        "Every next-week level and count agrees with the original panel. Only the final origin has blank targets.",
        "Static features and the one-hot cluster assignments match the upstream artifacts.",
        f"Cutoff replay matched all {n_cells:,} cells at each tested origin.",
        *(f"  {name} — {week.date()}" for name, week in verified_origins),
        "Next-week class shares by split",
        shares.to_string(float_format=lambda value: f"{value:.2%}"),
        "PHASE 5 PASSED",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    report = check()
    (REPORTS / "phase5_gate.txt").write_text(report, encoding="utf-8")
    print(report, end="")
