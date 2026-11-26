"""Build the ordered model inputs and next-week targets for each forecast origin."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from src.cluster import MODEL_FILE, assign_clusters
from src.config import MODELS, PROC, ROOT, STATIC_FEATURES
from src.geo import build_adjacency


STATIC = list(STATIC_FEATURES)
DYNAMIC = ["cnt_1w", "cnt_prev", "sum_4w", "sum_12w", "trend", "level_1w",
           "nbr_cnt_1w", "nbr_sum_4w", "city_cnt_1w", "woy_sin", "woy_cos"]
ORIGIN_SPLITS = ("train", "val", "test", "unlabeled")
TARGET_COLUMNS = ["next_level", "next_count"]
PANEL_COLUMNS = ["cell", "week_start", "split", "count", "level", *TARGET_COLUMNS]
OUTPUT_COLUMNS = ["cell", "week_start", "split", "cluster", "count", "level", *TARGET_COLUMNS]
TABLE_FILE = "model_table.parquet"
FEATURE_FILE = "feature_list.json"


def dynamic_features(panel):
    """Compute features for origins from a full panel or a calendar prefix."""
    counts = panel.pivot(index="week_start", columns="cell", values="count").sort_index()
    if counts.empty:
        raise ValueError("The weekly panel must contain at least one cell and week.")
    expected_weeks = pd.date_range(counts.index[0], counts.index[-1], freq="W-MON")
    if not counts.index.equals(expected_weeks) or counts.isna().to_numpy().any():
        raise ValueError("The panel must have a count for every cell and consecutive Monday.")

    levels = panel.pivot(index="week_start", columns="cell", values="level").reindex_like(counts)
    values = counts.to_numpy(dtype="float64")
    positions = {cell: position for position, cell in enumerate(counts.columns)}
    neighbor_values = np.zeros_like(values)
    for cell, neighbors in build_adjacency(counts.columns).items():
        if neighbors:
            neighbor_values[:, positions[cell]] = values[:, [positions[n] for n in neighbors]].mean(axis=1)
    neighbor_counts = pd.DataFrame(neighbor_values, index=counts.index, columns=counts.columns)

    sum4, sum12 = counts.rolling(4).sum(), counts.rolling(12).sum()
    mean4, mean12 = sum4 / 4, sum12 / 12
    pairs = pd.MultiIndex.from_product([counts.index, counts.columns], names=["week_start", "cell"])
    lookback = pd.DataFrame({
        "cnt_1w": values.ravel(),
        "cnt_prev": counts.shift(1).to_numpy().ravel(),
        "sum_4w": sum4.to_numpy().ravel(),
        "sum_12w": sum12.to_numpy().ravel(),
        "trend": (mean4 - mean12).to_numpy().ravel(),
        "level_1w": levels.to_numpy().ravel(),
        "nbr_cnt_1w": neighbor_values.ravel(),
        "nbr_sum_4w": neighbor_counts.rolling(4).sum().to_numpy().ravel(),
        "city_cnt_1w": np.repeat(values.sum(axis=1), len(counts.columns)),
    }, index=pairs)
    iso_week = counts.index.isocalendar().week.to_numpy(dtype="float64")
    angle = 2 * np.pi * iso_week / 52
    lookback["woy_sin"] = np.repeat(np.sin(angle), len(counts.columns))
    lookback["woy_cos"] = np.repeat(np.cos(angle), len(counts.columns))
    return panel.join(lookback, on=["week_start", "cell"], validate="one_to_one")


def attach_observed_context(origins, panel):
    """Expose exact target-relative lags and the rolling mean alongside model inputs."""
    counts = panel.set_index(["cell", "week_start"])["count"]
    context = origins.copy()
    week = pd.Timedelta(7, unit="D")
    for lag in (1, 4, 12):
        keys = pd.MultiIndex.from_arrays(
            [context["cell"], context["week_start"] - (lag - 1) * week], names=counts.index.names)
        values = counts.reindex(keys)
        if values.isna().any():
            raise ValueError(f"An origin lacks the observed count at target lag {lag}.")
        context[f"lag_{lag}w"] = values.to_numpy(dtype="int64")
    context["mean_4w"] = context["sum_4w"] / 4
    return context


def build_table():
    panel = pd.read_parquet(PROC / "panel.parquet", columns=PANEL_COLUMNS)
    static = pd.read_parquet(PROC / "cell_static.parquet", columns=["cell", *STATIC])
    clusters = pd.read_parquet(PROC / "clusters.parquet", columns=["cell", "cluster"])
    bundle = joblib.load(MODELS / MODEL_FILE)
    k = bundle["kmeans"].n_clusters

    cells = set(panel["cell"])
    if (not static["cell"].is_unique or not clusters["cell"].is_unique or
            set(static["cell"]) != cells or set(clusters["cell"]) != cells):
        raise ValueError("The panel, static features and cluster assignments must share exactly the same cells.")
    if tuple(bundle["features"]) != STATIC_FEATURES or set(clusters["cluster"]) != set(range(k)):
        raise ValueError("The saved K-Means bundle and cluster table do not match the expected schema.")
    assigned = clusters.set_index("cell")["cluster"].reindex(static["cell"]).to_numpy()
    if not np.array_equal(assign_clusters(static, bundle), assigned):
        raise ValueError("Cluster assignments differ from the predictions of the saved K-Means model.")

    origins = dynamic_features(panel)
    origins = origins.loc[origins["split"].isin(ORIGIN_SPLITS)]
    table = (origins.merge(static, on="cell", validate="many_to_one")
             .merge(clusters, on="cell", validate="many_to_one"))
    one_hot_columns = [f"cl_{i}" for i in range(k)]
    for i, column in enumerate(one_hot_columns):
        table[column] = table["cluster"].eq(i).astype("float32")

    feature_list = DYNAMIC + STATIC + one_hot_columns
    table[feature_list] = table[feature_list].astype("float32")
    if len(table) != len(origins) or not np.isfinite(table[feature_list].to_numpy()).all():
        raise ValueError("The feature joins must preserve every origin and yield finite model inputs.")
    missing_targets = table[TARGET_COLUMNS].isna()
    if not missing_targets.eq(table["split"].eq("unlabeled"), axis=0).to_numpy().all():
        raise ValueError("Both targets must be missing only on the final forecast origins.")
    return table[OUTPUT_COLUMNS + feature_list].reset_index(drop=True), feature_list


def main():
    table, feature_list = build_table()
    with TemporaryDirectory(prefix=".features-", dir=ROOT) as staged:
        stage = Path(staged)
        (stage / FEATURE_FILE).write_text(json.dumps(feature_list, indent=2) + "\n", encoding="utf-8")
        table.to_parquet(stage / TABLE_FILE, index=False)
        (stage / TABLE_FILE).replace(PROC / TABLE_FILE)
        (stage / FEATURE_FILE).replace(MODELS / FEATURE_FILE)
    print(table["split"].value_counts().reindex(ORIGIN_SPLITS).to_string())
    print(f"Saved {len(table):,} rows with {len(feature_list)} ordered features.")


if __name__ == "__main__":
    main()
