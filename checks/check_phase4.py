"""Verify cluster artifacts, prediction replay and the Phase 5 input join."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

from src.cluster import (CLUSTERS_FILE, K_RANGE, MIN_CLUSTER_CELLS, MODEL_FILE, assign_clusters, prepare)
from src.config import MODELS, PROC, REPORTS, STATIC_FEATURES


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check():
    static = pd.read_parquet(PROC / "cell_static.parquet")
    clusters = pd.read_parquet(PROC / CLUSTERS_FILE)
    bundle = joblib.load(MODELS / MODEL_FILE)
    model, scaler = bundle["kmeans"], bundle["scaler"]
    k = model.n_clusters
    require(tuple(bundle["features"]) == STATIC_FEATURES, "The model must use the seven static inputs.")
    require(tuple(scaler.feature_names_in_) == STATIC_FEATURES, "Scaler feature order differs from the model.")
    require(tuple(clusters.columns) == ("cell", "cluster") and
            clusters["cell"].is_unique and static["cell"].is_unique and
            set(clusters["cell"]) == set(static["cell"]), "Clusters do not match Phase 3 cells.")
    sizes = clusters["cluster"].value_counts().sort_index()
    require(k in K_RANGE and pd.api.types.is_integer_dtype(clusters["cluster"]) and
            sizes.index.to_list() == list(range(k)) and sizes.ge(MIN_CLUSTER_CELLS).all(),
            "Cluster IDs or sizes fail the Phase 4 criteria.")

    raw = static.loc[:, list(STATIC_FEATURES)]
    logged = np.log1p(raw)
    np.testing.assert_allclose(scaler.mean_, logged.mean(), rtol=1e-12)
    np.testing.assert_allclose(scaler.var_, logged.var(ddof=0), rtol=1e-12)
    labels = clusters.set_index("cell").loc[static["cell"], "cluster"].to_numpy()
    np.testing.assert_array_equal(assign_clusters(static, bundle), labels)
    np.testing.assert_array_equal(assign_clusters(static[["cell", *reversed(STATIC_FEATURES)]], bundle),
                                  labels, err_msg="Inference depends on incoming column order.")

    selection = pd.read_csv(REPORTS / "k_selection.csv").set_index("k")
    require(selection.index.to_list() == list(K_RANGE) and
            np.isfinite(selection.to_numpy()).all() and
            selection["silhouette"].between(-1, 1).all() and selection["inertia"].gt(0).all() and
            (REPORTS / "k_selection.png").stat().st_size > 0, "Incomplete K selection evidence.")
    transformed, _ = prepare(static, scaler)
    with threadpool_limits(limits=1):
        replay_score = silhouette_score(transformed, labels)
    np.testing.assert_allclose(selection.loc[k, "silhouette"], replay_score, atol=1e-12)
    np.testing.assert_allclose(selection.loc[k, "inertia"], model.inertia_, atol=1e-10)
    require(int(selection.loc[k, "min_cluster_cells"]) == int(sizes.min()),
            "The chosen candidate's reported cluster size differs from the export.")
    profiles = pd.read_csv(REPORTS / "cluster_profiles.csv").set_index("cluster")
    require(profiles.index.to_list() == list(range(k)) and profiles["name"].notna().all(),
            "Each cluster needs a descriptive name and profile.")
    np.testing.assert_array_equal(profiles["n_cells"], sizes)
    means = raw.assign(cluster=labels).groupby("cluster").mean().round(2)
    np.testing.assert_allclose(profiles[list(STATIC_FEATURES)], means)

    panel = pd.read_parquet(PROC / "panel.parquet", columns=["cell", "week_start", "split"])
    fit_cells = set(panel.loc[panel["split"].eq("train"), "cell"])
    require(fit_cells == set(static["cell"]), "The cluster cohort differs from the training grid.")
    usable = panel.loc[panel["split"].isin(["train", "val", "test", "unlabeled"])]
    joined = (usable.merge(static[["cell", *STATIC_FEATURES]], on="cell", how="left", validate="many_to_one")
              .merge(clusters, on="cell", how="left", validate="many_to_one"))
    require(len(joined) == len(usable) and
            not joined[["cluster", *STATIC_FEATURES]].isna().any().any(),
            "Phase 5 input join drops rows or leaves missing static features or cluster IDs.")
    one_hot = joined["cluster"].to_numpy()[:, None] == np.arange(k)
    require((one_hot.sum(axis=1) == 1).all(), "Cluster IDs do not form the expected Phase 5 one-hot input.")

    lines = [
        f"Fit cohort and exports verified for {len(static):,} training-grid cells.",
        f"Prediction replay matches every saved assignment at K = {k}.",
        f"Cluster sizes: {', '.join(str(size) for size in sizes)}.",
        f"Phase 5 static and cluster join preserves {len(usable):,} usable weekly rows and all {k} one-hot columns.",
        f"PHASE 4 PASSED (k = {k})",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    report = check()
    (REPORTS / "phase4_gate.txt").write_text(report, encoding="utf-8")
    print(report, end="")
