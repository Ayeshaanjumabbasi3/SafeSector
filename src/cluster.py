"""Fit and describe K-Means neighborhoods from the Phase 3 static features."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.config import MODELS, PROC, RANDOM_STATE, REPORTS, ROOT, STATIC_FEATURES


CLUSTER_FEATS = list(STATIC_FEATURES)
K_RANGE = range(3, 9)
MIN_CLUSTER_CELLS = 5
CLUSTERS_FILE = "clusters.parquet"
MODEL_FILE = "kmeans.joblib"
FEATURE_DESCRIPTION = {
    "pop_density": ("higher population density", "lower population density"),
    "n_school": ("more schools", "fewer schools"),
    "n_hospital": ("more hospitals", "fewer hospitals"),
    "n_bar": ("more nightlife venues", "fewer nightlife venues"),
    "n_industrial": ("more industrial sites", "fewer industrial sites"),
    "road_km": ("more driving-road length", "less driving-road length"),
    "industrial_hops": ("farther from industrial land", "closer to industrial land"),
}


def prepare(frame, scaler=None, features=STATIC_FEATURES):
    """Apply the same log transform and feature ordering at fit and prediction time."""
    values = frame.loc[:, list(features)].astype("float64")
    if not np.isfinite(values).to_numpy().all() or values.lt(0).any().any():
        raise ValueError("Clustering features must be finite and nonnegative.")
    logged = np.log1p(values)
    if scaler is None:
        scaler = StandardScaler().fit(logged)
    return scaler.transform(logged), scaler


def assign_clusters(frame, bundle):
    """Predict with the saved column order, scaler and centers."""
    transformed, _ = prepare(frame, bundle["scaler"], bundle["features"])
    return bundle["kmeans"].predict(transformed)


def candidates(transformed):
    if len(transformed) <= max(K_RANGE) or len(np.unique(transformed, axis=0)) < max(K_RANGE):
        raise ValueError("K selection requires enough cells and distinct profiles for the candidate range.")
    models = {}
    rows = []
    with threadpool_limits(limits=1):
        for k in K_RANGE:
            model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(transformed)
            models[k] = model
            sizes = np.bincount(model.labels_, minlength=k)
            rows.append((k, model.inertia_, silhouette_score(transformed, model.labels_), sizes.min()))
    return pd.DataFrame(rows, columns=["k", "inertia", "silhouette", "min_cluster_cells"]), models


def elbow_k(selection):
    """Find the largest bend below the chord joining the endpoints of the inertia curve."""
    progress = (selection["k"] - selection["k"].min()) / (selection["k"].max() - selection["k"].min())
    inertia = selection["inertia"]
    decay = (inertia - inertia.iloc[-1]) / (inertia.iloc[0] - inertia.iloc[-1])
    return int(selection.loc[(1 - progress - decay).idxmax(), "k"])


def profiles(static, labels, centers):
    groups = static.assign(cluster=labels).groupby("cluster", sort=True)
    profile = groups[CLUSTER_FEATS].mean().round(2)
    profile.insert(0, "n_cells", groups.size())
    descriptions = []
    for center in centers:
        effects = pd.Series(center, index=CLUSTER_FEATS)
        distinctive = effects.abs().nlargest(2).index
        phrases = [FEATURE_DESCRIPTION[feature][int(effects[feature] < 0)] for feature in distinctive]
        descriptions.append(" and ".join(phrases).capitalize())
    profile.insert(0, "name", descriptions)
    return profile


def save_selection_plot(selection, selected, elbow, path):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.7), layout="constrained")
    for axis, metric, title in zip(axes, ("inertia", "silhouette"), ("Elbow curve", "Silhouette score")):
        axis.plot(selection["k"], selection[metric], color="#214761", marker="o", linewidth=1.6)
        axis.axvline(selected, color="#a03d23", linestyle="--", label=f"Selected K = {selected}")
        axis.set(title=title, xlabel="Number of clusters", xticks=list(K_RANGE))
        axis.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel("Within-cluster sum of squares")
    axes[1].set_ylabel("Mean silhouette")
    elbow_inertia = selection.loc[selection["k"].eq(elbow), "inertia"].iloc[0]
    axes[0].scatter(elbow, elbow_inertia, color="#1c795e", marker="D", zorder=4, label=f"Elbow K = {elbow}")
    for axis in axes:
        axis.legend(frameon=False, loc="best")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def build(requested_k=None):
    static = pd.read_parquet(PROC / "cell_static.parquet", columns=["cell", *CLUSTER_FEATS])
    if static["cell"].isna().any() or not static["cell"].is_unique:
        raise ValueError("The static table must contain one row per training-eligible cell.")
    static = static.sort_values("cell").reset_index(drop=True)
    transformed, scaler = prepare(static)
    selection, models = candidates(transformed)
    elbow = elbow_k(selection)
    viable = selection.loc[selection["min_cluster_cells"].ge(MIN_CLUSTER_CELLS)]
    if viable.empty:
        raise ValueError(f"No candidate met the minimum of {MIN_CLUSTER_CELLS} cells per cluster.")
    best = int(viable.loc[viable["silhouette"].idxmax(), "k"])
    selected = best if requested_k is None else requested_k
    if selected not in set(viable["k"]):
        raise ValueError(f"K must be a tested candidate with at least {MIN_CLUSTER_CELLS} cells in every cluster.")
    model = models[selected]
    bundle = {"scaler": scaler, "kmeans": model, "features": CLUSTER_FEATS}
    labels = assign_clusters(static, bundle)
    if np.bincount(labels, minlength=selected).min() < MIN_CLUSTER_CELLS:
        raise ValueError("The saved prediction pipeline produced an undersized cluster.")
    clusters = static[["cell"]].assign(cluster=labels)
    profile = profiles(static, labels, model.cluster_centers_)
    score_by_k = selection.set_index("k")["silhouette"]
    inertia_by_k = selection.set_index("k")["inertia"]
    choice = (f"Selected K = {selected}, the highest silhouette among eligible candidates."
              if requested_k is None else f"Selected K = {selected} by explicit override.")
    report = "\n".join([
        "CityMind-Risk Phase 4 neighborhood clustering",
        f"Fit on {len(static):,} Phase 2 cells selected from history and training incident locations.",
        "Input columns are the seven static Phase 3 fields. The fit uses no weekly rows or crime labels.",
        "Apply log1p and StandardScaler before squared Euclidean K-Means with 10 seeded restarts.",
        "A candidate needs at least five cells per cluster. Among eligible candidates, the default "
        "chooses the highest silhouette and uses the smaller K to break ties.",
        f"The inertia bend is at K = {elbow}, with silhouette {score_by_k.loc[elbow]:.4f}.",
        f"The best eligible silhouette is {score_by_k.loc[best]:.4f} at K = {best}.",
        f"Compared with the elbow, the selected K changes silhouette by "
        f"{score_by_k.loc[selected] - score_by_k.loc[elbow]:+.4f} and inertia by "
        f"{inertia_by_k.loc[selected] / inertia_by_k.loc[elbow] - 1:+.2%}.",
        choice,
        selection.to_string(index=False, float_format=lambda value: f"{value:.4f}"),
        "Profile names describe each cluster's strongest differences from the grid average "
        "in standardized log space. The table reports raw feature means.",
        profile.to_string(),
        "K-Means gives a fixed number of types and reproducible prediction using the saved centers. "
        "DBSCAN could capture irregular groups and identify outliers, but requires density parameters "
        "and a separate rule for assigning new cells.",
    ]) + "\n"

    with TemporaryDirectory(prefix=".clustering-", dir=ROOT) as staged:
        stage = Path(staged)
        clusters.to_parquet(stage / CLUSTERS_FILE, index=False)
        joblib.dump(bundle, stage / MODEL_FILE)
        selection.to_csv(stage / "k_selection.csv", index=False)
        profile.to_csv(stage / "cluster_profiles.csv")
        (stage / "cluster_summary.txt").write_text(report, encoding="utf-8")
        save_selection_plot(selection, selected, elbow, stage / "k_selection.png")
        destinations = {CLUSTERS_FILE: PROC, MODEL_FILE: MODELS}
        for item in stage.iterdir():
            item.replace(destinations.get(item.name, REPORTS) / item.name)
    print(report, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, choices=K_RANGE, help="Override the default K selection.")
    args = parser.parse_args()
    build(args.k)
