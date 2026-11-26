# Phase 4: Unsupervised Learning, K-Means Neighbourhood Clusters

**Depends on (Phase 3):** `data/processed/cell_static.parquet`, `src/config.py`
**Gate to start:** `python checks\check_phase3.py` prints `PHASE 3 PASSED`
**Produces for later phases:** `data/processed/clusters.parquet` (Phases 5, 7, 9), `models/kmeans.joblib` (Phase 5 reads K from it), `reports/cluster_profiles.csv`, `reports/k_selection.png`
**Rubric:** Algorithm understanding (20), Model implementation (15)

## Run the implemented phase

From the project root with the virtual environment active, run the three commands in order.

```bash
python checks/check_phase3.py
python -m src.cluster
python checks/check_phase4.py
```

The implemented build evaluates K from 3 to 8 and records silhouette, inertia and the smallest cluster size. By default it selects the highest silhouette among candidates with at least five cells in every group. The report also evaluates the elbow. Use `python -m src.cluster --k 5` to try an eligible alternate choice.

The CSV profiles include plain-language names and original-scale feature means. `reports/cluster_summary.txt` explains the K selection and compares K-Means with DBSCAN. The Phase 4 gate replays the model from disk and verifies that Phase 5 can join the static features and cluster IDs to its weekly rows. The remaining code examples describe the original design.

## What you build

K-Means on the seven static features. It groups the cells into "neighbourhood types" with no labels. The cluster id later becomes a feature of the classifier.

- Features: `pop_density, n_school, n_hospital, n_bar, n_industrial, road_km, industrial_hops`
- Preprocessing: `log1p` (counts and densities are heavily skewed), then `StandardScaler`
- Choosing k: silhouette score and elbow (inertia) for k = 3 to 8, then you pick one and describe each cluster in plain words
- The scaler and centers use seven static fields for the grid cohort selected from history and training records in Phase 2. Crime counts and labels are excluded from the fit. Phase 3 uses fixed ACS and OpenStreetMap snapshots for the historical weeks.

## Step 1: Create `src/cluster.py`

```python
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import PROC, MODELS, REPORTS, RANDOM_STATE

CLUSTER_FEATS = ["pop_density", "n_school", "n_hospital", "n_bar",
                 "n_industrial", "road_km", "industrial_hops"]
K_RANGE = range(3, 9)
FORCE_K = None        # after looking at the plot you may set e.g. FORCE_K = 5


def prepare(df, scaler=None):
    X = np.log1p(df[CLUSTER_FEATS].astype(float).clip(lower=0))
    if scaler is None:
        scaler = StandardScaler().fit(X)
    return scaler.transform(X), scaler


def assign_clusters(df, bundle):
    """Used at prediction time too: same transform, same fitted centres."""
    Xs, _ = prepare(df, bundle["scaler"])
    return bundle["kmeans"].predict(Xs)


def main():
    static = pd.read_parquet(PROC / "cell_static.parquet")
    Xs, scaler = prepare(static)

    rows = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Xs)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(Xs, km.labels_)})
    sel = pd.DataFrame(rows)
    print(sel.round(3))

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(sel["k"], sel["inertia"], marker="o"); ax[0].set_title("Elbow (inertia)")
    ax[1].plot(sel["k"], sel["silhouette"], marker="o"); ax[1].set_title("Silhouette")
    for a in ax: a.set_xlabel("k")
    fig.tight_layout(); fig.savefig(REPORTS / "k_selection.png", dpi=150)

    k = FORCE_K or int(sel.loc[sel["silhouette"].idxmax(), "k"])
    print("chosen k =", k)
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Xs)
    joblib.dump({"scaler": scaler, "kmeans": km, "features": CLUSTER_FEATS},
                MODELS / "kmeans.joblib")

    out = static[["cell"]].copy()
    out["cluster"] = km.labels_.astype(int)
    out.to_parquet(PROC / "clusters.parquet", index=False)

    prof = static.assign(cluster=km.labels_).groupby("cluster")[CLUSTER_FEATS].mean().round(2)
    prof.insert(0, "n_cells", static.assign(cluster=km.labels_).groupby("cluster").size())
    prof.to_csv(REPORTS / "cluster_profiles.csv")
    print(prof)
    sel.to_csv(REPORTS / "k_selection.csv", index=False)


if __name__ == "__main__":
    main()
```

## Step 2: Run it and read the result

```powershell
python -m src.cluster
```

1. Open `reports/k_selection.png`. Look for the elbow and a high silhouette. Silhouette near 0.2 to 0.4 is normal for geographic data. If the best silhouette is at k = 3 but k = 5 is only slightly lower and gives more interpretable groups, set `FORCE_K = 5` and rerun. Write down why.
2. Open `reports/cluster_profiles.csv` and **name each cluster in words**, for example: "dense residential", "industrial corridor", "nightlife and commercial", "low-density outskirts". You need these names for the report and the app.
3. Every cluster should have a sensible number of cells (not a cluster of 2 cells). If one does, lower k.

**Optional for the report (post-hoc only, never as a feature):** after clustering, compute the mean training crime count per cluster to show the clusters differ in risk. This is description, not input.

## Step 3: Gate check, create `checks/check_phase4.py`

```python
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))   # lets the check import src/ and splits.py
import joblib
import pandas as pd

cl = pd.read_parquet("data/processed/clusters.parquet")
st = pd.read_parquet("data/processed/cell_static.parquet")
b = joblib.load("models/kmeans.joblib")

assert set(cl["cell"]) == set(st["cell"]) and cl["cell"].is_unique
k = b["kmeans"].n_clusters
assert cl["cluster"].between(0, k - 1).all()
sizes = cl["cluster"].value_counts()
print(sizes.sort_index())
assert sizes.min() >= 5, "a cluster is too small; reduce k"

# prediction-time consistency: re-assigning with the saved model gives the same ids
from src.cluster import assign_clusters
again = assign_clusters(st, b)
assert (again == cl.set_index("cell").loc[st["cell"], "cluster"].values).all()
print("PHASE 4 PASSED (k =", k, ")")
```

```powershell
python checks\check_phase4.py
```

## Be ready to explain (viva)

- **K-Means from first principles:** pick k random centres; assign every point to its nearest centre (Euclidean); move each centre to the mean of its points; repeat until assignments stop changing. It minimises the within-cluster sum of squares (inertia).
- **Why standardise?** K-Means uses distance, so a feature measured in thousands (population density) would dominate one measured in single digits (schools). `log1p` first because the counts are skewed.
- **Silhouette score:** for each point, `(b - a) / max(a, b)`, where `a` is the mean distance to its own cluster and `b` the mean distance to the nearest other cluster. Range -1 to 1; higher is better.
- **Elbow method:** inertia always falls as k grows; the elbow is where gains become small.
- **Why unsupervised?** There is no label saying which neighbourhood type a cell is. And because the inputs contain no crime counts, the clusters cannot leak the target.
- **Why not DBSCAN?** It needs a tuned radius and struggles with uneven density; K-Means gives a fixed small number of interpretable types.
- **`n_init=10` and `random_state`:** K-Means depends on the starting centres; ten restarts keep the best, and the seed makes the result repeatable.

## Report text to save
The k-selection figure, the cluster profile table with your plain-word names, the justification of k, the alternatives paragraph.

## Common errors
- All silhouette values very low (< 0.1): check `cell_static.parquet` for columns that are almost all zeros (for example if the OSM download failed). Rerun Phase 3.
- One huge cluster and tiny ones: usually one feature with extreme outliers; `log1p` already helps, so also try `FORCE_K` with a smaller k.
