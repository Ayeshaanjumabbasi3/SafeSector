# Phase 6: Supervised Learning, Train and Evaluate the Risk Classifier

**Depends on (Phase 5):** `data/processed/model_table.parquet`, `models/feature_list.json`
**Gate to start:** `python checks\check_phase5.py` prints `PHASE 5 PASSED`
**Produces for later phases:** `models/lgbm.joblib` (Phases 7, 8, 9), `reports/val_metrics.json`, `reports/test_metrics.json`, `reports/feature_importance.csv`, `reports/error_by_cluster.csv`, `reports/predictions_*.parquet`
**Rubric:** Algorithm understanding (20), Model implementation (15), Model evaluation (12)

## Run the implemented phase

From the project root with the virtual environment active, first rerun the feature gate and tune on the validation split.

```bash
python checks/check_phase5.py
python -m src.train
```

The saved validation report records all six LightGBM trials, the selected settings, and the last-week and logistic regression comparisons. The trial with the highest validation macro-F1 wins. Each trial uses validation log loss for early stopping.

After reviewing and settling on the validation result, score the frozen model once and verify the saved evidence.

```bash
python -m src.train --final
python checks/check_phase6.py
```

The held-out command verifies that the input table, feature order and saved model match the validated snapshot. A second held-out run requires an explicit `--force`. The gate checks new inference on the unlabeled week and reconciles the saved test predictions with the reports. Its output is saved to `reports/phase6_gate.txt`. The code excerpts below describe the original design.

## Plan

| Model | Role |
|---|---|
| **Baseline:** "same level as last week" (`level_1w`) | The thing you must beat |
| **Logistic Regression** | Simple reference model |
| **LightGBM** (gradient-boosted trees) | Main model |

Rules (graders look for these):
1. Fit on `train` only. Tune on `val` only (small grid on `num_leaves` and `learning_rate`, early stopping on `val`).
2. The `test` split is scored **once**, with `--final`. The script refuses a second run unless you pass `--force`.
3. Metrics: macro-F1 (main), accuracy, per-class precision and recall, confusion matrix, **ordinal error** (mean absolute class distance) and the **severe error rate** (High predicted as Low or Low as High).
4. Error analysis by cluster and the most error-prone cells.

## Step 1: Create `src/train.py`

```python
import sys
import json
from itertools import product

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import PROC, MODELS, REPORTS, LEVEL_NAMES, RANDOM_STATE


def metrics(y, pred):
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    recall = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
    precision = cm.diagonal() / np.maximum(cm.sum(axis=0), 1)
    return {"macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
            "accuracy": round(float((y == pred).mean()), 4),
            "recall": dict(zip(LEVEL_NAMES, recall.round(4).tolist())),
            "precision": dict(zip(LEVEL_NAMES, precision.round(4).tolist())),
            "ordinal_mae": round(float(np.abs(y - pred).mean()), 4),
            "severe_error_rate": round(float((np.abs(y - pred) == 2).mean()), 4),
            "confusion_matrix_rows_true_cols_pred": cm.tolist()}


def load():
    table = pd.read_parquet(PROC / "model_table.parquet")
    feats = json.load(open(MODELS / "feature_list.json"))
    return table, feats


def get(table, feats, split):
    d = table[table["split"] == split]
    return d, d[feats].astype("float32"), d["next_level"].astype(int).values


def new_lgbm(num_leaves, lr):
    return lgb.LGBMClassifier(objective="multiclass", n_estimators=1000,
                              learning_rate=lr, num_leaves=num_leaves,
                              min_child_samples=50, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, random_state=RANDOM_STATE, verbose=-1)


def run_validation():
    table, feats = load()
    dtr, Xtr, ytr = get(table, feats, "train")
    dva, Xva, yva = get(table, feats, "val")
    results = {"baseline_last_week_level": metrics(yva, dva["level_1w"].astype(int).values)}

    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    lr.fit(Xtr, ytr)
    results["logistic_regression"] = metrics(yva, lr.predict(Xva))

    best, best_f1, log = None, -1, []
    for nl, rate in product([15, 31, 63], [0.03, 0.06]):
        m = new_lgbm(nl, rate)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)],
              callbacks=[lgb.early_stopping(50, verbose=False)])
        f1 = f1_score(yva, m.predict(Xva), average="macro")
        log.append({"num_leaves": nl, "learning_rate": rate,
                    "best_iteration": int(m.best_iteration_ or 0), "val_macro_f1": round(f1, 4)})
        print(log[-1])
        if f1 > best_f1:
            best, best_f1 = m, f1
    results["lightgbm"] = metrics(yva, best.predict(Xva))
    results["lightgbm_tuning_log"] = log

    joblib.dump(best, MODELS / "lgbm.joblib")
    gain = best.booster_.feature_importance(importance_type="gain")
    (pd.DataFrame({"feature": feats, "gain": gain}).sort_values("gain", ascending=False)
       .to_csv(REPORTS / "feature_importance.csv", index=False))
    (REPORTS / "val_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    for name in ["baseline_last_week_level", "logistic_regression", "lightgbm"]:
        r = results[name]
        print(f"{name:28s} macro-F1={r['macro_f1']}  acc={r['accuracy']}  "
              f"ordinal_mae={r['ordinal_mae']}  severe={r['severe_error_rate']}")
    print("Saved models/lgbm.joblib and reports/val_metrics.json")


def run_final(force=False):
    out = REPORTS / "test_metrics.json"
    if out.exists() and not force:
        sys.exit("test_metrics.json exists: the test set was already scored. Use --force only if you retrained.")
    table, feats = load()
    model = joblib.load(MODELS / "lgbm.joblib")
    dte, Xte, yte = get(table, feats, "test")
    pred = model.predict(Xte)
    proba = model.predict_proba(Xte)

    res = {"baseline_last_week_level": metrics(yte, dte["level_1w"].astype(int).values),
           "lightgbm": metrics(yte, pred)}
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    pr = dte[["cell", "week_start", "cluster", "level_1w", "next_level"]].copy()
    pr["pred"] = pred
    pr[["p_low", "p_med", "p_high"]] = proba
    pr.to_parquet(REPORTS / "predictions_test.parquet", index=False)

    pr["correct"] = (pr["pred"] == pr["next_level"].astype(int)).astype(int)
    pr["abs_err"] = (pr["pred"] - pr["next_level"].astype(int)).abs()
    (pr.groupby("cluster").agg(rows=("correct", "size"), accuracy=("correct", "mean"),
                               ordinal_mae=("abs_err", "mean")).round(3)
       .to_csv(REPORTS / "error_by_cluster.csv"))
    (pr.groupby("cell").agg(rows=("correct", "size"), accuracy=("correct", "mean"),
                            ordinal_mae=("abs_err", "mean"))
       .sort_values("ordinal_mae", ascending=False).head(20).round(3)
       .to_csv(REPORTS / "worst_cells.csv"))

    print("TEST (scored once)")
    for k in res:
        print(k, "macro-F1 =", res[k]["macro_f1"], "ordinal_mae =", res[k]["ordinal_mae"])
    print(json.dumps(res["lightgbm"]["confusion_matrix_rows_true_cols_pred"]))


if __name__ == "__main__":
    if "--final" in sys.argv:
        run_final(force="--force" in sys.argv)
    else:
        run_validation()
```

## Step 2: Validation run (tune and choose)

```powershell
python -m src.train
```

It trains Logistic Regression and six LightGBM settings (a few minutes), prints one line per model, saves `models/lgbm.joblib` and `reports/val_metrics.json`.

**What you want to see:** LightGBM macro-F1 above the baseline on `val`. The class definition is relative within a week, so a baseline that copies last week's class is already decent (often 0.5 to 0.6 macro-F1 for 3 balanced classes); a good model adds a few points. Chance for three classes is about 0.33. If LightGBM does **not** beat the baseline, that is still a valid finding: report it honestly, then try the two cheap improvements: add `class_weight="balanced"` and check the most important features in `reports/feature_importance.csv`. Do not tune on the test set.

## Step 3: Final run (test, once)

When you are happy with the validation result:

```powershell
python -m src.train --final
```

Copy the printed lines and `reports/test_metrics.json` into your notes. Do not rerun with `--force` to chase a better number: that is tuning on the test set.

## Step 4: Gate check, create `checks/check_phase6.py`

```python
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))   # lets the check import src/ and splits.py
import json
import joblib
import pandas as pd

feats = json.load(open("models/feature_list.json"))
model = joblib.load("models/lgbm.joblib")
val = json.load(open("reports/val_metrics.json"))
test = json.load(open("reports/test_metrics.json"))
table = pd.read_parquet("data/processed/model_table.parquet")

assert list(model.classes_) == [0, 1, 2]
assert model.n_features_in_ == len(feats)
X = table[table["split"] == "test"][feats].head(5).astype("float32")
p = model.predict_proba(X)
assert abs(p.sum(axis=1) - 1).max() < 1e-5

for name, r in [("val", val["lightgbm"]), ("test", test["lightgbm"])]:
    print(name, "macro-F1", r["macro_f1"], "recall", r["recall"], "ordinal_mae", r["ordinal_mae"])
print("baseline test macro-F1:", test["baseline_last_week_level"]["macro_f1"])
print("PHASE 6 PASSED")
```

```powershell
python checks\check_phase6.py
```

(It checks that the model loads, matches the feature list and produces valid probabilities. Whether you *beat* the baseline is a result to report, not a gate.)

## Be ready to explain (viva)

- **Gradient-boosted trees from first principles:** start from a constant prediction; repeatedly fit a small decision tree to the *errors* (gradients of the loss) of the current ensemble; add it with a small learning rate. For 3 classes it builds one tree per class per round and combines them with softmax into probabilities.
- **Decision tree split:** choose the feature and threshold that most reduce the loss (impurity) in the child nodes.
- **Hyper-parameters:** `num_leaves` (tree complexity), `learning_rate` (step size), `min_child_samples=50` (no leaf from tiny groups), `subsample`/`colsample_bytree` (random subsets against overfitting), early stopping (stop when validation loss stops improving).
- **Why macro-F1?** The mean of the three per-class F1 scores, so the High class counts as much as Low. `F1 = 2PR/(P+R)`.
- **Why ordinal error?** Predicting Low for a High cell is worse than Medium for a High cell; accuracy treats them the same.
- **Why trees, not an LSTM?** Tabular features, small data, explainable with feature importance and SHAP.
- **Why a time-based split?** A random split would train on weeks after the ones it is tested on.
- **Logistic regression** gives one weight per feature and a softmax; it is the sanity check that the trees add something.

## Report text to save
The val table (baseline, LR, LightGBM), the tuning log, the test metrics and confusion matrix, the feature-importance table, `error_by_cluster.csv`, `worst_cells.csv`, and a paragraph interpreting where the model fails (for example which cluster has the highest error, and that Medium is the hardest class).

## Common errors
- `lightgbm` install error on Windows: `pip install lightgbm` should give a wheel; if it fails, `pip install -U pip` first.
- `ValueError: could not convert string` : you passed a non-numeric column; `feature_list.json` must only contain numeric features.
- `early_stopping` not found: update lightgbm (`pip install -U lightgbm`).
- `LGBMDeprecationWarning: The argument 'eval_set' is deprecated`: harmless on newer LightGBM versions; training still works. (You can silence it by passing `eval_X=Xva, eval_y=yva` instead of `eval_set=[(Xva, yva)]` if your version accepts them.)
