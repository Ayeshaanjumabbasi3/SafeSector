"""Tune on validation weeks and evaluate the saved risk classifier once on test."""

import argparse
import json
from contextlib import contextmanager
from hashlib import file_digest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.config import LEVEL_NAMES, MODELS, PROC, RANDOM_STATE, REPORTS, ROOT
from src.features import FEATURE_FILE, TABLE_FILE


MODEL_FILE = "lgbm.joblib"
VALIDATION_FILE = "val_metrics.json"
TEST_FILE = "test_metrics.json"
CLASSES = np.arange(len(LEVEL_NAMES))
PROBABILITY_COLUMNS = ["p_low", "p_med", "p_high"]
PREDICTION_KEYS = ["cell", "week_start", "cluster", "level_1w", "next_level"]
BASELINE = "baseline_last_week_level"


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=int), np.asarray(predicted, dtype=int)
    matrix = confusion_matrix(actual, predicted, labels=CLASSES)
    correct = matrix.diagonal()
    support = matrix.sum(axis=1)
    precision = correct / np.maximum(matrix.sum(axis=0), 1)
    recall = correct / np.maximum(support, 1)
    ordinal_error = np.abs(actual - predicted)
    return {
        "macro_f1": round(float(f1_score(actual, predicted, labels=CLASSES, average="macro")), 4),
        "accuracy": round(float(np.mean(actual == predicted)), 4),
        "recall": dict(zip(LEVEL_NAMES, recall.round(4).tolist())),
        "precision": dict(zip(LEVEL_NAMES, precision.round(4).tolist())),
        "support": dict(zip(LEVEL_NAMES, support.tolist())),
        "ordinal_mae": round(float(ordinal_error.mean()), 4),
        "severe_error_rate": round(float(np.mean(ordinal_error == 2)), 4),
        "confusion_matrix_rows_true_cols_pred": matrix.tolist(),
    }


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def input_provenance():
    return {"table_sha256": sha256(PROC / TABLE_FILE), "features_sha256": sha256(MODELS / FEATURE_FILE)}


def load_split(split, features):
    columns = list(dict.fromkeys([*PREDICTION_KEYS, *features]))
    rows = pd.read_parquet(PROC / TABLE_FILE, columns=columns, filters=[("split", "==", split)])
    matrix = rows.loc[:, features].astype("float32")
    return rows, matrix


def labels_of(rows):
    if rows.empty or not rows["next_level"].isin(CLASSES).all():
        raise ValueError("Every supervised row must have a valid next-week risk level.")
    return rows["next_level"].to_numpy(dtype=int)


def prediction_table(rows, model, matrix):
    if not np.array_equal(model.classes_, CLASSES):
        raise ValueError("Unexpected model probability class order.")
    if list(model.feature_name_) != matrix.columns.to_list():
        raise ValueError("The model and feature manifest use different column orders.")
    probabilities = model.predict_proba(matrix, validate_features=True)
    result = rows[PREDICTION_KEYS].copy()
    result["pred"] = model.classes_[probabilities.argmax(axis=1)]
    result[PROBABILITY_COLUMNS] = probabilities
    return result


@contextmanager
def phase_lock():
    lock = REPORTS / ".phase6.lock"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise RuntimeError("A Phase 6 run is already active or left its lock behind.") from exc
    try:
        yield
    finally:
        lock.rmdir()


def new_lgbm(num_leaves, learning_rate):
    return lgb.LGBMClassifier(
        objective="multiclass", n_estimators=1_000, learning_rate=learning_rate, num_leaves=num_leaves,
        min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=RANDOM_STATE, n_jobs=4, verbosity=-1, deterministic=True, force_col_wise=True,
    )


def run_validation():
    inputs = input_provenance()
    features = read_json(MODELS / FEATURE_FILE)
    train, x_train = load_split("train", features)
    validation, x_val = load_split("val", features)
    y_train, y_val = labels_of(train), labels_of(validation)
    if train["week_start"].max() >= validation["week_start"].min():
        raise ValueError("Training weeks must precede validation.")

    baseline = metrics(y_val, validation["level_1w"])
    print(f"Validation last-week baseline macro-F1 {baseline['macro_f1']:.4f}.", flush=True)
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2_000))
    with threadpool_limits(limits=1, user_api="blas"):
        logistic.fit(x_train, y_train)
        logistic_preds = logistic.predict(x_val)
    logistic_result = metrics(y_val, logistic_preds)
    print(f"Validation logistic regression macro-F1 {logistic_result['macro_f1']:.4f}.", flush=True)

    tuning_log = []
    best_score, best_model = -1.0, None
    for leaves, rate in product((15, 31, 63), (0.03, 0.06)):
        print(f"Fitting LightGBM with {leaves} leaves and learning rate {rate}.", flush=True)
        model = new_lgbm(leaves, rate)
        model.fit(x_train, y_train, eval_X=x_val, eval_y=y_val, eval_metric="multi_logloss",
                  callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)])
        score = float(f1_score(y_val, model.predict(x_val), labels=CLASSES, average="macro"))
        trial = {
            "num_leaves": leaves, "learning_rate": rate, "class_weight": model.class_weight,
            "best_iteration": int(model.best_iteration_), "val_macro_f1": score,
        }
        tuning_log.append(trial)
        print(f"Validation macro-F1 {score:.4f} at iteration {model.best_iteration_}.", flush=True)
        if score > best_score:
            best_score, best_model, chosen = score, model, trial

    predictions = prediction_table(validation, best_model, x_val)
    predictions["logistic_pred"] = logistic_preds
    results = {
        BASELINE: baseline,
        "logistic_regression": logistic_result,
        "lightgbm": metrics(y_val, predictions["pred"]),
        "lightgbm_tuning_log": tuning_log,
        "selected_lightgbm": chosen,
        "train_rows": len(train),
        "validation_rows": len(validation),
    }
    if inputs != input_provenance():
        raise ValueError("Phase 5 inputs changed during validation.")
    with TemporaryDirectory(prefix=".validation-", dir=ROOT) as staged:
        stage = Path(staged)
        joblib.dump(best_model, stage / MODEL_FILE)
        results["provenance"] = {**inputs, "model_sha256": sha256(stage / MODEL_FILE)}
        importance = pd.DataFrame({
            "feature": features,
            "gain": best_model.booster_.feature_importance(importance_type="gain"),
        })
        importance.sort_values("gain", ascending=False, kind="stable").to_csv(
            stage / "feature_importance.csv", index=False)
        predictions.to_parquet(stage / "predictions_val.parquet", index=False)
        write_json(stage / VALIDATION_FILE, results)
        for name in ("feature_importance.csv", "predictions_val.parquet"):
            (stage / name).replace(REPORTS / name)
        (stage / MODEL_FILE).replace(MODELS / MODEL_FILE)
        (stage / VALIDATION_FILE).replace(REPORTS / VALIDATION_FILE)
    print(f"Selected LightGBM validation macro-F1 {results['lightgbm']['macro_f1']:.4f}.", flush=True)


def error_tables(predictions):
    errors = (predictions["pred"] - predictions["next_level"]).abs()
    annotated = predictions.assign(correct=errors.eq(0), abs_err=errors, severe=errors.eq(2))
    aggregations = dict(rows=("correct", "size"), accuracy=("correct", "mean"),
                        ordinal_mae=("abs_err", "mean"), severe_error_rate=("severe", "mean"))
    clusters = annotated.groupby("cluster").agg(**aggregations)
    cells = annotated.groupby("cell").agg(**aggregations)
    cells = cells.sort_values(["ordinal_mae", "accuracy"], ascending=[False, True], kind="stable")
    return clusters, cells.head(20)


def summarize(validation, test, clusters, cells):
    model, baseline = test["lightgbm"], test[BASELINE]
    weakest = min(model["recall"], key=model["recall"].get)
    worst_cluster = clusters["ordinal_mae"].idxmax()
    lines = [
        "CityMind-Risk Phase 6 classifier evaluation",
        "The models use training weeks for fitting. LightGBM uses validation log loss for early "
        "stopping and validation macro-F1 to choose settings.",
        "Logistic regression gives a linear reference. Boosted trees can model nonlinear interactions "
        "among the tabular features and support feature attribution.",
        "Validation macro-F1",
        *(f"  {name} {validation[name]['macro_f1']:.4f}"
          for name in (BASELINE, "logistic_regression", "lightgbm")),
        "Held-out results",
        f"  LightGBM macro-F1 {model['macro_f1']:.4f} | Last-week baseline {baseline['macro_f1']:.4f}",
        f"  Difference {model['macro_f1'] - baseline['macro_f1']:+.4f}",
        f"  LightGBM accuracy {model['accuracy']:.2%}, ordinal MAE {model['ordinal_mae']:.4f}, "
        f"severe error rate {model['severe_error_rate']:.2%}",
        f"Lowest test recall was {weakest} at {model['recall'][weakest]:.2%}.",
        f"Cluster {worst_cluster} had the highest mean ordinal error "
        f"({clusters.loc[worst_cluster, 'ordinal_mae']:.4f}).",
        f"Cell {cells.index[0]} had the highest mean ordinal error among tested cells "
        f"({cells.iloc[0]['ordinal_mae']:.4f}).",
        "The Phase 3 geographic features use fixed snapshots across historical weeks.",
    ]
    return "\n".join(lines) + "\n"


def run_final(force=False):
    final_path = REPORTS / TEST_FILE
    if final_path.exists() and not force:
        raise ValueError("The held-out test was already scored. Use --force for an explicit replay.")
    validation = read_json(REPORTS / VALIDATION_FILE)
    provenance = {**input_provenance(), "model_sha256": sha256(MODELS / MODEL_FILE)}
    if provenance != validation["provenance"]:
        raise ValueError("The model or Phase 5 inputs differ from the validated snapshot.")
    features = read_json(MODELS / FEATURE_FILE)
    model = joblib.load(MODELS / MODEL_FILE)
    test, matrix = load_split("test", features)
    actual = labels_of(test)
    predictions = prediction_table(test, model, matrix)
    results = {
        BASELINE: metrics(actual, test["level_1w"]),
        "lightgbm": metrics(actual, predictions["pred"]),
        "test_rows": len(test),
        "provenance": provenance,
    }
    clusters, cells = error_tables(predictions)
    summary = summarize(validation, results, clusters, cells)
    with TemporaryDirectory(prefix=".test-", dir=ROOT) as staged:
        stage = Path(staged)
        predictions.to_parquet(stage / "predictions_test.parquet", index=False)
        clusters.round(4).to_csv(stage / "error_by_cluster.csv")
        cells.round(4).to_csv(stage / "worst_cells.csv")
        (stage / "evaluation_summary.txt").write_text(summary, encoding="utf-8")
        write_json(stage / TEST_FILE, results)
        for name in ("predictions_test.parquet", "error_by_cluster.csv", "worst_cells.csv",
                     "evaluation_summary.txt", TEST_FILE):
            (stage / name).replace(REPORTS / name)
    print(summary, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="Score the frozen model on held-out weeks.")
    parser.add_argument("--force", action="store_true", help="Replay an already published held-out evaluation.")
    args = parser.parse_args()
    if args.force and not args.final:
        parser.error("--force requires --final.")
    try:
        with phase_lock():
            if args.final:
                run_final(force=args.force)
            else:
                run_validation()
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
