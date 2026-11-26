"""Verify the saved classifier and reconcile the existing evaluation artifacts."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS, REPORTS
from src.features import FEATURE_FILE
from src.train import (BASELINE, CLASSES, MODEL_FILE, PREDICTION_KEYS, PROBABILITY_COLUMNS,
                       TEST_FILE, VALIDATION_FILE, error_tables, input_provenance, load_split,
                       metrics, read_json, sha256)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_saved_predictions(split, features, report):
    expected, _ = load_split(split, features)
    predictions = pd.read_parquet(REPORTS / f"predictions_{split}.parquet")
    pd.testing.assert_frame_equal(predictions[PREDICTION_KEYS].reset_index(drop=True),
                                  expected[PREDICTION_KEYS].reset_index(drop=True))
    probabilities = predictions[PROBABILITY_COLUMNS].to_numpy()
    require(np.isfinite(probabilities).all() and (probabilities >= 0).all() and
            (probabilities <= 1).all(), f"Invalid {split} probabilities.")
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(predictions["pred"], CLASSES[probabilities.argmax(axis=1)])
    actual = predictions["next_level"]
    for name, column in ((BASELINE, "level_1w"), ("lightgbm", "pred")):
        require(report[name] == metrics(actual, predictions[column]), f"Inconsistent {split} {name} metrics.")
    if split == "val":
        require(predictions["logistic_pred"].isin(CLASSES).all() and
                report["logistic_regression"] == metrics(actual, predictions["logistic_pred"]),
                "Inconsistent logistic regression validation metrics.")
    return predictions


def check():
    features = read_json(MODELS / FEATURE_FILE)
    validation = read_json(REPORTS / VALIDATION_FILE)
    test = read_json(REPORTS / TEST_FILE)
    model = joblib.load(MODELS / MODEL_FILE)
    source = {**input_provenance(), "model_sha256": sha256(MODELS / MODEL_FILE)}
    require(validation["provenance"] == test["provenance"] == source,
            "The saved evaluation does not match the model and input snapshot.")
    np.testing.assert_array_equal(model.classes_, CLASSES)
    require(model.n_features_in_ == len(features) and list(model.feature_name_) == features,
            "Saved LightGBM feature order differs from the training manifest.")
    chosen = validation["selected_lightgbm"]
    require(chosen == max(validation["lightgbm_tuning_log"], key=lambda trial: trial["val_macro_f1"]) and
            round(chosen["val_macro_f1"], 4) == validation["lightgbm"]["macro_f1"] and
            model.best_iteration_ == chosen["best_iteration"] and
            all(model.get_params()[name] == chosen[name]
                for name in ("num_leaves", "learning_rate", "class_weight")),
            "Saved classifier differs from the selected validation candidate.")

    _, forecast = load_split("unlabeled", features)
    require(not forecast.empty, "Expected rows for the final forecast week.")
    probabilities = model.predict_proba(forecast.head(5), validate_features=True)
    require(probabilities.shape == (min(5, len(forecast)), len(CLASSES)) and
            np.isfinite(probabilities).all() and (probabilities >= 0).all() and
            (probabilities <= 1).all(), "The model failed the forecast probability check.")
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-10, rtol=0)

    validation_predictions = check_saved_predictions("val", features, validation)
    test_predictions = check_saved_predictions("test", features, test)
    require(len(validation_predictions) == validation["validation_rows"] and
            len(test_predictions) == test["test_rows"], "Prediction row totals differ from the reports.")
    clusters, cells = error_tables(test_predictions)
    for name, actual in (("error_by_cluster.csv", clusters), ("worst_cells.csv", cells)):
        expected = pd.read_csv(REPORTS / name, index_col=0)
        pd.testing.assert_frame_equal(expected, actual.round(4), check_dtype=False, check_index_type=False)
    importance = pd.read_csv(REPORTS / "feature_importance.csv").set_index("feature")
    require(importance.index.is_unique and set(importance.index) == set(features),
            "Feature importance differs from the classifier feature list.")
    np.testing.assert_allclose(importance.loc[features, "gain"],
                               model.booster_.feature_importance(importance_type="gain"))

    lines = [
        f"Saved LightGBM load verified for {len(features)} ordered features and classes {CLASSES.tolist()}.",
        "Forecast probability check passed on final-week inputs.",
        "Validation and test metrics reconcile with the saved predictions.",
        f"Validation macro-F1 {validation['lightgbm']['macro_f1']:.4f} | "
        f"Baseline {validation[BASELINE]['macro_f1']:.4f}",
        f"Test macro-F1 {test['lightgbm']['macro_f1']:.4f} | Baseline {test[BASELINE]['macro_f1']:.4f}",
        f"Test ordinal MAE {test['lightgbm']['ordinal_mae']:.4f} | "
        f"Severe error rate {test['lightgbm']['severe_error_rate']:.2%}",
        "PHASE 6 PASSED",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    report = check()
    (REPORTS / "phase6_gate.txt").write_text(report, encoding="utf-8")
    print(report, end="")
