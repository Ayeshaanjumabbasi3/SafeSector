import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import MODELS, PROC
from src.explain import explain_row


@pytest.fixture(scope="module")
def assets():
    model = joblib.load(MODELS / "lgbm.joblib")
    features = json.loads((MODELS / "feature_list.json").read_text(encoding="utf-8"))
    table = pd.read_parquet(PROC / "app_table.parquet")
    return model, features, table


def test_probability_output_valid(assets):
    model, features, table = assets
    probabilities = model.predict_proba(table[features].head(200), validate_features=True)
    assert probabilities.shape == (200, 3)
    assert np.isfinite(probabilities).all() and (probabilities >= 0).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-10, rtol=0)


def test_same_inputs_same_probabilities(assets):
    model, features, table = assets
    inputs = table[features].head(20)
    np.testing.assert_array_equal(model.predict_proba(inputs), model.predict_proba(inputs))


def test_feature_manifest_order_matches_training(assets):
    model, features, _ = assets
    assert model.n_features_in_ == len(features)
    assert model.feature_name_ == features


def test_hotter_history_sanity_probe(assets):
    """Compare the Phase 10 guide's two inputs for one fixed cell."""
    model, features, table = assets
    cold = table[features].head(1).copy()
    hot = cold.copy()
    incident_columns = ["cnt_1w", "sum_4w", "sum_12w", "nbr_cnt_1w", "nbr_sum_4w"]
    cold[incident_columns], hot[incident_columns] = 0.0, 50.0
    assert model.predict_proba(hot)[0, 2] >= model.predict_proba(cold)[0, 2]


@pytest.mark.parametrize("class_idx", [0, 1, 2])
def test_explanation_reconstructs_class_score(assets, class_idx):
    model, features, table = assets
    row = table[features].head(1)
    contributions, bias = explain_row(model, row, features, class_idx=class_idx, top=len(features))
    raw_score = model.predict(row, raw_score=True)[0, class_idx]
    assert bias + contributions.sum() == pytest.approx(raw_score, abs=1e-10)
