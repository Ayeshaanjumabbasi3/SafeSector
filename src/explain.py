"""Explain a single forecast with LightGBM's exact TreeSHAP contributions."""

from numbers import Integral

import numpy as np
import pandas as pd


def explain_row(model, x_row, feats, class_idx=2, top=8):
    """Return the largest contributions and bias for one class's raw score."""
    if len(x_row) != 1:
        raise ValueError("Choose exactly one cell and origin week to explain.")
    if not isinstance(class_idx, Integral) or not 0 <= class_idx < len(model.classes_):
        raise ValueError("Choose a valid class index.")
    if not isinstance(top, Integral) or top < 1:
        raise ValueError("Request at least one feature contribution.")

    matrix = x_row[list(feats)].astype("float32")
    size = len(feats) + 1
    values = np.asarray(model.predict(matrix, pred_contrib=True, validate_features=True))
    if values.shape != (1, len(model.classes_) * size) or not np.isfinite(values).all():
        raise ValueError("LightGBM returned an unexpected contribution layout.")
    block = values.reshape(len(model.classes_), size)[class_idx]
    contributions = pd.Series(block[:-1], index=feats, name="contribution")
    order = contributions.abs().sort_values(ascending=False, kind="stable").index
    return contributions.loc[order].head(top), float(block[-1])
