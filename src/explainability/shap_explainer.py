"""SHAP helpers for the configured Extra Trees branch."""
from __future__ import annotations

import numpy as np


def explain_tree_model(model, X: np.ndarray, feature_names: list[str]) -> np.ndarray:
    """Return SHAP values shaped (samples, features, classes)."""
    import shap

    values = shap.TreeExplainer(model).shap_values(X, check_additivity=False)
    if isinstance(values, list):
        result = np.stack(values, axis=-1)
    else:
        result = np.asarray(values)
        if result.ndim == 2:  # binary/single-output estimators
            result = result[..., None]
        elif result.ndim == 3 and result.shape[0] == len(feature_names):
            result = np.moveaxis(result, 0, 1)
    if result.shape[:2] != (len(X), len(feature_names)):
        raise ValueError(f"Unexpected SHAP shape {result.shape}; expected (n,features,classes)")
    return result


def global_importance(shap_values: np.ndarray, feature_names: list[str]) -> list[tuple[str, float]]:
    importance = np.mean(np.abs(shap_values), axis=(0, 2))
    return sorted(zip(feature_names, importance.tolist()), key=lambda item: item[1], reverse=True)
