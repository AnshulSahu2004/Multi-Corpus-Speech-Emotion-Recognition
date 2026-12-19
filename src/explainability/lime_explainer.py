"""LIME helpers for tree classifiers trained on standardized acoustic features."""
from __future__ import annotations

import numpy as np


def make_lime_explainer(X_train: np.ndarray, feature_names: list[str], class_names: list[str],
                        kernel_width: float = 0.75):
    from lime.lime_tabular import LimeTabularExplainer

    # LIME's default kernel width is 0.75 * sqrt(n_features). The config value
    # is that multiplier; using 0.75 as an absolute Euclidean width for 1,676
    # dimensions underflows almost every kernel weight to zero.
    effective_width = float(kernel_width) * np.sqrt(len(feature_names))
    return LimeTabularExplainer(
        training_data=np.asarray(X_train), feature_names=feature_names, class_names=class_names,
        mode="classification", discretize_continuous=False, kernel_width=effective_width,
        random_state=42,
    )


def explain_instance(explainer, x: np.ndarray, predict_proba, predicted_class: int,
                     num_features: int = 20, num_samples: int = 500):
    """Explain the fixed original predicted class, not the perturbed argmax."""
    return explainer.explain_instance(
        np.asarray(x, dtype=np.float64), predict_proba, labels=(int(predicted_class),),
        num_features=num_features, num_samples=num_samples,
    )
