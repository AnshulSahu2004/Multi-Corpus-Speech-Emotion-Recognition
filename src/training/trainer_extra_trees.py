"""
Trainer Module for Extra Trees (Branch A).

Trains Extra Trees on acoustic features with strict leakage prevention:
- Normalization (StandardScaler) fitted on training data only.
- Computes predictions and probabilities for test partition.
- Returns fitted pipeline, scaler, and evaluated metrics.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.evaluation.classification_metrics import compute_ser_metrics
from src.models.extra_trees import build_extra_trees_classifier


class ExtraTreesTrainer:
    def __init__(
        self,
        n_estimators: int = 800,
        max_features: str = "sqrt",
        min_samples_leaf: int = 2,
        class_weight: str = "balanced",
        random_state: int = 42,
        n_jobs: int = -1,
    ):
        self.params = {
            "n_estimators": n_estimators,
            "max_features": max_features,
            "min_samples_leaf": min_samples_leaf,
            "class_weight": class_weight,
            "random_state": random_state,
            "n_jobs": n_jobs,
        }

    def train_and_evaluate(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Fit scaler and model on (X_train, y_train), evaluate on (X_test, y_test).
        """
        # Fit scaler strictly on training data
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_train)
        X_te_scaled = scaler.transform(X_test)

        # Build and fit model
        model = build_extra_trees_classifier(**self.params)
        model.fit(X_tr_scaled, y_train)

        # Predict
        y_pred = model.predict(X_te_scaled)
        y_prob = model.predict_proba(X_te_scaled)

        # Metrics
        metrics = compute_ser_metrics(y_true=y_test, y_pred=y_pred)

        return {
            "model": model,
            "scaler": scaler,
            "metrics": metrics,
            "y_true": y_test,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "X_train_scaled": X_tr_scaled,
            "X_test_scaled": X_te_scaled,
            "feature_names": feature_names,
        }
