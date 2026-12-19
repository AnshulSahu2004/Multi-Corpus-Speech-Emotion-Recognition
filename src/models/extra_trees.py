"""
Extra Trees Model Module (Branch A).

Constructs the configured Extra Trees ensemble with paper-specified hyperparameters:
- n_estimators: 800
- max_features: "sqrt"
- min_samples_leaf: 2
- class_weight: "balanced"
- random_state: 42
"""

from typing import Optional
from sklearn.ensemble import ExtraTreesClassifier


def build_extra_trees_classifier(
    n_estimators: int = 800,
    max_features: str = "sqrt",
    min_samples_leaf: int = 2,
    class_weight: str = "balanced",
    random_state: int = 42,
    n_jobs: int = -1,
) -> ExtraTreesClassifier:
    """Build and return configured ExtraTreesClassifier instance."""
    return ExtraTreesClassifier(
        n_estimators=n_estimators,
        max_features=max_features,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=n_jobs,
    )
