"""
Classification Metrics Module.

Calculates standard SER evaluation metrics:
- Accuracy
- Balanced Accuracy / Unweighted Average Recall (UAR)
- Macro Precision
- Macro Recall
- Macro F1
- Per-class Precision, Recall, F1
- Confusion Matrix
"""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.data.label_mapping import LABELS_6


def compute_ser_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compute comprehensive SER classification metrics.
    """
    if labels is None:
        labels = LABELS_6

    num_classes = len(labels)
    target_ids = list(range(num_classes))

    acc = float(accuracy_score(y_true, y_pred))
    uar = float(balanced_accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, labels=target_ids, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, labels=target_ids, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, labels=target_ids, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, labels=target_ids, average="weighted", zero_division=0))

    # Per-class metrics
    prec_per_class = precision_score(y_true, y_pred, labels=target_ids, average=None, zero_division=0)
    rec_per_class = recall_score(y_true, y_pred, labels=target_ids, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, labels=target_ids, average=None, zero_division=0)

    cm = confusion_matrix(y_true, y_pred, labels=target_ids)

    metrics = {
        "n_samples": int(len(y_true)),
        "accuracy": acc,
        "uar": uar,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "confusion_matrix": cm,
    }

    for idx, lbl in enumerate(labels):
        metrics[f"precision_{lbl}"] = float(prec_per_class[idx])
        metrics[f"recall_{lbl}"] = float(rec_per_class[idx])
        metrics[f"f1_{lbl}"] = float(f1_per_class[idx])

    return metrics
