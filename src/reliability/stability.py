"""Quantitative stability metrics for feature and saliency explanations."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def compare_ranked_attributions(reference: np.ndarray, perturbed: np.ndarray,
                               top_k_values=(5, 10, 20)) -> dict:
    a, b = np.asarray(reference, dtype=float).ravel(), np.asarray(perturbed, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Attribution shape mismatch: {a.shape} vs {b.shape}")
    rho = spearmanr(a, b).statistic if np.std(a) and np.std(b) else 0.0
    cosine = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))
    order_a = np.argsort(-np.abs(a))
    order_b = np.argsort(-np.abs(b))
    out = {"spearman": float(rho), "cosine": cosine}
    for k in top_k_values:
        ka, kb = set(order_a[:k].tolist()), set(order_b[:k].tolist())
        out[f"top_{k}_jaccard"] = len(ka & kb) / max(len(ka | kb), 1)
    return out


def compare_saliency_maps(reference: np.ndarray, perturbed: np.ndarray,
                          top_fraction: float = 0.10) -> dict:
    a, b = np.asarray(reference, dtype=float), np.asarray(perturbed, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"Saliency map shape mismatch: {a.shape} vs {b.shape}")
    vec_a, vec_b = a.ravel(), b.ravel()
    corr = np.corrcoef(vec_a, vec_b)[0, 1] if np.std(vec_a) and np.std(vec_b) else 0.0
    cosine = float(np.dot(vec_a, vec_b) / max(np.linalg.norm(vec_a) * np.linalg.norm(vec_b), 1e-12))
    n = max(1, int(round(top_fraction * len(vec_a))))
    top_a = set(np.argpartition(-vec_a, n - 1)[:n].tolist())
    top_b = set(np.argpartition(-vec_b, n - 1)[:n].tolist())
    union = top_a | top_b
    return {"map_correlation": float(corr), "cosine": cosine,
            "top_fraction_iou": len(top_a & top_b) / max(len(union), 1)}
