"""Deletion/insertion and matched-random fidelity for fixed-class predictions."""
from __future__ import annotations

import numpy as np


def feature_fidelity(predict_proba, x: np.ndarray, baseline: np.ndarray,
                     ranked_indices: np.ndarray, fixed_class: int,
                     budgets=(0.05, 0.10, 0.20, 0.30, 0.50),
                     random_repeats: int = 5, seed: int = 42) -> list[dict]:
    """Measure confidence for one fixed original class as ranked features change.

    Deletion replaces selected original values with training reference values;
    insertion starts at the reference vector and restores selected values.
    Matched random masks use the same number of features. Class is never re-picked.
    """
    x = np.asarray(x, dtype=np.float32).ravel()
    base = np.asarray(baseline, dtype=np.float32).ravel()
    ranking = np.asarray(ranked_indices, dtype=int).ravel()
    if x.shape != base.shape or len(ranking) != len(x) or set(ranking.tolist()) != set(range(len(x))):
        raise ValueError("Fidelity inputs must have matching features and a complete feature ranking")
    original_conf = float(predict_proba(x[None, :])[0, int(fixed_class)])
    rows = []
    rng = np.random.default_rng(seed)
    n_features = len(x)
    for budget in budgets:
        k = max(1, min(n_features, int(round(float(budget) * n_features))))
        selected = ranking[:k]
        deleted = x.copy(); deleted[selected] = base[selected]
        inserted = base.copy(); inserted[selected] = x[selected]
        deletion_conf = float(predict_proba(deleted[None, :])[0, int(fixed_class)])
        insertion_conf = float(predict_proba(inserted[None, :])[0, int(fixed_class)])
        random_deletion, random_insertion = [], []
        for _ in range(random_repeats):
            random_idx = rng.choice(n_features, size=k, replace=False)
            xd = x.copy(); xd[random_idx] = base[random_idx]
            xi = base.copy(); xi[random_idx] = x[random_idx]
            random_deletion.append(float(predict_proba(xd[None, :])[0, int(fixed_class)]))
            random_insertion.append(float(predict_proba(xi[None, :])[0, int(fixed_class)]))
        rows.append({
            "budget": float(budget), "n_masked": k, "fixed_class": int(fixed_class),
            "original_confidence": original_conf, "deletion_confidence": deletion_conf,
            "insertion_confidence": insertion_conf,
            "random_deletion_confidence": float(np.mean(random_deletion)),
            "random_insertion_confidence": float(np.mean(random_insertion)),
            "deletion_confidence_drop": original_conf - deletion_conf,
            "random_deletion_confidence_drop": original_conf - float(np.mean(random_deletion)),
            "insertion_confidence_gain": insertion_conf - float(predict_proba(base[None, :])[0, int(fixed_class)]),
            "random_insertion_confidence_gain": float(np.mean(random_insertion)) - float(predict_proba(base[None, :])[0, int(fixed_class)]),
        })
    return rows


def map_fidelity(predict_proba, x: np.ndarray, baseline: np.ndarray, attribution_map: np.ndarray,
                 fixed_class: int, budgets=(0.05, 0.10, 0.20, 0.30, 0.50),
                 random_repeats: int = 5, seed: int = 42) -> list[dict]:
    """Deletion/insertion fidelity for spectrogram pixels, with fixed class.

    `predict_proba` accepts a batch shaped (N, frequency, time). Pixels are
    replaced by train-partition reference values or restored from the example.
    Random masks use the same number of pixels as the saliency-ranked mask.
    """
    x = np.asarray(x, dtype=np.float32)
    base = np.asarray(baseline, dtype=np.float32)
    saliency = np.asarray(attribution_map, dtype=np.float32)
    if x.shape != base.shape or x.shape != saliency.shape:
        raise ValueError("Spectrogram, reference, and saliency map shapes must match")
    flat_x, flat_base = x.ravel(), base.ravel()
    ranking = np.argsort(-np.abs(saliency.ravel()))
    original_conf = float(predict_proba(x[None])[0, int(fixed_class)])
    base_conf = float(predict_proba(base[None])[0, int(fixed_class)])
    rng = np.random.default_rng(seed)
    rows = []
    for budget in budgets:
        k = max(1, min(len(flat_x), int(round(float(budget) * len(flat_x)))))
        selected = ranking[:k]
        deleted = flat_x.copy(); deleted[selected] = flat_base[selected]
        inserted = flat_base.copy(); inserted[selected] = flat_x[selected]
        dconf = float(predict_proba(deleted.reshape((1,) + x.shape))[0, int(fixed_class)])
        iconf = float(predict_proba(inserted.reshape((1,) + x.shape))[0, int(fixed_class)])
        random_d, random_i = [], []
        for _ in range(random_repeats):
            indices = rng.choice(len(flat_x), size=k, replace=False)
            d = flat_x.copy(); d[indices] = flat_base[indices]
            i = flat_base.copy(); i[indices] = flat_x[indices]
            random_d.append(float(predict_proba(d.reshape((1,) + x.shape))[0, int(fixed_class)]))
            random_i.append(float(predict_proba(i.reshape((1,) + x.shape))[0, int(fixed_class)]))
        random_d_mean, random_i_mean = float(np.mean(random_d)), float(np.mean(random_i))
        rows.append({"budget": float(budget), "n_masked": k, "fixed_class": int(fixed_class),
                     "original_confidence": original_conf, "deletion_confidence": dconf,
                     "insertion_confidence": iconf, "random_deletion_confidence": random_d_mean,
                     "random_insertion_confidence": random_i_mean,
                     "deletion_confidence_drop": original_conf - dconf,
                     "random_deletion_confidence_drop": original_conf - random_d_mean,
                     "insertion_confidence_gain": iconf - base_conf,
                     "random_insertion_confidence_gain": random_i_mean - base_conf})
    return rows
