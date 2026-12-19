"""Deterministic waveform perturbations used by explanation stability runs."""
from __future__ import annotations

import numpy as np


def add_white_noise_snr(y: np.ndarray, snr_db: float, seed: int = 42) -> np.ndarray:
    x = np.asarray(y, dtype=np.float32)
    rng = np.random.default_rng(seed)
    signal_rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    noise_rms = signal_rms / (10.0 ** (snr_db / 20.0))
    noise = rng.normal(0.0, noise_rms, size=x.shape).astype(np.float32)
    return np.ascontiguousarray(x + noise)


def gain_change(y: np.ndarray, db: float) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(y, dtype=np.float32) * (10.0 ** (db / 20.0)))


def time_shift(y: np.ndarray, milliseconds: float, sample_rate: int = 16000) -> np.ndarray:
    x = np.asarray(y, dtype=np.float32)
    shift = int(round(milliseconds * sample_rate / 1000.0))
    result = np.zeros_like(x)
    if shift > 0:
        result[shift:] = x[:-shift]
    elif shift < 0:
        result[:shift] = x[-shift:]
    else:
        result[:] = x
    return result
