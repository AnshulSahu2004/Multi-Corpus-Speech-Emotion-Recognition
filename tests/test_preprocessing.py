"""Unit tests for Unified Audio Preprocessing."""

import numpy as np
import pytest
from src.data.audio_preprocessing import preprocess_waveform


def test_preprocessing_shape_and_sr():
    """Verify preprocessed audio has exact shape (64000,) and sr 16000."""
    sr = 48000
    duration = 3.5
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # Sine wave with DC offset
    raw_signal = np.sin(2 * np.pi * 440 * t) + 0.25

    processed, out_sr = preprocess_waveform(
        y=raw_signal,
        sr=sr,
        target_sr=16000,
        duration_seconds=4.0,
        trim_top_db=30.0,
        preemphasis_coef=0.97,
    )

    assert out_sr == 16000
    assert processed.shape == (64000,)
    assert processed.dtype == np.float32
    assert np.isfinite(processed).all()


def test_preprocessing_dc_offset():
    """Verify waveform mean is effectively zero after preprocessing."""
    sr = 16000
    raw_signal = np.ones(32000, dtype=np.float32) * 0.5  # Constant DC

    processed, _ = preprocess_waveform(
        y=raw_signal,
        sr=sr,
        target_sr=16000,
        duration_seconds=4.0,
        trim_top_db=30.0,
        preemphasis_coef=0.97,
    )

    # For constant DC, silence trimming or mean removal drives mean to near 0
    assert abs(np.mean(processed)) < 1e-4


def test_preprocessing_multi_channel():
    """Verify stereo audio is correctly collapsed to mono."""
    sr = 16000
    t = np.linspace(0, 2.0, 32000, endpoint=False)
    left = np.sin(2 * np.pi * 440 * t)
    right = np.cos(2 * np.pi * 440 * t)
    stereo = np.vstack([left, right])

    processed, _ = preprocess_waveform(
        y=stereo,
        sr=sr,
        target_sr=16000,
        duration_seconds=4.0,
    )

    assert processed.ndim == 1
    assert processed.shape == (64000,)


def test_preprocessing_crop():
    """Verify signals longer than 4 seconds are symmetrically cropped."""
    sr = 16000
    raw_signal = np.random.randn(16000 * 7).astype(np.float32)

    processed, _ = preprocess_waveform(
        y=raw_signal,
        sr=sr,
        target_sr=16000,
        duration_seconds=4.0,
    )

    assert processed.shape == (64000,)
