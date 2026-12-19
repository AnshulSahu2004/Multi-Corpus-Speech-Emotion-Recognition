"""Unit tests for Feature Extraction Dimensions and Invariance."""

import numpy as np
import pytest
from src.features.acoustic_features import extract_1676_acoustic_features, get_feature_names
from src.features.spectrogram_features import extract_logmel_spectrogram


def test_acoustic_feature_dimensions_and_keys():
    """Verify acoustic feature extraction produces exactly 1,676 features with fixed ordering."""
    sr = 16000
    y = np.random.randn(64000).astype(np.float32)

    feats1 = extract_1676_acoustic_features(y, sr=sr)
    assert len(feats1) == 1676

    names = get_feature_names()
    assert len(names) == 1676
    assert list(feats1.keys()) == names

    # Run on second signal to verify identical keys
    y2 = np.sin(np.linspace(0, 100, 64000)).astype(np.float32)
    feats2 = extract_1676_acoustic_features(y2, sr=sr)
    assert list(feats2.keys()) == names


def test_logmel_spectrogram_shape():
    """Verify Log-Mel spectrogram produces shape (64, 401)."""
    sr = 16000
    y = np.random.randn(64000).astype(np.float32)

    log_mel = extract_logmel_spectrogram(
        y=y,
        sr=sr,
        n_mels=64,
        frame_length=400,
        hop_length=160,
    )

    assert log_mel.shape == (64, 401)
    assert log_mel.dtype == np.float32
    assert np.isfinite(log_mel).all()
