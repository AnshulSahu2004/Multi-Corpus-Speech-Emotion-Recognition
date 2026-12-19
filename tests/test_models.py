"""Unit tests for Model Architectures."""

import torch
import pytest
from src.models.extra_trees import build_extra_trees_classifier
from src.models.cnn_bilstm import CNNBiLSTMAttention
from src.explainability.gradcam_explainer import gradcam
from src.training.trainer_cnn_bilstm import SpectrogramDataset, SpecAugment


def test_extra_trees_instantiation():
    """Verify Extra Trees ensemble initializes with paper parameters."""
    clf = build_extra_trees_classifier()
    assert clf.n_estimators == 800
    assert clf.max_features == "sqrt"
    assert clf.min_samples_leaf == 2
    assert clf.class_weight == "balanced"
    assert clf.random_state == 42


def test_cnn_bilstm_forward():
    """Verify CNN-BiLSTM-Attention forward pass shape."""
    model = CNNBiLSTMAttention(num_classes=6, n_mels=64)
    model.eval()

    # Input: batch of 4 spectrograms (B=4, C=1, Freq=64, Time=401)
    dummy_input = torch.randn(4, 1, 64, 401)
    with torch.no_grad():
        logits, attn = model(dummy_input, return_attention=True)

    assert logits.shape == (4, 6)
    assert attn is not None
    assert attn.shape == (4, 100)  # Time dimension reduced by pool (2, 2) and (2, 2) -> 401 // 4 = 100
    # Attention weights must sum to 1 over time
    assert torch.allclose(attn.sum(dim=-1), torch.ones(4), atol=1e-5)


def test_cnn_bilstm_last_conv_layer():
    """Verify get_last_conv_layer returns valid Conv2d for Grad-CAM."""
    model = CNNBiLSTMAttention()
    last_conv = model.get_last_conv_layer()
    assert isinstance(last_conv, torch.nn.Conv2d)
    assert last_conv.out_channels == 128


def test_gradcam_shape_is_separate_from_temporal_attention():
    model = CNNBiLSTMAttention(num_classes=6, n_mels=64)
    model.eval()
    probs, class_index, cam, attention = gradcam(model, torch.randn(1, 64, 401))
    assert probs.shape == (6,)
    assert 0 <= class_index < 6
    assert cam.shape == (64, 401)
    assert attention.shape == (1, 100)


def test_specaugment_is_enabled_only_for_training_dataset():
    specs = torch.ones(1, 64, 401).numpy()
    labels = [0]
    valid_ds = SpectrogramDataset(specs, labels, mean=0.0, std=1.0, augment=False)
    assert torch.equal(valid_ds[0][0], valid_ds[0][0])
    train_ds = SpectrogramDataset(specs, labels, mean=0.0, std=1.0, augment=True,
                                  spec_augment=SpecAugment(std_noise=0.015))
    assert not torch.equal(train_ds[0][0], train_ds[0][0])
