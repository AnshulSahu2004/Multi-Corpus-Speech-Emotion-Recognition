"""Unit tests for Leakage Prevention and Partition Validation."""

import pandas as pd
import pytest
from src.data.label_mapping import LABELS_6, map_emodb_emotion, map_emovo_emotion, map_ravdess_emotion
from src.data.speaker_splitter import create_cross_corpus_split, create_within_corpus_folds


def test_label_mapping_exclusion():
    """Verify calm, surprise, and boredom are excluded and never merged into neutral."""
    # RAVDESS calm (2) and surprise (8)
    _, mapped_calm, id_calm = map_ravdess_emotion(2)
    assert mapped_calm is None and id_calm is None
    _, mapped_surp, id_surp = map_ravdess_emotion(8)
    assert mapped_surp is None and id_surp is None

    # EMOVO surprise (sor)
    _, mapped_sor, id_sor = map_emovo_emotion("sor")
    assert mapped_sor is None and id_sor is None

    # EMO-DB boredom (L)
    _, mapped_l, id_l = map_emodb_emotion("L")
    assert mapped_l is None and id_l is None

    # Neutral mapping
    _, mapped_neu, id_neu = map_ravdess_emotion(1)
    assert mapped_neu == "neutral" and id_neu == 0


def test_speaker_disjoint_within_corpus():
    """Verify within-corpus folds have zero speaker overlap across train, val, and test."""
    dummy_data = []
    # 10 speakers, 10 samples each
    for s_idx in range(10):
        spk = f"SPK_{s_idx:02d}"
        for i in range(10):
            dummy_data.append({
                "sample_id": f"S{len(dummy_data)}",
                "speaker_global": spk,
                "label_id": i % 6,
            })
    df = pd.DataFrame(dummy_data)

    folds = create_within_corpus_folds(df, n_splits=5, val_ratio=0.20, random_state=42)
    assert len(folds) == 5

    for f in folds:
        train_spk = set(f["train_speakers"])
        val_spk = set(f["val_speakers"])
        test_spk = set(f["test_speakers"])

        # Mutual exclusivity
        assert len(train_spk & val_spk) == 0
        assert len(train_spk & test_spk) == 0
        assert len(val_spk & test_spk) == 0

        # Index verification
        assert len(set(f["train_indices"]) & set(f["val_indices"])) == 0
        assert len(set(f["train_indices"]) & set(f["test_indices"])) == 0
        assert len(set(f["val_indices"]) & set(f["test_indices"])) == 0


def test_cross_corpus_separation():
    """Verify zero overlap between source and target corpora."""
    source_df = pd.DataFrame({
        "speaker_global": [f"SRC_SPK_{i}" for i in range(10)],
        "label_id": [0] * 10
    })
    target_df = pd.DataFrame({
        "speaker_global": [f"TGT_SPK_{i}" for i in range(5)],
        "label_id": [0] * 5
    })

    split = create_cross_corpus_split(source_df, target_df, val_ratio=0.20, random_state=42)
    train_spk = set(split["train_speakers"])
    val_spk = set(split["val_speakers"])
    test_spk = set(split["test_speakers"])

    assert len(train_spk & val_spk) == 0
    assert len(train_spk & test_spk) == 0
    assert len(val_spk & test_spk) == 0
