"""
Speaker Independent Splitting Module.

Provides leak-free, strictly speaker-disjoint cross-validation folds and
train/validation splits for within-corpus and cross-corpus experiments.
Guarantees zero speaker overlap across partitions.
"""

from typing import Any, Dict, Iterator, List, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold


def create_within_corpus_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    val_ratio: float = 0.20,
    random_state: int = 42,
) -> List[Dict[str, Any]]:
    """
    Generate speaker-disjoint train / val / test folds for a given corpus DataFrame.
    
    Args:
        df: DataFrame containing samples of a single corpus. Must include 'speaker_global'.
        n_splits: Number of test folds (default: 5). If speaker count < n_splits,
                  adjusts n_splits to speaker count (Leave-One-Speaker-Out).
        val_ratio: Proportion of training speakers reserved for validation.
        random_state: Random seed for deterministic reproducibility.
        
    Returns:
        List of fold dictionaries, each containing:
            'fold': int,
            'train_indices': np.ndarray,
            'val_indices': np.ndarray,
            'test_indices': np.ndarray,
            'train_speakers': List[str],
            'val_speakers': List[str],
            'test_speakers': List[str]
    """
    unique_speakers = sorted(df["speaker_global"].unique())
    n_speakers = len(unique_speakers)
    actual_splits = min(n_splits, n_speakers)

    # Use GroupKFold on speakers to partition into test folds
    gkf = GroupKFold(n_splits=actual_splits)
    groups = df["speaker_global"].values

    folds = []
    rng = np.random.RandomState(random_state)

    for fold_idx, (train_val_idx, test_idx) in enumerate(gkf.split(df, groups=groups)):
        train_val_speakers = sorted(df.iloc[train_val_idx]["speaker_global"].unique())
        test_speakers = sorted(df.iloc[test_idx]["speaker_global"].unique())

        # Select validation speakers strictly from train_val_speakers
        # Ensure at least 1 speaker in val and at least 1 in train
        n_tv = len(train_val_speakers)
        n_val_spk = max(1, int(round(n_tv * val_ratio)))
        if n_tv - n_val_spk < 1:
            n_val_spk = 1

        # Deterministically shuffle train_val_speakers
        shuffled_tv = list(train_val_speakers)
        rng.shuffle(shuffled_tv)

        val_speakers = sorted(shuffled_tv[:n_val_spk])
        train_speakers = sorted(shuffled_tv[n_val_spk:])

        # Get sample row indices
        train_mask = df["speaker_global"].isin(train_speakers)
        val_mask = df["speaker_global"].isin(val_speakers)
        test_mask = df["speaker_global"].isin(test_speakers)

        train_indices = np.where(train_mask)[0]
        val_indices = np.where(val_mask)[0]
        test_indices = np.where(test_mask)[0]

        # Verification of mutual exclusivity
        set_tr = set(train_speakers)
        set_val = set(val_speakers)
        set_te = set(test_speakers)

        assert len(set_tr & set_val) == 0, f"Speaker overlap between train and val in fold {fold_idx}"
        assert len(set_tr & set_te) == 0, f"Speaker overlap between train and test in fold {fold_idx}"
        assert len(set_val & set_te) == 0, f"Speaker overlap between val and test in fold {fold_idx}"
        assert len(train_indices) > 0 and len(val_indices) > 0 and len(test_indices) > 0

        folds.append({
            "fold": fold_idx,
            "train_indices": train_indices,
            "val_indices": val_indices,
            "test_indices": test_indices,
            "train_speakers": train_speakers,
            "val_speakers": val_speakers,
            "test_speakers": test_speakers,
        })

    return folds


def create_cross_corpus_split(
    source_df: pd.DataFrame,
    target_df: pd.DataFrame,
    val_ratio: float = 0.20,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Generate cross-corpus train/val/test split.
    
    Source corpus is partitioned into disjoint source-train and source-val speakers.
    Target corpus serves 100% as target-test.
    Zero target samples or statistics enter training.
    """
    unique_source_speakers = sorted(source_df["speaker_global"].unique())
    rng = np.random.RandomState(random_state)
    shuffled_speakers = list(unique_source_speakers)
    rng.shuffle(shuffled_speakers)

    n_val_spk = max(1, int(round(len(unique_source_speakers) * val_ratio)))
    val_speakers = sorted(shuffled_speakers[:n_val_spk])
    train_speakers = sorted(shuffled_speakers[n_val_spk:])

    train_indices = np.where(source_df["speaker_global"].isin(train_speakers))[0]
    val_indices = np.where(source_df["speaker_global"].isin(val_speakers))[0]
    test_indices = np.arange(len(target_df))

    # Verify no overlap
    assert len(set(train_speakers) & set(val_speakers)) == 0
    assert len(set(source_df["speaker_global"].unique()) & set(target_df["speaker_global"].unique())) == 0

    return {
        "train_indices": train_indices,
        "val_indices": val_indices,
        "test_indices": test_indices,
        "train_speakers": train_speakers,
        "val_speakers": val_speakers,
        "test_speakers": sorted(target_df["speaker_global"].unique()),
    }
