"""
Unified Audio Preprocessing Module.

Applies identical, reproducible preprocessing to all three datasets:
1. Load audio file.
2. Convert to mono channel.
3. Resample to 16,000 Hz.
4. Remove silence at start and end using a 30 dB threshold (librosa.effects.trim).
5. Remove waveform mean (reduce DC offset).
6. Apply pre-emphasis filtering: y[t] = x[t] - alpha * x[t-1] with alpha = 0.97.
7. Center-pad or center-crop symmetrically to exactly 4.0 seconds (64,000 samples).
8. Ensure output is float32 with shape (64000,) and sampling rate 16000.
"""

from pathlib import Path
from typing import Tuple, Union

import librosa
import numpy as np


def preprocess_waveform(
    y: np.ndarray,
    sr: int,
    target_sr: int = 16000,
    duration_seconds: float = 4.0,
    trim_top_db: float = 30.0,
    preemphasis_coef: float = 0.97,
) -> Tuple[np.ndarray, int]:
    """
    Unified preprocessing function applied to raw audio waveform.
    
    Args:
        y: Raw audio waveform array (mono or multi-channel).
        sr: Current sampling rate.
        target_sr: Target sampling rate (default: 16000).
        duration_seconds: Target duration in seconds (default: 4.0).
        trim_top_db: Silence trimming threshold in dB (default: 30.0).
        preemphasis_coef: Pre-emphasis coefficient (default: 0.97).
        
    Returns:
        Tuple of (preprocessed_waveform, target_sr).
        preprocessed_waveform shape is guaranteed to be (target_sr * duration_seconds,).
    """
    # 1. Convert to mono if multi-channel. Accept both common array layouts:
    # (channels, samples) and (samples, channels).
    y = np.asarray(y)
    if y.ndim > 2:
        raise ValueError(f"Audio must have one or two dimensions, got shape {y.shape}")
    if y.ndim == 2:
        if y.shape[0] <= 8 < y.shape[1]:
            y = np.mean(y, axis=0)
        elif y.shape[1] <= 8 < y.shape[0]:
            y = np.mean(y, axis=1)
        else:
            raise ValueError(f"Cannot identify channel axis in audio shape {y.shape}")
    y = y.astype(np.float32)
    if y.size == 0 or not np.isfinite(y).all():
        raise ValueError("Audio waveform must be non-empty and finite")

    # 2. Resample to target_sr if necessary
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    # 3. Remove silence at beginning and end using trim_top_db
    trimmed, _ = librosa.effects.trim(y, top_db=trim_top_db)
    if trimmed.size > 0:
        y = trimmed

    # 4. Remove waveform mean to reduce DC offset
    y = y - float(np.mean(y))

    # 5. Apply pre-emphasis filtering: y[t] = x[t] - preemphasis_coef * x[t-1]
    if preemphasis_coef > 0.0 and len(y) > 1:
        y = np.append(y[0], y[1:] - preemphasis_coef * y[:-1]).astype(np.float32)

    # 6. Center-pad or center-crop to target length
    target_length = int(target_sr * duration_seconds)
    current_length = y.shape[0]

    if current_length < target_length:
        pad_total = target_length - current_length
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        y = np.pad(y, (pad_left, pad_right), mode="constant", constant_values=0.0)
    elif current_length > target_length:
        crop_start = (current_length - target_length) // 2
        y = y[crop_start : crop_start + target_length]

    # Guarantee exact target shape and type
    y = np.ascontiguousarray(y, dtype=np.float32)
    assert y.shape == (target_length,), f"Preprocessed shape {y.shape} != ({target_length},)"
    return y, target_sr


def load_and_preprocess_audio(
    audio_path: Union[str, Path],
    target_sr: int = 16000,
    duration_seconds: float = 4.0,
    trim_top_db: float = 30.0,
    preemphasis_coef: float = 0.97,
) -> Tuple[np.ndarray, int]:
    """
    Load an audio file from disk and execute the unified preprocessing pipeline.
    """
    path_obj = Path(audio_path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Audio file not found: {path_obj}")

    # Load audio natively with librosa
    y, sr = librosa.load(str(path_obj), sr=None, mono=True)
    if y.size == 0 or not np.isfinite(y).all():
        raise ValueError(f"Empty or non-finite audio file: {path_obj}")

    return preprocess_waveform(
        y=y,
        sr=sr,
        target_sr=target_sr,
        duration_seconds=duration_seconds,
        trim_top_db=trim_top_db,
        preemphasis_coef=preemphasis_coef,
    )
