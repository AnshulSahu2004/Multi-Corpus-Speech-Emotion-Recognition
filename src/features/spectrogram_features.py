"""
Log-Mel Spectrogram Feature Extraction Module (Branch B).

Extracts 64-band Log-Mel spectrograms from preprocessed 16 kHz audio:
- 64 Mel frequency bins
- Frame length: 400 samples (25 ms)
- Hop length: 160 samples (10 ms)
- 4 seconds at 16 kHz = 64,000 samples
- Power spectrogram converted to dB relative to maximum (ref=np.max)
- Consistent output shape: (64, 401)
"""

from typing import Optional
import librosa
import numpy as np


def extract_logmel_spectrogram(
    y: np.ndarray,
    sr: int = 16000,
    n_mels: int = 64,
    frame_length: int = 400,
    hop_length: int = 160,
    n_fft: int = 512,
    power: float = 2.0,
    fmin: float = 0.0,
    fmax: Optional[float] = 8000.0,
) -> np.ndarray:
    """
    Extract Log-Mel spectrogram from preprocessed 16 kHz audio.
    
    Returns:
        float32 array of shape (n_mels, time_frames).
    """
    melspec = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        win_length=frame_length,
        hop_length=hop_length,
        power=power,
        fmin=fmin,
        fmax=fmax,
        center=True,
    )
    # Convert to dB relative to max
    log_mel = librosa.power_to_db(melspec, ref=np.max)
    log_mel = np.ascontiguousarray(log_mel, dtype=np.float32)

    # Standardize non-finite values if any
    log_mel = np.nan_to_num(log_mel, nan=-80.0, posinf=0.0, neginf=-80.0)
    return log_mel
