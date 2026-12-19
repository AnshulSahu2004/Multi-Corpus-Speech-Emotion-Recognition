"""
Handcrafted Acoustic Feature Extraction Module (Branch A).

Extracts 1,676 acoustic features from preprocessed 16 kHz audio:
- RMS energy (1 x 8 = 8)
- Zero-crossing rate (1 x 8 = 8)
- Spectral centroid (1 x 8 = 8)
- Spectral bandwidth (1 x 8 = 8)
- Spectral rolloff (1 x 8 = 8)
- Spectral flatness (1 x 8 = 8)
- Spectral contrast (7 x 8 = 56)
- MFCC (40 x 8 = 320)
- Delta MFCC (40 x 8 = 320)
- Delta-Delta MFCC (40 x 8 = 320)
- Log-Mel descriptors (64 x 8 = 512)
- Chroma STFT (12 x 8 = 96)
Subtotal statistical features: 209 series x 8 statistics = 1,672
Plus 4 global audio descriptors:
- audio_duration_sec
- audio_energy
- audio_peak
- audio_mean_abs
Total: Exactly 1,676 features.
"""

from typing import Dict, List, Tuple
import librosa
import numpy as np
from scipy.stats import kurtosis, skew


def compute_safe_stats(matrix: np.ndarray, prefix: str) -> Dict[str, float]:
    """
    Compute 8 aggregation statistics for each row in matrix:
    mean, std, min, max, median, iqr, skew, kurtosis.
    """
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    stats: Dict[str, float] = {}
    n_rows = arr.shape[0]

    for i in range(n_rows):
        x = arr[i]
        # Filter non-finite numbers if any
        x_clean = x[np.isfinite(x)]
        if x_clean.size == 0:
            x_clean = np.array([0.0])

        q75, q25 = np.percentile(x_clean, [75, 25])
        mean_val = float(np.mean(x_clean))
        std_val = float(np.std(x_clean))
        min_val = float(np.min(x_clean))
        max_val = float(np.max(x_clean))
        median_val = float(np.median(x_clean))
        iqr_val = float(q75 - q25)
        if std_val <= 1e-12:
            skew_val, kurt_val = 0.0, 0.0
        else:
            skew_val = float(skew(x_clean, bias=False)) if x_clean.size > 2 else 0.0
            kurt_val = float(kurtosis(x_clean, bias=False)) if x_clean.size > 3 else 0.0

        if not np.isfinite(skew_val):
            skew_val = 0.0
        if not np.isfinite(kurt_val):
            kurt_val = 0.0

        tag = f"{prefix}_{i:02d}"
        stats[f"{tag}_mean"] = mean_val
        stats[f"{tag}_std"] = std_val
        stats[f"{tag}_min"] = min_val
        stats[f"{tag}_max"] = max_val
        stats[f"{tag}_median"] = median_val
        stats[f"{tag}_iqr"] = iqr_val
        stats[f"{tag}_skew"] = skew_val
        stats[f"{tag}_kurtosis"] = kurt_val

    return stats


def extract_1676_acoustic_features(
    y: np.ndarray,
    sr: int = 16000,
    n_mfcc: int = 40,
    n_mels: int = 64,
    frame_length: int = 400,
    hop_length: int = 160,
    n_fft: int = 512,
    roll_percent: float = 0.85,
    spectral_contrast_bands: int = 6,
    spectral_contrast_fmin: float = 200.0,
) -> Dict[str, float]:
    """
    Extract the exact 1,676-dimensional acoustic feature dictionary.
    Order is guaranteed to be deterministic.
    """
    features: Dict[str, float] = {}

    # 1. Temporal & Spectral Descriptors
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)
    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=frame_length, hop_length=hop_length)
    centroid = librosa.feature.spectral_centroid(
        y=y, sr=sr, n_fft=n_fft, win_length=frame_length, hop_length=hop_length
    )
    bandwidth = librosa.feature.spectral_bandwidth(
        y=y, sr=sr, n_fft=n_fft, win_length=frame_length, hop_length=hop_length
    )
    rolloff = librosa.feature.spectral_rolloff(
        y=y, sr=sr, n_fft=n_fft, win_length=frame_length, hop_length=hop_length,
        roll_percent=roll_percent,
    )
    flatness = librosa.feature.spectral_flatness(
        y=y, n_fft=n_fft, win_length=frame_length, hop_length=hop_length
    )
    contrast = librosa.feature.spectral_contrast(
        y=y, sr=sr, n_fft=n_fft, win_length=frame_length, hop_length=hop_length,
        n_bands=spectral_contrast_bands, fmin=spectral_contrast_fmin,
    )

    # 2. Cepstral Descriptors (MFCC, Deltas, Delta-Deltas)
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, win_length=frame_length, hop_length=hop_length
    )
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    # 3. Time-Frequency & Pitch Descriptors
    melspec = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length, power=2.0
    )
    log_mel = librosa.power_to_db(melspec, ref=np.max)
    chroma = librosa.feature.chroma_stft(
        y=y, sr=sr, n_fft=n_fft, win_length=frame_length, hop_length=hop_length
    )

    # Ordered feature series list
    series_groups = [
        ("rms", rms),            # 1 row -> 8 stats
        ("zcr", zcr),            # 1 row -> 8 stats
        ("centroid", centroid),  # 1 row -> 8 stats
        ("bandwidth", bandwidth),# 1 row -> 8 stats
        ("rolloff", rolloff),    # 1 row -> 8 stats
        ("flatness", flatness),  # 1 row -> 8 stats
        ("contrast", contrast),  # 7 rows -> 56 stats
        ("mfcc", mfcc),          # 40 rows -> 320 stats
        ("delta", delta),        # 40 rows -> 320 stats
        ("delta2", delta2),      # 40 rows -> 320 stats
        ("logmel", log_mel),     # 64 rows -> 512 stats
        ("chroma", chroma),      # 12 rows -> 96 stats
    ]

    for prefix, mat in series_groups:
        features.update(compute_safe_stats(mat, prefix))

    # 4. Waveform-level descriptors
    duration = float(len(y) / sr)
    energy = float(np.mean(y ** 2))
    peak = float(np.max(np.abs(y)))
    mean_abs = float(np.mean(np.abs(y)))

    features["audio_duration_sec"] = duration
    features["audio_energy"] = energy
    features["audio_peak"] = peak
    features["audio_mean_abs"] = mean_abs

    assert len(features) == 1676, f"Feature dimension mismatch: expected 1676, got {len(features)}"
    return features


def get_feature_names(
    n_mfcc: int = 40,
    n_mels: int = 64,
) -> List[str]:
    """Return the ordered list of 1,676 feature column names."""
    stats = ("mean", "std", "min", "max", "median", "iqr", "skew", "kurtosis")
    groups = (("rms", 1), ("zcr", 1), ("centroid", 1), ("bandwidth", 1),
              ("rolloff", 1), ("flatness", 1), ("contrast", 7), ("mfcc", n_mfcc),
              ("delta", n_mfcc), ("delta2", n_mfcc), ("logmel", n_mels), ("chroma", 12))
    names = [f"{prefix}_{index:02d}_{stat}" for prefix, count in groups
             for index in range(count) for stat in stats]
    names.extend(("audio_duration_sec", "audio_energy", "audio_peak", "audio_mean_abs"))
    if len(names) != 1676:
        raise ValueError(f"Feature name dimension mismatch: {len(names)}")
    return names
