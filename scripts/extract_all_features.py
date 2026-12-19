"""
Extract and Cache Acoustic Features and Log-Mel Spectrograms for All Retained Samples.

Uses ProcessPoolExecutor to extract:
1. Unified 64,000-sample preprocessed waveforms.
2. 1,676-dimensional acoustic feature vectors.
3. 64x401 Log-Mel spectrogram arrays.
Saves to data/processed/.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Tuple

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from tqdm import tqdm
import yaml

from src.data.audio_preprocessing import load_and_preprocess_audio
from src.features.acoustic_features import extract_1676_acoustic_features
from src.features.spectrogram_features import extract_logmel_spectrogram


def process_single_audio(row_dict: Dict[str, Any]) -> Dict[str, Any]:
    sample_id = row_dict["sample_id"]
    file_path = row_dict["file_path"]

    audio_cfg = row_dict["_audio_cfg"]
    feature_cfg = row_dict["_feature_cfg"]
    mel_cfg = row_dict["_mel_cfg"]
    y, sr = load_and_preprocess_audio(
        audio_path=file_path,
        target_sr=audio_cfg["sample_rate"],
        duration_seconds=audio_cfg["duration_seconds"],
        trim_top_db=audio_cfg["trim_top_db"],
        preemphasis_coef=audio_cfg["preemphasis"],
    )
    acoustic_dict = extract_1676_acoustic_features(
        y,
        sr=sr,
        n_mfcc=feature_cfg["n_mfcc"],
        n_mels=feature_cfg["n_mels"],
        frame_length=feature_cfg["frame_length"],
        hop_length=feature_cfg["hop_length"],
        n_fft=feature_cfg["n_fft"],
        roll_percent=feature_cfg["roll_percent"],
        spectral_contrast_bands=feature_cfg["spectral_contrast_bands"],
        spectral_contrast_fmin=feature_cfg["spectral_contrast_fmin"],
    )
    spectrogram = extract_logmel_spectrogram(
        y,
        sr=sr,
        n_mels=mel_cfg["n_mels"],
        frame_length=mel_cfg["frame_length"],
        hop_length=mel_cfg["hop_length"],
        n_fft=mel_cfg["n_fft"],
        power=mel_cfg["power"],
        fmin=mel_cfg["fmin"],
        fmax=mel_cfg["fmax"],
    )

    return {
        "sample_id": sample_id,
        "acoustic_features": acoustic_dict,
        "spectrogram": spectrogram,
        "waveform": y,
    }


def main():
    config_path = Path(__file__).resolve().parent.parent / "configs" / "experiment_config.yaml"
    with config_path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    manifest_path = Path("data/manifests/retained_samples_manifest.csv")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}. Run scripts/inspect_datasets.py first.")

    df = pd.read_csv(manifest_path)
    print(f"Total retained samples to extract: {len(df)}")

    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = df.to_dict(orient="records")
    for row in rows:
        row["_audio_cfg"] = config["audio"]
        row["_feature_cfg"] = config["acoustic_features"]
        row["_mel_cfg"] = config["spectrogram"]
    num_workers = min(os.cpu_count() or 4, 8)
    print(f"Extracting features using {num_workers} parallel workers...")

    results_dict = {}
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(process_single_audio, row): row["sample_id"] for row in rows}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Extracting features"):
            res = future.result()
            results_dict[res["sample_id"]] = res

    print("Assembling structured feature matrices...")
    # Re-order according to manifest
    ordered_results = [results_dict[row["sample_id"]] for row in rows]

    # 1. Feature DataFrame
    feat_rows = []
    spectrogram_dict = {}
    waveform_dict = {}

    for row, res in zip(rows, ordered_results):
        meta_feats = {
            "sample_id": row["sample_id"],
            "dataset": row["dataset"],
            "speaker_global": row["speaker_global"],
            "speaker_id": row["speaker_id"],
            "gender": row["gender"],
            "language": row["language"],
            "emotion": row["emotion_mapped"],
            "label_id": int(row["label_id"]),
            "file_path": row["file_path"],
        }
        meta_feats.update(res["acoustic_features"])
        feat_rows.append(meta_feats)

        spectrogram_dict[row["sample_id"]] = res["spectrogram"]
        waveform_dict[row["sample_id"]] = res["waveform"]

    features_df = pd.DataFrame(feat_rows)
    csv_path = out_dir / "acoustic_features_1676.csv.gz"
    features_df.to_csv(csv_path, index=False, compression="gzip")
    print(f"Saved acoustic features DataFrame to {csv_path} with shape {features_df.shape}")

    # 2. Spectrograms npz
    spec_path = out_dir / "spectrograms.npz"
    np.savez_compressed(spec_path, **spectrogram_dict)
    print(f"Saved {len(spectrogram_dict)} spectrograms to {spec_path}")

    # 3. Waveforms npz
    wave_path = out_dir / "preprocessed_waveforms.npz"
    np.savez_compressed(wave_path, **waveform_dict)
    print(f"Saved {len(waveform_dict)} preprocessed waveforms to {wave_path}")


if __name__ == "__main__":
    main()
