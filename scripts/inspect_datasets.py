"""
Automated Dataset Inspection and Statistics Generation Script.

Scans all three datasets (RAVDESS, EMOVO, EMO-DB), parses filenames,
verifies audio loadability and integrity, calculates duration statistics,
and generates the mandatory summary tables and plots in results/dataset_statistics/.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import soundfile as sf
import yaml

from src.data.dataset_loader import load_all_corpora, parse_ravdess_file
from src.data.label_mapping import LABELS_6


def run_inspection(
    output_dir: Path = Path("results/dataset_statistics"),
    figures_dir: Path = Path("results/figures"),
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    config_path = Path(__file__).resolve().parent.parent / "configs" / "experiment_config.yaml"
    with config_path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    dataset_paths = {
        "ravdess_dir": config["datasets"]["ravdess"]["raw_path"],
        "emovo_dir": config["datasets"]["emovo"]["raw_path"],
        "emodb_dir": config["datasets"]["emodb"]["raw_path"],
    }

    print("Loading all corpora metadata from configured paths...")
    all_df, retained_df = load_all_corpora(**dataset_paths)

    # Audit the complete RAVDESS audio archive, including songs. Speech files
    # remain the only retained RAVDESS inputs; songs are explicit exclusions.
    song_root = Path(config["datasets"]["ravdess"]["song_path"])
    song_files = sorted(p for p in song_root.rglob("*") if p.is_file() and p.suffix.lower() == ".wav")
    song_records = [parse_ravdess_file(p) for p in song_files]
    song_records = [r for r in song_records if r is not None]
    for idx, record in enumerate(song_records, 1):
        record["sample_id"] = f"RAVDESS_SONG_{idx:04d}"
    if song_records:
        song_df = pd.DataFrame(song_records, columns=all_df.columns)
        all_df = pd.concat([all_df, song_df], ignore_index=True)

    # Save complete manifests
    manifest_dir = Path("data/manifests")
    manifest_dir.mkdir(parents=True, exist_ok=True)
    all_df.to_csv(manifest_dir / "all_samples_manifest.csv", index=False)
    retained_df.to_csv(manifest_dir / "retained_samples_manifest.csv", index=False)
    print(f"Total raw audio files discovered: {len(all_df)}")
    print(f"Total retained audio files: {len(retained_df)}")

    # 1. Check audio file integrity and duration statistics
    durations = []
    sample_rates = []
    channels = []
    is_readable = []

    print("Auditing physical audio properties across all samples...")
    for idx, row in all_df.iterrows():
        fpath = Path(row["file_path"])
        try:
            info = sf.info(fpath)
            durations.append(info.duration)
            sample_rates.append(info.samplerate)
            channels.append(info.channels)
            is_readable.append(True)
        except Exception:
            durations.append(np.nan)
            sample_rates.append(np.nan)
            channels.append(np.nan)
            is_readable.append(False)

    all_df["duration_sec"] = durations
    all_df["sample_rate"] = sample_rates
    all_df["channels"] = channels
    all_df["is_readable"] = is_readable

    # 2. Excluded samples
    excluded_df = all_df[~all_df["is_retained"]].copy()
    excluded_df.to_csv(output_dir / "excluded_samples.csv", index=False)
    print(f"Excluded samples saved to {output_dir / 'excluded_samples.csv'}")

    # 3. Dataset Summary
    summary_rows = []
    for dname in ["RAVDESS", "EMOVO", "EMO_DB"]:
        subset = all_df[all_df["dataset"] == dname]
        ret_sub = subset[subset["is_retained"]]
        exc_sub = subset[~subset["is_retained"]]
        dur_valid = subset["duration_sec"].dropna()

        summary_rows.append({
            "dataset": dname,
            "original_file_count": len(subset),
            "successfully_loaded": int(subset["is_readable"].sum()),
            "corrupted_files": int((~subset["is_readable"]).sum()),
            "excluded_samples": len(exc_sub),
            "retained_samples": len(ret_sub),
            "num_speakers": subset["speaker_global"].nunique(),
            "sample_rates": str(sorted(subset["sample_rate"].dropna().unique().astype(int).tolist())),
            "channels": str(sorted(subset["channels"].dropna().unique().astype(int).tolist())),
            "duration_min_sec": round(float(dur_valid.min()), 2),
            "duration_max_sec": round(float(dur_valid.max()), 2),
            "duration_mean_sec": round(float(dur_valid.mean()), 2),
            "duration_median_sec": round(float(dur_valid.median()), 2),
            "duration_std_sec": round(float(dur_valid.std()), 2),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / "dataset_summary.csv", index=False)
    print("Dataset Summary:")
    print(summary_df.to_string(index=False))

    # 4. Emotion Distribution
    emotion_dist = []
    for dname in ["RAVDESS", "EMOVO", "EMO_DB"]:
        sub = retained_df[retained_df["dataset"] == dname]
        counts = sub["emotion_mapped"].value_counts().to_dict()
        row = {"dataset": dname, "total_retained": len(sub)}
        for emo in LABELS_6:
            row[emo] = counts.get(emo, 0)
        emotion_dist.append(row)

    # Add total row
    tot_counts = retained_df["emotion_mapped"].value_counts().to_dict()
    tot_row = {"dataset": "ALL_CORPORA", "total_retained": len(retained_df)}
    for emo in LABELS_6:
        tot_row[emo] = tot_counts.get(emo, 0)
    emotion_dist.append(tot_row)

    emotion_df = pd.DataFrame(emotion_dist)
    emotion_df.to_csv(output_dir / "emotion_distribution.csv", index=False)
    print("\nEmotion Distribution:")
    print(emotion_df.to_string(index=False))

    # 5. Speaker Distribution
    speaker_rows = []
    for (dname, spk), group in retained_df.groupby(["dataset", "speaker_global"]):
        gender = group["gender"].iloc[0]
        cnts = group["emotion_mapped"].value_counts().to_dict()
        s_row = {
            "dataset": dname,
            "speaker_global": spk,
            "gender": gender,
            "total_samples": len(group),
        }
        for emo in LABELS_6:
            s_row[emo] = cnts.get(emo, 0)
        speaker_rows.append(s_row)

    speaker_df = pd.DataFrame(speaker_rows)
    speaker_df.to_csv(output_dir / "speaker_distribution.csv", index=False)

    # 6. Generate Emotion Distribution Plot
    plt.figure(figsize=(10, 5), dpi=300)
    plot_df = retained_df.copy()
    plot_df["emotion_mapped"] = pd.Categorical(plot_df["emotion_mapped"], categories=LABELS_6)
    palette = sns.color_palette("muted", n_colors=3)
    ax = sns.countplot(
        data=plot_df,
        x="emotion_mapped",
        hue="dataset",
        palette=palette,
    )
    plt.title("Sample Distribution Across Harmonized Six-Class Taxonomy", fontsize=12, fontweight="bold")
    plt.xlabel("Emotion Class", fontsize=10)
    plt.ylabel("Number of Utterances", fontsize=10)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.legend(title="Corpus")
    plt.tight_layout()
    plt.savefig(output_dir / "emotion_distribution.png")
    plt.savefig(figures_dir / "fig1_dataset_emotion_distribution.png")
    plt.savefig(figures_dir / "fig1_dataset_emotion_distribution.pdf")
    plt.close()

    # Also save one distribution plot per corpus as requested.
    for dname in ["RAVDESS", "EMOVO", "EMO_DB"]:
        sub = retained_df[retained_df["dataset"] == dname]
        counts = sub["emotion_mapped"].value_counts().reindex(LABELS_6, fill_value=0)
        fig, ax = plt.subplots(figsize=(7, 4), dpi=300)
        sns.barplot(x=counts.index, y=counts.values, color="#4c72b0", ax=ax)
        ax.set(title=f"{dname} emotion distribution", xlabel="Emotion class", ylabel="Utterances")
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        fig.tight_layout()
        fig.savefig(output_dir / f"emotion_distribution_{dname}.png", dpi=300)
        fig.savefig(figures_dir / f"emotion_distribution_{dname}.pdf")
        plt.close(fig)

    print(f"Saved distribution plots to {figures_dir / 'fig1_dataset_emotion_distribution.png'}")


if __name__ == "__main__":
    run_inspection()
