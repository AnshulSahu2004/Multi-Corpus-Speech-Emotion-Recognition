"""Speaker-cluster bootstrap intervals for held-out Extra Trees predictions."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, f1_score, recall_score


def metrics(y_true, y_pred):
    labels = list(range(6))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "uar": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
    }


def bootstrap_group(frame: pd.DataFrame, group_cols: list[str], B: int, confidence: float,
                    seed: int, experiment: str) -> list[dict]:
    rows = []
    rng = np.random.default_rng(seed)
    for key, group in frame.groupby(group_cols, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        clusters = [g for _, g in group.groupby("speaker_global", sort=True)]
        point = metrics(group.y_true.to_numpy(), group.y_pred.to_numpy())
        samples = {name: np.empty(B, dtype=float) for name in point}
        for b in range(B):
            draw = rng.integers(0, len(clusters), size=len(clusters))
            boot = pd.concat([clusters[i] for i in draw], ignore_index=True)
            scores = metrics(boot.y_true.to_numpy(), boot.y_pred.to_numpy())
            for name, value in scores.items():
                samples[name][b] = value
        tail = (1.0 - confidence) / 2.0
        group_values = dict(zip(group_cols, key))
        for name, estimate in point.items():
            rows.append({"experiment": experiment, **group_values, "metric": name,
                         "point_estimate": estimate,
                         "ci_low": float(np.quantile(samples[name], tail)),
                         "ci_high": float(np.quantile(samples[name], 1.0 - tail)),
                         "n_samples": len(group), "n_speakers": len(clusters),
                         "bootstrap_replicates": B, "confidence_level": confidence,
                         "resampling_unit": "speaker"})
    return rows


def main():
    root = Path(__file__).resolve().parent.parent
    cfg = yaml.safe_load((root / "configs/experiment_config.yaml").read_text(encoding="utf-8"))
    B, confidence = cfg["statistics"]["bootstrap_replicates"], cfg["statistics"]["confidence_level"]
    seed = cfg["project"]["random_seed"]
    manifest = pd.read_csv(root / "data/manifests/retained_samples_manifest.csv")
    speaker_map = manifest.set_index("sample_id").speaker_global
    all_rows = []

    within = pd.read_csv(root / "results/within_corpus/within_corpus_predictions.csv")
    within["speaker_global"] = within.sample_id.map(speaker_map)
    if within.speaker_global.isna().any():
        raise ValueError("Within-corpus predictions contain sample IDs missing from the retained manifest")
    all_rows.extend(bootstrap_group(within, ["dataset", "model"], B, confidence, seed, "within_corpus"))

    cross = pd.read_csv(root / "results/cross_corpus/cross_corpus_predictions.csv")
    cross["speaker_global"] = cross.sample_id.map(speaker_map)
    if cross.speaker_global.isna().any():
        raise ValueError("Cross-corpus predictions contain sample IDs missing from the retained manifest")
    all_rows.extend(bootstrap_group(cross, ["source", "target", "model"], B, confidence, seed, "cross_corpus"))

    out = root / "results/statistical_analysis"
    out.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(all_rows)
    result.to_csv(out / "speaker_bootstrap_confidence_intervals.csv", index=False)
    result.to_csv(root / "results/tables/speaker_bootstrap_confidence_intervals.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
