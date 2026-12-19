"""Run source-only cross-corpus evaluations in all configured directions."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import yaml
from sklearn.metrics import confusion_matrix

from src.data.label_mapping import LABELS_6
from src.data.speaker_splitter import create_cross_corpus_split
from src.training.trainer_cnn_bilstm import CNNBiLSTMTrainer
from src.training.trainer_extra_trees import ExtraTreesTrainer


def plot_cm(y_true, y_pred, out: Path, title: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=range(6), normalize="true")
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=300)
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                xticklabels=LABELS_6, yticklabels=LABELS_6, ax=ax)
    ax.set(title=title, xlabel="Predicted emotion", ylabel="True emotion")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


def run(branch: str = "both") -> None:
    root = Path(__file__).resolve().parent.parent
    with (root / "configs/experiment_config.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    df = pd.read_csv(root / "data/processed/acoustic_features_1676.csv.gz", low_memory=False)
    meta = {"sample_id", "dataset", "speaker_global", "speaker_id", "gender", "language", "emotion", "label_id", "file_path"}
    feature_cols = [c for c in df.columns if c not in meta]
    if len(feature_cols) != cfg["acoustic_features"]["expected_dimension"]:
        raise ValueError(f"Expected 1676 features, found {len(feature_cols)}")
    spec_path = root / "data/processed/spectrograms.npz"
    pairs = cfg["evaluation"]["cross_corpus"]["pairs"]
    cross_cfg = cfg["evaluation"]["cross_corpus"]
    et_cfg, cnn_cfg = cfg["models"]["extra_trees"], cfg["models"]["cnn_bilstm"]
    train_cfg = cnn_cfg["training"]
    out_dir = root / "results/cross_corpus"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, preds, split_rows = [], [], []

    spec_archive = np.load(spec_path) if branch in ("cnn", "both") else None
    try:
        for source, target in pairs:
            source_df = df[df.dataset == source].reset_index(drop=True)
            target_df = df[df.dataset == target].reset_index(drop=True)
            split = create_cross_corpus_split(
                source_df, target_df, val_ratio=cross_cfg["val_ratio"],
                random_state=cfg["project"]["random_seed"],
            )
            src_train = set(source_df.iloc[split["train_indices"]].speaker_global)
            src_val = set(source_df.iloc[split["val_indices"]].speaker_global)
            tgt_speakers = set(target_df.speaker_global)
            if src_train & src_val or src_train & tgt_speakers or src_val & tgt_speakers:
                raise AssertionError(f"Speaker/corpus leakage for {source}->{target}")
            split_rows.append({"source": source, "target": target,
                               "source_train_speakers": ";".join(sorted(src_train)),
                               "source_validation_speakers": ";".join(sorted(src_val)),
                               "target_speakers": ";".join(sorted(tgt_speakers)),
                               "n_source_train": len(split["train_indices"]),
                               "n_source_validation": len(split["val_indices"]),
                               "n_target_test": len(split["test_indices"]),
                               "split_seed": cfg["project"]["random_seed"]})
            y_train = source_df.label_id.to_numpy(dtype=np.int64)
            y_target = target_df.label_id.to_numpy(dtype=np.int64)
            train_idx, val_idx = split["train_indices"], split["val_indices"]
            fit_idx = np.concatenate([train_idx, val_idx])
            prefix = f"{source}_to_{target}"
            print(f"\n{prefix}: source train={len(train_idx)}, source validation={len(val_idx)}, target test={len(target_df)}")

            if branch in ("both", "extra_trees"):
                et = ExtraTreesTrainer(**et_cfg).train_and_evaluate(
                    source_df.iloc[fit_idx][feature_cols].to_numpy(dtype=np.float32), y_train[fit_idx],
                    target_df[feature_cols].to_numpy(dtype=np.float32), y_target,
                    feature_names=feature_cols,
                )
                m = et["metrics"]
                rows.append({"source": source, "target": target, "model": "Extra_Trees",
                             "seed": et_cfg["random_state"], "n_train": len(fit_idx), "n_target": len(target_df),
                             "accuracy": m["accuracy"], "uar": m["uar"], "macro_f1": m["f1_macro"],
                             "macro_precision": m["precision_macro"], "macro_recall": m["recall_macro"]})
                preds.extend({"source": source, "target": target, "model": "Extra_Trees", "seed": et_cfg["random_state"], "sample_id": sid,
                              "y_true": int(yt), "y_pred": int(yp)}
                             for sid, yt, yp in zip(target_df.sample_id, y_target, et["y_pred"]))
                joblib.dump(et["model"], root / "models/checkpoints" / f"{prefix}_Extra_Trees.joblib")
                joblib.dump(et["scaler"], root / "models/scalers" / f"{prefix}_Extra_Trees.joblib")

            if branch in ("both", "cnn"):
                source_specs = np.stack([spec_archive[sid] for sid in source_df.sample_id])
                target_specs = np.stack([spec_archive[sid] for sid in target_df.sample_id])
                if source_specs.shape[1:] != target_specs.shape[1:]:
                    raise ValueError(f"Input shape mismatch for {prefix}")
                # Target arrays are used only after source-only fitting and
                # source-validation checkpoint selection.
                for seed in cfg["evaluation"]["within_corpus"]["random_seeds"]:
                    cnn = CNNBiLSTMTrainer(
                        num_classes=cfg["taxonomy"]["num_classes"], n_mels=cfg["spectrogram"]["n_mels"],
                        bilstm_hidden=cnn_cfg["lstm"]["hidden_dim"], dense_dim=cnn_cfg["classifier"]["dense_dim"],
                        dropout=cnn_cfg["classifier"]["dropout"], batch_size=train_cfg["batch_size"],
                        lr=train_cfg["learning_rate"], epochs=train_cfg["epochs"],
                        patience=train_cfg["early_stopping_patience"], random_seed=seed,
                        conv_blocks=cnn_cfg["conv_blocks"],
                    ).train_and_evaluate(source_specs[train_idx], y_train[train_idx], source_specs[val_idx], y_train[val_idx],
                                         target_specs, y_target)
                    m = cnn["metrics"]
                    rows.append({"source": source, "target": target, "model": "CNN_BiLSTM", "seed": seed,
                                 "n_train": len(train_idx), "n_target": len(target_df),
                                 "accuracy": m["accuracy"], "uar": m["uar"], "macro_f1": m["f1_macro"],
                                 "macro_precision": m["precision_macro"], "macro_recall": m["recall_macro"],
                                 "best_val_loss": cnn["best_val_loss"], "epochs_run": len(cnn["history"]["val_loss"])})
                    preds.extend({"source": source, "target": target, "model": "CNN_BiLSTM", "seed": seed,
                                  "sample_id": sid, "y_true": int(yt), "y_pred": int(yp)}
                                 for sid, yt, yp in zip(target_df.sample_id, y_target, cnn["y_pred"]))
                    checkpoint = root / "models/checkpoints" / f"{prefix}_CNN_BiLSTM_seed{seed}.pt"
                    torch.save(cnn["model"].state_dict(), checkpoint)
                    joblib.dump({"mean": cnn["norm_mean"], "std": cnn["norm_std"]},
                                root / "models/scalers" / f"{prefix}_CNN_BiLSTM_seed{seed}_norm.joblib")

            print("  source-only training and target evaluation complete")
    finally:
        if spec_archive is not None:
            spec_archive.close()

    result_df, pred_df = pd.DataFrame(rows), pd.DataFrame(preds)
    results_path = out_dir / "cross_corpus_results.csv"
    predictions_path = out_dir / "cross_corpus_predictions.csv"
    if branch != "both" and results_path.exists():
        previous = pd.read_csv(results_path)
        current_model = "CNN_BiLSTM" if branch == "cnn" else "Extra_Trees"
        result_df = pd.concat([previous[previous.model != current_model], result_df], ignore_index=True)
    if branch != "both" and predictions_path.exists():
        previous = pd.read_csv(predictions_path)
        current_model = "CNN_BiLSTM" if branch == "cnn" else "Extra_Trees"
        pred_df = pd.concat([previous[previous.model != current_model], pred_df], ignore_index=True)
    result_df.to_csv(results_path, index=False)
    pred_df.to_csv(predictions_path, index=False)
    pd.DataFrame(split_rows).to_csv(out_dir / "cross_corpus_splits.csv", index=False)
    for (source, target, model, seed), group in pred_df.groupby(["source", "target", "model", "seed"]):
        plot_cm(group.y_true, group.y_pred, root / f"results/figures/cm_{source}_to_{target}_{model}_seed{seed}",
                f"{source} → {target} — {model}, seed {seed}")
    for model, group in result_df.groupby("model"):
        averaged = group.groupby(["source", "target"], as_index=False).macro_f1.mean()
        table = averaged.pivot(index="source", columns="target", values="macro_f1")
        fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
        sns.heatmap(table, annot=True, fmt=".3f", cmap="mako", vmin=0, vmax=1, ax=ax)
        ax.set(title=f"Cross-corpus macro-F1 — {model}", xlabel="Target corpus", ylabel="Source corpus")
        fig.tight_layout()
        fig.savefig(root / f"results/figures/cross_corpus_macro_f1_{model}.png", dpi=300)
        fig.savefig(root / f"results/figures/cross_corpus_macro_f1_{model}.pdf")
        plt.close(fig)
    print(result_df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", choices=["both", "extra_trees", "cnn"], default="both")
    run(parser.parse_args().branch)
