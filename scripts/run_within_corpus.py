"""Run configured speaker-independent within-corpus experiments."""
import argparse
import json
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
from src.data.speaker_splitter import create_within_corpus_folds
from src.training.trainer_cnn_bilstm import CNNBiLSTMTrainer
from src.training.trainer_extra_trees import ExtraTreesTrainer


def plot_cm(y_true, y_pred, path: Path, title: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=range(6), normalize="true")
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=300)
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                xticklabels=LABELS_6, yticklabels=LABELS_6, ax=ax)
    ax.set(title=title, xlabel="Predicted emotion", ylabel="True emotion")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=300)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def run_experiments(branch: str = "both", max_folds: int | None = None) -> None:
    root = Path(__file__).resolve().parent.parent
    with (root / "configs/experiment_config.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    eval_cfg = cfg["evaluation"]["within_corpus"]
    et_cfg = cfg["models"]["extra_trees"]
    cnn_cfg = cfg["models"]["cnn_bilstm"]
    train_cfg = cnn_cfg["training"]
    features_path = root / "data/processed/acoustic_features_1676.csv.gz"
    specs_path = root / "data/processed/spectrograms.npz"
    if not features_path.is_file() or not specs_path.is_file():
        raise FileNotFoundError("Run scripts/inspect_datasets.py and scripts/extract_all_features.py first")

    df = pd.read_csv(features_path, low_memory=False)
    metadata = {"sample_id", "dataset", "speaker_global", "speaker_id", "gender",
                "language", "emotion", "label_id", "file_path"}
    feature_cols = [c for c in df.columns if c not in metadata]
    if len(feature_cols) != cfg["acoustic_features"]["expected_dimension"]:
        raise ValueError(f"Expected 1676 acoustic columns, got {len(feature_cols)}")

    out_dir = root / "results/within_corpus"
    ckpt_dir = root / "models/checkpoints"
    scaler_dir = root / "models/scalers"
    for directory in (out_dir, ckpt_dir, scaler_dir):
        directory.mkdir(parents=True, exist_ok=True)

    result_rows, prediction_rows, split_rows = [], [], []
    for corpus in ("RAVDESS", "EMOVO", "EMO_DB"):
        part = df[df.dataset == corpus].copy().reset_index(drop=True)
        if part.empty:
            raise ValueError(f"No cached samples for {corpus}")
        folds = create_within_corpus_folds(
            part, n_splits=eval_cfg["n_splits"],
            val_ratio=eval_cfg["validation_speaker_ratio"],
            random_state=cfg["project"]["random_seed"],
        )
        if max_folds is not None:
            folds = folds[:max_folds]
        print(f"\n{corpus}: {len(part)} retained samples, {part.speaker_global.nunique()} speakers, {len(folds)} folds")
        corpus_specs = None
        if branch in ("both", "cnn"):
            with np.load(specs_path) as archive:
                corpus_specs = np.stack([archive[sid] for sid in part.sample_id])
            expected = (cfg["spectrogram"]["n_mels"], 401)
            if corpus_specs.shape[1:] != expected:
                raise ValueError(f"{corpus}: expected spectrogram (*,{expected}), got {corpus_specs.shape}")

        y_all = part.label_id.to_numpy(dtype=np.int64)
        for fold in folds:
            fi = fold["fold"]
            tri, vai, tei = fold["train_indices"], fold["val_indices"], fold["test_indices"]
            speakers = {k: set(fold[f"{k}_speakers"]) for k in ("train", "val", "test")}
            if speakers["train"] & speakers["val"] or speakers["train"] & speakers["test"] or speakers["val"] & speakers["test"]:
                raise AssertionError(f"Speaker leakage in {corpus} fold {fi}")
            split_rows.append({"dataset": corpus, "fold": fi,
                               "train_speakers": ";".join(sorted(speakers["train"])),
                               "validation_speakers": ";".join(sorted(speakers["val"])),
                               "test_speakers": ";".join(sorted(speakers["test"])),
                               "n_train": len(tri), "n_validation": len(vai), "n_test": len(tei),
                               "split_seed": cfg["project"]["random_seed"]})
            test_ids = part.iloc[tei].sample_id.to_numpy()
            y_test = y_all[tei]

            if branch in ("both", "extra_trees"):
                # ET has no validation-based selection; after reserving speakers, it
                # may train on train+validation while the test speakers stay unseen.
                fit_idx = np.concatenate([tri, vai])
                et = ExtraTreesTrainer(**et_cfg).train_and_evaluate(
                    part.iloc[fit_idx][feature_cols].to_numpy(dtype=np.float32), y_all[fit_idx],
                    part.iloc[tei][feature_cols].to_numpy(dtype=np.float32), y_test,
                    feature_names=feature_cols,
                )
                m = et["metrics"]
                result_rows.append({"dataset": corpus, "model": "Extra_Trees", "fold": fi,
                                    "seed": et_cfg["random_state"], "n_test": len(tei),
                                    "test_speakers": ";".join(sorted(speakers["test"])),
                                    "accuracy": m["accuracy"], "uar": m["uar"], "macro_f1": m["f1_macro"],
                                    "macro_precision": m["precision_macro"], "macro_recall": m["recall_macro"]})
                prediction_rows.extend({"dataset": corpus, "model": "Extra_Trees", "fold": fi,
                                        "seed": et_cfg["random_state"], "sample_id": sid,
                                        "y_true": int(yt), "y_pred": int(yp)}
                                       for sid, yt, yp in zip(test_ids, y_test, et["y_pred"]))
                if fi == 0:
                    joblib.dump(et["model"], ckpt_dir / f"{corpus}_Extra_Trees_fold0.joblib")
                    joblib.dump(et["scaler"], scaler_dir / f"{corpus}_Extra_Trees_scaler_fold0.joblib")
                    (ckpt_dir / f"{corpus}_Extra_Trees_fold0.json").write_text(json.dumps({
                        "experiment": "within_corpus", "dataset": corpus, "fold": fi,
                        "seed": et_cfg["random_state"], "fit_samples": len(fit_idx),
                        "fit_speakers": sorted(speakers["train"] | speakers["val"]),
                        "feature_names": feature_cols,
                    }, indent=2), encoding="utf-8")

            if branch in ("both", "cnn"):
                for seed in eval_cfg["random_seeds"]:
                    cnn = CNNBiLSTMTrainer(
                        num_classes=cfg["taxonomy"]["num_classes"],
                        n_mels=cfg["spectrogram"]["n_mels"],
                        bilstm_hidden=cnn_cfg["lstm"]["hidden_dim"],
                        dense_dim=cnn_cfg["classifier"]["dense_dim"],
                        dropout=cnn_cfg["classifier"]["dropout"],
                        batch_size=train_cfg["batch_size"], lr=train_cfg["learning_rate"],
                        epochs=train_cfg["epochs"], patience=train_cfg["early_stopping_patience"],
                        device=None, random_seed=seed, conv_blocks=cnn_cfg["conv_blocks"],
                    ).train_and_evaluate(corpus_specs[tri], y_all[tri], corpus_specs[vai], y_all[vai],
                                         corpus_specs[tei], y_test)
                    m = cnn["metrics"]
                    result_rows.append({"dataset": corpus, "model": "CNN_BiLSTM", "fold": fi,
                                        "seed": seed, "n_test": len(tei),
                                        "test_speakers": ";".join(sorted(speakers["test"])),
                                        "accuracy": m["accuracy"], "uar": m["uar"], "macro_f1": m["f1_macro"],
                                        "macro_precision": m["precision_macro"], "macro_recall": m["recall_macro"],
                                        "best_val_loss": cnn["best_val_loss"],
                                        "epochs_run": len(cnn["history"]["val_loss"])})
                    prediction_rows.extend({"dataset": corpus, "model": "CNN_BiLSTM", "fold": fi,
                                            "seed": seed, "sample_id": sid,
                                            "y_true": int(yt), "y_pred": int(yp)}
                                           for sid, yt, yp in zip(test_ids, y_test, cnn["y_pred"]))
                    if fi == 0 and seed == eval_cfg["random_seeds"][0]:
                        torch.save(cnn["model"].state_dict(), ckpt_dir / f"{corpus}_CNN_BiLSTM_fold0.pt")
                        joblib.dump({"mean": cnn["norm_mean"], "std": cnn["norm_std"]},
                                    scaler_dir / f"{corpus}_CNN_BiLSTM_norm_fold0.joblib")
                        (ckpt_dir / f"{corpus}_CNN_BiLSTM_fold0.json").write_text(json.dumps({
                            "experiment": "within_corpus", "dataset": corpus, "fold": fi,
                            "seed": seed, "fit_samples": len(tri),
                            "train_speakers": sorted(speakers["train"]),
                            "validation_speakers": sorted(speakers["val"]),
                            "test_speakers": sorted(speakers["test"]),
                            "best_validation_loss": cnn["best_val_loss"],
                        }, indent=2), encoding="utf-8")
            print(f"  finished fold {fi + 1}/{len(folds)}")

    results = pd.DataFrame(result_rows)
    predictions = pd.DataFrame(prediction_rows)
    # Branch-restricted or fold-limited runs preserve the other model's outputs
    # and clearly report only rows actually completed in this invocation.
    results_path = out_dir / "within_corpus_results.csv"
    predictions_path = out_dir / "within_corpus_predictions.csv"
    if branch != "both" and results_path.exists():
        previous = pd.read_csv(results_path)
        previous = previous[previous.model != ("CNN_BiLSTM" if branch == "cnn" else "Extra_Trees")]
        results = pd.concat([previous, results], ignore_index=True)
    if branch != "both" and predictions_path.exists():
        previous = pd.read_csv(predictions_path)
        previous = previous[previous.model != ("CNN_BiLSTM" if branch == "cnn" else "Extra_Trees")]
        predictions = pd.concat([previous, predictions], ignore_index=True)
    results.to_csv(results_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    pd.DataFrame(split_rows).to_csv(out_dir / "within_corpus_splits.csv", index=False)
    summary = results.groupby(["dataset", "model"], as_index=False).agg(
        n_runs=("accuracy", "count"), accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
        uar_mean=("uar", "mean"), uar_sd=("uar", "std"), macro_f1_mean=("macro_f1", "mean"),
        macro_f1_sd=("macro_f1", "std"), macro_precision_mean=("macro_precision", "mean"),
        macro_recall_mean=("macro_recall", "mean"))
    summary.to_csv(out_dir / "within_corpus_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
    sns.barplot(data=summary, x="dataset", y="macro_f1_mean", hue="model", ax=ax)
    ax.set(title="Within-corpus macro-F1 (speaker-independent folds)",
           xlabel="Corpus", ylabel="Macro-F1", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(root / "results/figures/within_corpus_macro_f1.png", dpi=300)
    fig.savefig(root / "results/figures/within_corpus_macro_f1.pdf")
    plt.close(fig)
    for (corpus, model), group in predictions.groupby(["dataset", "model"]):
        plot_cm(group.y_true, group.y_pred, root / f"results/figures/cm_{corpus}_{model}",
                f"{corpus} — {model} speaker-independent")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", choices=["both", "extra_trees", "cnn"], default="both")
    parser.add_argument("--max-folds", type=int, default=None, help="Limit folds for a documented partial run")
    args = parser.parse_args()
    run_experiments(args.branch, args.max_folds)
