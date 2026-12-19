"""Perturb held-out waveforms and compare SHAP/LIME attribution stability."""
import sys
import json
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

from src.data.speaker_splitter import create_within_corpus_folds
from src.explainability.lime_explainer import explain_instance, make_lime_explainer
from src.explainability.shap_explainer import explain_tree_model
from src.explainability.gradcam_explainer import gradcam
from src.features.acoustic_features import extract_1676_acoustic_features
from src.features.spectrogram_features import extract_logmel_spectrogram
from src.models.cnn_bilstm import CNNBiLSTMAttention
from src.reliability.perturbations import add_white_noise_snr, gain_change, time_shift
from src.reliability.stability import compare_ranked_attributions, compare_saliency_maps


def run() -> None:
    root = Path(__file__).resolve().parent.parent
    cfg = yaml.safe_load((root / "configs/experiment_config.yaml").read_text(encoding="utf-8"))
    df = pd.read_csv(root / "data/processed/acoustic_features_1676.csv.gz", low_memory=False)
    meta = {"sample_id", "dataset", "speaker_global", "speaker_id", "gender", "language", "emotion", "label_id", "file_path"}
    names = [c for c in df.columns if c not in meta]
    out_dir = root / "results/stability"
    out_dir.mkdir(parents=True, exist_ok=True)
    wave_archive = np.load(root / "data/processed/preprocessed_waveforms.npz")
    lime_cfg = cfg["explainability"]["lime"]
    top_ks = cfg["stability"]["top_k_values"]
    max_samples = cfg["stability"]["sample_size_per_corpus"]
    records = []
    gradcam_records = []
    try:
        for corpus in ("RAVDESS", "EMOVO", "EMO_DB"):
            part = df[df.dataset == corpus].reset_index(drop=True)
            fold = create_within_corpus_folds(part, cfg["evaluation"]["within_corpus"]["n_splits"],
                                               cfg["evaluation"]["within_corpus"]["validation_speaker_ratio"],
                                               cfg["project"]["random_seed"])[0]
            fit_idx = np.concatenate([fold["train_indices"], fold["val_indices"]])
            test_idx = fold["test_indices"]
            fit = part.iloc[fit_idx][names].to_numpy(dtype=np.float32)
            X_test = part.iloc[test_idx][names].to_numpy(dtype=np.float32)
            ids = part.iloc[test_idx].sample_id.to_numpy()
            rng = np.random.default_rng(42)
            chosen = np.sort(rng.choice(len(ids), size=min(max_samples, len(ids)), replace=False))
            model = joblib.load(root / "models/checkpoints" / f"{corpus}_Extra_Trees_fold0.joblib")
            scaler = joblib.load(root / "models/scalers" / f"{corpus}_Extra_Trees_scaler_fold0.joblib")
            fit_s = scaler.transform(fit)
            test_s = scaler.transform(X_test)
            predict_scaled = model.predict_proba
            lime = make_lime_explainer(fit_s, names, cfg["taxonomy"]["classes"], lime_cfg["kernel_width"])
            p_cfg, f_cfg = cfg["audio"], cfg["acoustic_features"]
            cnn_model = None
            cnn_norm = None
            cnn_cfg = cfg["models"]["cnn_bilstm"]
            cnn_path = root / "models/checkpoints" / f"{corpus}_CNN_BiLSTM_fold0.pt"
            norm_path = root / "models/scalers" / f"{corpus}_CNN_BiLSTM_norm_fold0.joblib"
            meta_path = root / "models/checkpoints" / f"{corpus}_CNN_BiLSTM_fold0.json"
            if cnn_path.exists() and norm_path.exists() and meta_path.exists():
                provenance = json.loads(meta_path.read_text(encoding="utf-8"))
                if provenance.get("experiment") != "within_corpus" or provenance.get("fold") != 0:
                    raise ValueError(f"CNN checkpoint provenance mismatch for {corpus}")
                cnn_norm = joblib.load(norm_path)
                cnn_model = CNNBiLSTMAttention(
                    num_classes=cfg["taxonomy"]["num_classes"], n_mels=cfg["spectrogram"]["n_mels"],
                    bilstm_hidden=cnn_cfg["lstm"]["hidden_dim"], dense_dim=cnn_cfg["classifier"]["dense_dim"],
                    classifier_dropout=cnn_cfg["classifier"]["dropout"], conv_blocks=cnn_cfg["conv_blocks"])
                cnn_model.load_state_dict(torch.load(cnn_path, map_location="cpu", weights_only=True))
                cnn_model.eval()

            for ix in chosen:
                sid = ids[ix]
                waveform = wave_archive[sid]
                base_x = test_s[ix]
                original_probs = predict_scaled(base_x[None, :])[0]
                fixed_class = int(original_probs.argmax())
                base_shap = explain_tree_model(model, base_x[None, :], names)[0, :, fixed_class]
                base_lime_exp = explain_instance(lime, base_x, predict_scaled, fixed_class,
                                                 lime_cfg["num_features"], lime_cfg["num_samples"])
                base_lime = np.zeros(len(names), dtype=float)
                for feat_idx, weight in base_lime_exp.as_map()[fixed_class]:
                    base_lime[feat_idx] = weight
                base_cam = None
                cnn_fixed_class = None
                if cnn_model is not None:
                    mel_cfg = cfg["spectrogram"]
                    base_spec = extract_logmel_spectrogram(
                        waveform, sr=p_cfg["sample_rate"], n_mels=mel_cfg["n_mels"],
                        frame_length=mel_cfg["frame_length"], hop_length=mel_cfg["hop_length"],
                        n_fft=mel_cfg["n_fft"], power=mel_cfg["power"], fmin=mel_cfg["fmin"], fmax=mel_cfg["fmax"])
                    base_spec = (base_spec - cnn_norm["mean"]) / max(cnn_norm["std"], 1e-6)
                    probs, cnn_fixed_class, base_cam, _ = gradcam(cnn_model, torch.tensor(base_spec), None)

                variants = []
                for snr in cfg["stability"]["perturbations"]["gaussian_noise"]["snr_db"]:
                    variants.append(("gaussian_noise", f"snr_{snr}dB", add_white_noise_snr(waveform, snr, 42 + ix)))
                for db in cfg["stability"]["perturbations"]["gain_change"]["db"]:
                    variants.append(("gain_change", f"{db}dB", gain_change(waveform, db)))
                for ms in cfg["stability"]["perturbations"]["time_shift"]["ms"]:
                    variants.append(("time_shift", f"{ms}ms", time_shift(waveform, ms, p_cfg["sample_rate"])))

                for perturbation, level, signal in variants:
                    feats = extract_1676_acoustic_features(
                        signal, sr=p_cfg["sample_rate"], n_mfcc=f_cfg["n_mfcc"], n_mels=f_cfg["n_mels"],
                        frame_length=f_cfg["frame_length"], hop_length=f_cfg["hop_length"], n_fft=f_cfg["n_fft"],
                        roll_percent=f_cfg["roll_percent"], spectral_contrast_bands=f_cfg["spectral_contrast_bands"],
                        spectral_contrast_fmin=f_cfg["spectral_contrast_fmin"],
                    )
                    pert_raw = np.asarray([feats[n] for n in names], dtype=np.float32)
                    pert_x = scaler.transform(pert_raw[None, :])[0]
                    pert_probs = predict_scaled(pert_x[None, :])[0]
                    pert_shap = explain_tree_model(model, pert_x[None, :], names)[0, :, fixed_class]
                    pert_exp = explain_instance(lime, pert_x, predict_scaled, fixed_class,
                                               lime_cfg["num_features"], lime_cfg["num_samples"])
                    pert_lime = np.zeros(len(names), dtype=float)
                    for feat_idx, weight in pert_exp.as_map()[fixed_class]:
                        pert_lime[feat_idx] = weight
                    for method, before, after in (("SHAP", base_shap, pert_shap), ("LIME", base_lime, pert_lime)):
                        metrics = compare_ranked_attributions(before, after, top_ks)
                        records.append({"dataset": corpus, "sample_id": sid, "method": method,
                                        "perturbation": perturbation, "level": level,
                                        "original_predicted_class": cfg["taxonomy"]["classes"][fixed_class],
                                        "perturbed_prediction_preserved": bool(int(pert_probs.argmax()) == fixed_class),
                                        **metrics})
                    if cnn_model is not None:
                        mel_cfg = cfg["spectrogram"]
                        pert_spec = extract_logmel_spectrogram(
                            signal, sr=p_cfg["sample_rate"], n_mels=mel_cfg["n_mels"],
                            frame_length=mel_cfg["frame_length"], hop_length=mel_cfg["hop_length"],
                            n_fft=mel_cfg["n_fft"], power=mel_cfg["power"], fmin=mel_cfg["fmin"], fmax=mel_cfg["fmax"])
                        pert_spec = (pert_spec - cnn_norm["mean"]) / max(cnn_norm["std"], 1e-6)
                        probs, _, pert_cam, _ = gradcam(cnn_model, torch.tensor(pert_spec), cnn_fixed_class)
                        gradcam_records.append({"dataset": corpus, "sample_id": sid,
                                                "perturbation": perturbation, "level": level,
                                                "original_predicted_class": cfg["taxonomy"]["classes"][cnn_fixed_class],
                                                "perturbed_prediction_preserved": bool(int(probs.argmax()) == cnn_fixed_class),
                                                **compare_saliency_maps(base_cam, pert_cam)})
            print(f"{corpus}: completed {len(chosen)} held-out samples × 6 perturbations for SHAP/LIME" +
                  (" and Grad-CAM" if cnn_model is not None else ""), flush=True)
    finally:
        wave_archive.close()
    pd.DataFrame(records).to_csv(out_dir / "stability_sample_metrics.csv", index=False)
    summary = pd.DataFrame(records).groupby(["dataset", "method", "perturbation", "level"], as_index=False).agg(
        n=("spearman", "count"), prediction_preservation=("perturbed_prediction_preserved", "mean"),
        spearman_mean=("spearman", "mean"), spearman_sd=("spearman", "std"),
        cosine_mean=("cosine", "mean"), top_5_jaccard_mean=("top_5_jaccard", "mean"),
        top_10_jaccard_mean=("top_10_jaccard", "mean"), top_20_jaccard_mean=("top_20_jaccard", "mean"))
    summary.to_csv(out_dir / "stability_summary.csv", index=False)
    figure_dir = root / "results/figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    summary["condition"] = summary["perturbation"] + " " + summary["level"]
    for corpus in summary.dataset.unique():
        for metric in ("spearman_mean", "top_20_jaccard_mean", "prediction_preservation"):
            fig, ax = plt.subplots(figsize=(10, 4.8), dpi=300)
            sns.barplot(data=summary[summary.dataset == corpus], x="condition", y=metric,
                        hue="method", ax=ax)
            ax.set(title=f"{corpus} — explanation stability ({metric.replace('_mean', '')})",
                   xlabel="Waveform perturbation", ylabel=metric.replace("_", " ").title(), ylim=(0, 1))
            ax.tick_params(axis="x", rotation=35)
            fig.tight_layout()
            fig.savefig(figure_dir / f"stability_{corpus}_{metric}.png", dpi=300)
            fig.savefig(figure_dir / f"stability_{corpus}_{metric}.pdf")
            plt.close(fig)
    print(summary.to_string(index=False))
    if gradcam_records:
        grad_df = pd.DataFrame(gradcam_records)
        grad_df.to_csv(out_dir / "gradcam_stability_sample_metrics.csv", index=False)
        grad_summary = grad_df.groupby(["dataset", "perturbation", "level"], as_index=False).agg(
            n=("map_correlation", "count"), prediction_preservation=("perturbed_prediction_preserved", "mean"),
            map_correlation_mean=("map_correlation", "mean"), map_correlation_sd=("map_correlation", "std"),
            cosine_mean=("cosine", "mean"), top_fraction_iou_mean=("top_fraction_iou", "mean"))
        grad_summary.to_csv(out_dir / "gradcam_stability_summary.csv", index=False)
        grad_summary["condition"] = grad_summary.perturbation + " " + grad_summary.level
        for corpus in grad_summary.dataset.unique():
            for metric in ("map_correlation_mean", "cosine_mean", "top_fraction_iou_mean", "prediction_preservation"):
                fig, ax = plt.subplots(figsize=(10, 4.8), dpi=300)
                sns.barplot(data=grad_summary[grad_summary.dataset == corpus], x="condition", y=metric, ax=ax)
                ax.set(title=f"{corpus} — Grad-CAM stability ({metric})", xlabel="Waveform perturbation",
                       ylabel=metric.replace("_", " ").title(), ylim=(0, 1))
                ax.tick_params(axis="x", rotation=35)
                fig.tight_layout()
                fig.savefig(figure_dir / f"stability_{corpus}_GradCAM_{metric}.png", dpi=300)
                fig.savefig(figure_dir / f"stability_{corpus}_GradCAM_{metric}.pdf")
                plt.close(fig)


if __name__ == "__main__":
    run()
