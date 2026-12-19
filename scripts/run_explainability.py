"""Generate held-out SHAP/LIME for Extra Trees and Grad-CAM for CNN."""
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

from src.data.label_mapping import LABELS_6
from src.data.speaker_splitter import create_within_corpus_folds
from src.explainability.gradcam_explainer import gradcam
from src.explainability.lime_explainer import explain_instance, make_lime_explainer
from src.explainability.shap_explainer import explain_tree_model, global_importance
from src.models.cnn_bilstm import CNNBiLSTMAttention


def run() -> None:
    root = Path(__file__).resolve().parent.parent
    with (root / "configs/experiment_config.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    df = pd.read_csv(root / "data/processed/acoustic_features_1676.csv.gz", low_memory=False)
    meta = {"sample_id", "dataset", "speaker_global", "speaker_id", "gender", "language", "emotion", "label_id", "file_path"}
    names = [c for c in df.columns if c not in meta]
    out = root / "results/explainability"
    out.mkdir(parents=True, exist_ok=True)
    sample_limit = cfg["stability"]["sample_size_per_corpus"]
    lime_cfg = cfg["explainability"]["lime"]
    shap_cfg = cfg["explainability"]["shap"]
    global_rows, local_rows, grad_rows = [], [], []

    for corpus in ("RAVDESS", "EMOVO", "EMO_DB"):
        part = df[df.dataset == corpus].reset_index(drop=True)
        folds = create_within_corpus_folds(part, cfg["evaluation"]["within_corpus"]["n_splits"],
                                           cfg["evaluation"]["within_corpus"]["validation_speaker_ratio"],
                                           cfg["project"]["random_seed"])
        fold = folds[0]
        trval_idx, te_idx = np.concatenate([fold["train_indices"], fold["val_indices"]]), fold["test_indices"]
        Xfit = part.iloc[trval_idx][names].to_numpy(dtype=np.float32)
        Xtest = part.iloc[te_idx][names].to_numpy(dtype=np.float32)
        sids = part.iloc[te_idx].sample_id.to_numpy()
        model_path = root / "models/checkpoints" / f"{corpus}_Extra_Trees_fold0.joblib"
        scaler_path = root / "models/scalers" / f"{corpus}_Extra_Trees_scaler_fold0.joblib"
        if not model_path.exists() or not scaler_path.exists():
            raise FileNotFoundError(f"Missing current Extra Trees fold-0 artifacts for {corpus}")
        model, scaler = joblib.load(model_path), joblib.load(scaler_path)
        Xfit_s, Xtest_s = scaler.transform(Xfit), scaler.transform(Xtest)
        rng = np.random.default_rng(42)
        chosen = np.sort(rng.choice(len(Xtest_s), size=min(sample_limit, len(Xtest_s)), replace=False))
        Xexp = Xtest_s[chosen]

        shap_values = explain_tree_model(model, Xexp, names)
        importance = global_importance(shap_values, names)
        global_rows.extend({"dataset": corpus, "feature": n, "mean_abs_shap": v, "rank": rank + 1}
                           for rank, (n, v) in enumerate(importance))
        imp_df = pd.DataFrame(importance[:20], columns=["feature", "mean_abs_shap"])
        fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
        sns.barplot(data=imp_df, x="mean_abs_shap", y="feature", color="#4c72b0", ax=ax)
        ax.set(title=f"{corpus} — held-out mean |SHAP|", xlabel="Mean absolute SHAP value", ylabel="Acoustic feature")
        fig.tight_layout()
        fig.savefig(out / f"shap_global_{corpus}.png", dpi=300)
        fig.savefig(out / f"shap_global_{corpus}.pdf")
        plt.close(fig)

        # The LIME reference data and perturbed instances are already scaled;
        # send those rows straight to the fitted classifier.
        pred_fn = model.predict_proba
        lime = make_lime_explainer(Xfit_s, names, LABELS_6, lime_cfg["kernel_width"])
        for row_idx in chosen:
            probs = pred_fn(Xtest_s[row_idx:row_idx + 1])[0]
            fixed_class = int(np.argmax(probs))
            explanation = explain_instance(lime, Xtest_s[row_idx], pred_fn, fixed_class,
                                           lime_cfg["num_features"], lime_cfg["num_samples"])
            pairs = explanation.as_list(label=fixed_class)
            for rank, (feature, weight) in enumerate(pairs, 1):
                local_rows.append({"dataset": corpus, "sample_id": sids[row_idx], "predicted_class": LABELS_6[fixed_class],
                                   "predicted_probability": float(probs[fixed_class]), "rank": rank,
                                   "feature_condition": feature, "weight": float(weight)})
        print(f"{corpus}: SHAP on {len(Xexp)} held-out examples; LIME on {len(chosen)}")

        # Grad-CAM uses a CNN checkpoint and normalization state from the same
        # within-corpus fold. Missing/untrained CNN artifacts are an explicit stage blocker.
        cnn_path = root / "models/checkpoints" / f"{corpus}_CNN_BiLSTM_fold0.pt"
        norm_path = root / "models/scalers" / f"{corpus}_CNN_BiLSTM_norm_fold0.joblib"
        meta_path = root / "models/checkpoints" / f"{corpus}_CNN_BiLSTM_fold0.json"
        if not (cnn_path.exists() and norm_path.exists() and meta_path.exists()):
            print(f"{corpus}: Grad-CAM not run; current CNN fold-0 provenance metadata is missing")
            continue
        provenance = json.loads(meta_path.read_text(encoding="utf-8"))
        if provenance.get("experiment") != "within_corpus" or provenance.get("fold") != 0:
            raise ValueError(f"CNN checkpoint provenance mismatch for {corpus}")
        norm = joblib.load(norm_path)
        network_cfg = cfg["models"]["cnn_bilstm"]
        net = CNNBiLSTMAttention(num_classes=6, n_mels=64,
                                 bilstm_hidden=network_cfg["lstm"]["hidden_dim"],
                                 dense_dim=network_cfg["classifier"]["dense_dim"],
                                 classifier_dropout=network_cfg["classifier"]["dropout"],
                                 conv_blocks=network_cfg["conv_blocks"])
        net.load_state_dict(torch.load(cnn_path, map_location="cpu", weights_only=True))
        net.eval()
        with np.load(root / "data/processed/spectrograms.npz") as archive:
            for row_idx in chosen:
                spec = (archive[sids[row_idx]] - norm["mean"]) / max(norm["std"], 1e-6)
                probs, class_idx, cam, attention = gradcam(net, torch.tensor(spec, dtype=torch.float32))
                grad_rows.append({"dataset": corpus, "sample_id": sids[row_idx], "predicted_class": LABELS_6[class_idx],
                                  "predicted_probability": float(probs[class_idx]),
                                  "gradcam": cam.astype(np.float32), "attention": attention.astype(np.float32)})
                fig, ax = plt.subplots(figsize=(9, 4), dpi=300)
                ax.imshow(spec, origin="lower", aspect="auto", cmap="magma")
                ax.imshow(cam, origin="lower", aspect="auto", cmap="jet", alpha=0.42, vmin=0, vmax=1)
                ax.set(title=f"{corpus} — Grad-CAM (class: {LABELS_6[class_idx]})", xlabel="Frame", ylabel="Mel bin")
                fig.tight_layout()
                fig.savefig(out / f"gradcam_{corpus}_{sids[row_idx]}.png", dpi=300)
                fig.savefig(out / f"gradcam_{corpus}_{sids[row_idx]}.pdf")
                plt.close(fig)

    pd.DataFrame(global_rows).to_csv(out / "shap_global_importance.csv", index=False)
    local_df = pd.DataFrame(local_rows)
    local_df.to_csv(out / "lime_local_explanations.csv", index=False)
    for corpus, corpus_rows in local_df.groupby("dataset"):
        example_id = corpus_rows.sample_id.iloc[0]
        example = corpus_rows[corpus_rows.sample_id == example_id].sort_values("rank", ascending=False)
        fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
        colors = ["#c44e52" if value > 0 else "#4c72b0" for value in example.weight]
        ax.barh(example.feature_condition, example.weight, color=colors)
        ax.axvline(0, color="black", linewidth=0.7)
        ax.set(title=f"{corpus} — LIME local explanation ({example_id})",
               xlabel="Weight for original predicted class", ylabel="Feature")
        fig.tight_layout()
        fig.savefig(out / f"lime_local_{corpus}.png", dpi=300)
        fig.savefig(out / f"lime_local_{corpus}.pdf")
        plt.close(fig)
    if grad_rows:
        pd.DataFrame([{k: v for k, v in row.items() if k not in {"gradcam", "attention"}}
                      for row in grad_rows]).to_csv(out / "gradcam_examples.csv", index=False)
        np.savez_compressed(out / "gradcam_maps.npz",
                            **{f"{r['dataset']}_{r['sample_id']}_cam": r["gradcam"] for r in grad_rows},
                            **{f"{r['dataset']}_{r['sample_id']}_attention": r["attention"] for r in grad_rows})


if __name__ == "__main__":
    run()
