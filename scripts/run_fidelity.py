"""Evaluate fixed-class feature deletion/insertion fidelity versus random masks."""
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
from src.reliability.fidelity import feature_fidelity, map_fidelity
from src.explainability.gradcam_explainer import gradcam
from src.models.cnn_bilstm import CNNBiLSTMAttention


def run() -> None:
    root = Path(__file__).resolve().parent.parent
    cfg = yaml.safe_load((root / "configs/experiment_config.yaml").read_text(encoding="utf-8"))
    df = pd.read_csv(root / "data/processed/acoustic_features_1676.csv.gz", low_memory=False)
    meta = {"sample_id", "dataset", "speaker_global", "speaker_id", "gender", "language", "emotion", "label_id", "file_path"}
    names = [c for c in df.columns if c not in meta]
    out = root / "results/fidelity"
    out.mkdir(parents=True, exist_ok=True)
    budgets = cfg["fidelity"]["masking_budgets"]
    num_samples = cfg["explainability"]["lime"]["num_samples"]
    max_samples = cfg["fidelity"]["sample_size_per_corpus"]
    random_repeats = cfg["fidelity"]["random_baselines_count"]
    rows = []
    gradcam_rows = []
    spec_archive = np.load(root / "data/processed/spectrograms.npz")

    for corpus in ("RAVDESS", "EMOVO", "EMO_DB"):
        part = df[df.dataset == corpus].reset_index(drop=True)
        fold = create_within_corpus_folds(part, cfg["evaluation"]["within_corpus"]["n_splits"],
                                           cfg["evaluation"]["within_corpus"]["validation_speaker_ratio"],
                                           cfg["project"]["random_seed"])[0]
        fit_idx = np.concatenate([fold["train_indices"], fold["val_indices"]])
        test_idx = fold["test_indices"]
        Xfit = part.iloc[fit_idx][names].to_numpy(dtype=np.float32)
        Xtest = part.iloc[test_idx][names].to_numpy(dtype=np.float32)
        ids = part.iloc[test_idx].sample_id.to_numpy()
        rng = np.random.default_rng(42)
        chosen = np.sort(rng.choice(len(ids), size=min(max_samples, len(ids)), replace=False))
        model = joblib.load(root / "models/checkpoints" / f"{corpus}_Extra_Trees_fold0.joblib")
        scaler = joblib.load(root / "models/scalers" / f"{corpus}_Extra_Trees_scaler_fold0.joblib")
        predict = lambda x, m=model, s=scaler: m.predict_proba(s.transform(np.asarray(x, dtype=np.float32)))
        reference = np.median(Xfit, axis=0)
        lime = make_lime_explainer(Xfit, names, cfg["taxonomy"]["classes"],
                                   cfg["explainability"]["lime"]["kernel_width"])
        for ix in chosen:
            x = Xtest[ix]
            fixed_class = int(predict(x[None, :])[0].argmax())
            shap = explain_tree_model(model, scaler.transform(x[None, :]), names)[0, :, fixed_class]
            exp = explain_instance(lime, scaler.transform(x[None, :])[0],
                                   lambda z, m=model, s=scaler: m.predict_proba(np.asarray(z, dtype=np.float32)),
                                   fixed_class, num_features=len(names), num_samples=num_samples)
            local = np.zeros(len(names), dtype=np.float64)
            for feature_idx, weight in exp.as_map()[fixed_class]:
                local[feature_idx] = weight
            for method, attribution in (("SHAP", shap), ("LIME", local)):
                ranking = np.argsort(-np.abs(attribution))
                measures = feature_fidelity(
                    predict, x, reference, ranking, fixed_class, budgets,
                    random_repeats=random_repeats, seed=42 + int(ix),
                )
                rows.extend({"dataset": corpus, "sample_id": ids[ix], "method": method,
                             "predicted_class": cfg["taxonomy"]["classes"][fixed_class], **row}
                            for row in measures)

        cnn_path = root / "models/checkpoints" / f"{corpus}_CNN_BiLSTM_fold0.pt"
        norm_path = root / "models/scalers" / f"{corpus}_CNN_BiLSTM_norm_fold0.joblib"
        provenance_path = root / "models/checkpoints" / f"{corpus}_CNN_BiLSTM_fold0.json"
        if cnn_path.exists() and norm_path.exists() and provenance_path.exists():
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            if provenance.get("experiment") != "within_corpus" or provenance.get("fold") != 0:
                raise ValueError(f"CNN checkpoint provenance mismatch for {corpus}")
            cnn_cfg, norm = cfg["models"]["cnn_bilstm"], joblib.load(norm_path)
            network = CNNBiLSTMAttention(
                num_classes=cfg["taxonomy"]["num_classes"], n_mels=cfg["spectrogram"]["n_mels"],
                bilstm_hidden=cnn_cfg["lstm"]["hidden_dim"], dense_dim=cnn_cfg["classifier"]["dense_dim"],
                classifier_dropout=cnn_cfg["classifier"]["dropout"], conv_blocks=cnn_cfg["conv_blocks"])
            network.load_state_dict(torch.load(cnn_path, map_location="cpu", weights_only=True))
            network.eval()
            train_specs = np.stack([spec_archive[part.iloc[i].sample_id] for i in fold["train_indices"]])
            reference = np.median(train_specs, axis=0)
            reference = (reference - norm["mean"]) / max(norm["std"], 1e-6)

            def cnn_predict(batch):
                with torch.no_grad():
                    logits, _ = network(torch.as_tensor(batch, dtype=torch.float32).unsqueeze(1))
                    return torch.softmax(logits, dim=-1).cpu().numpy()

            for ix in chosen:
                sid = ids[ix]
                spec = (spec_archive[sid] - norm["mean"]) / max(norm["std"], 1e-6)
                _, fixed_class, cam, _ = gradcam(network, torch.tensor(spec, dtype=torch.float32))
                measures = map_fidelity(cnn_predict, spec, reference, cam, fixed_class, budgets,
                                        random_repeats=random_repeats, seed=42 + int(ix))
                gradcam_rows.extend({"dataset": corpus, "sample_id": sid, "method": "GradCAM",
                                     "predicted_class": cfg["taxonomy"]["classes"][fixed_class], **item}
                                    for item in measures)
            print(f"{corpus}: completed Grad-CAM fidelity for {len(chosen)} examples", flush=True)
        pd.DataFrame(rows).to_csv(out / "fidelity_sample_metrics_partial.csv", index=False)
        print(f"{corpus}: completed deletion/insertion for {len(chosen)} held-out examples", flush=True)

    spec_archive.close()
    details = pd.DataFrame(rows)
    details.to_csv(out / "fidelity_sample_metrics.csv", index=False)
    summary = details.groupby(["dataset", "method", "budget"], as_index=False).agg(
        n=("sample_id", "count"), deletion_confidence=("deletion_confidence", "mean"),
        insertion_confidence=("insertion_confidence", "mean"),
        random_deletion_confidence=("random_deletion_confidence", "mean"),
        random_insertion_confidence=("random_insertion_confidence", "mean"),
        deletion_confidence_drop=("deletion_confidence_drop", "mean"),
        random_deletion_confidence_drop=("random_deletion_confidence_drop", "mean"),
        insertion_confidence_gain=("insertion_confidence_gain", "mean"),
        random_insertion_confidence_gain=("random_insertion_confidence_gain", "mean"))
    summary.to_csv(out / "fidelity_summary.csv", index=False)
    if gradcam_rows:
        grad_df = pd.DataFrame(gradcam_rows)
        grad_df.to_csv(out / "gradcam_fidelity_sample_metrics.csv", index=False)
        grad_df.groupby(["dataset", "method", "budget"], as_index=False).agg(
            n=("sample_id", "count"), deletion_confidence=("deletion_confidence", "mean"),
            insertion_confidence=("insertion_confidence", "mean"),
            random_deletion_confidence=("random_deletion_confidence", "mean"),
            random_insertion_confidence=("random_insertion_confidence", "mean"),
            deletion_confidence_drop=("deletion_confidence_drop", "mean"),
            random_deletion_confidence_drop=("random_deletion_confidence_drop", "mean"),
            insertion_confidence_gain=("insertion_confidence_gain", "mean"),
            random_insertion_confidence_gain=("random_insertion_confidence_gain", "mean")
        ).to_csv(out / "gradcam_fidelity_summary.csv", index=False)
    aopc_rows = []
    for (corpus, method, sample_id), group in details.groupby(["dataset", "method", "sample_id"]):
        group = group.sort_values("budget")
        x_axis = group.budget.to_numpy()
        denom = max(float(x_axis[-1] - x_axis[0]), 1e-12)
        deletion_aopc = float(np.trapezoid(group.deletion_confidence_drop, x_axis) / denom)
        random_deletion_aopc = float(np.trapezoid(group.random_deletion_confidence_drop, x_axis) / denom)
        insertion_aopc = float(np.trapezoid(group.insertion_confidence_gain, x_axis) / denom)
        random_insertion_aopc = float(np.trapezoid(group.random_insertion_confidence_gain, x_axis) / denom)
        aopc_rows.append({"dataset": corpus, "method": method, "sample_id": sample_id,
                          "deletion_aopc": deletion_aopc,
                          "random_deletion_aopc": random_deletion_aopc,
                          "deletion_aopc_advantage": deletion_aopc - random_deletion_aopc,
                          "insertion_aopc": insertion_aopc,
                          "random_insertion_aopc": random_insertion_aopc,
                          "insertion_aopc_advantage": insertion_aopc - random_insertion_aopc})
    aopc = pd.DataFrame(aopc_rows)
    aopc.to_csv(out / "fidelity_aopc_sample_metrics.csv", index=False)
    aopc.groupby(["dataset", "method"], as_index=False).agg(
        n=("sample_id", "count"), deletion_aopc_mean=("deletion_aopc", "mean"),
        random_deletion_aopc_mean=("random_deletion_aopc", "mean"),
        deletion_aopc_advantage_mean=("deletion_aopc_advantage", "mean"),
        insertion_aopc_mean=("insertion_aopc", "mean"),
        random_insertion_aopc_mean=("random_insertion_aopc", "mean"),
        insertion_aopc_advantage_mean=("insertion_aopc_advantage", "mean")
    ).to_csv(out / "fidelity_aopc_summary.csv", index=False)
    for corpus in summary.dataset.unique():
        view = summary[summary.dataset == corpus].melt(
            id_vars=["budget", "method"],
            value_vars=["deletion_confidence", "random_deletion_confidence",
                        "insertion_confidence", "random_insertion_confidence"],
            var_name="curve", value_name="fixed_class_confidence")
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
        sns.lineplot(data=view, x="budget", y="fixed_class_confidence", hue="curve", style="method",
                     markers=True, dashes=True, ax=ax)
        ax.set(title=f"{corpus} — fidelity versus matched random masking",
               xlabel="Fraction of features masked / inserted", ylabel="Original predicted-class probability")
        fig.tight_layout()
        fig.savefig(out / f"fidelity_curves_{corpus}.png", dpi=300)
        fig.savefig(out / f"fidelity_curves_{corpus}.pdf")
        plt.close(fig)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    run()
