"""Reliability metric and perturbation safeguards."""
import numpy as np

from src.reliability.fidelity import feature_fidelity, map_fidelity
from src.reliability.perturbations import add_white_noise_snr, gain_change, time_shift
from src.reliability.stability import compare_ranked_attributions
from src.explainability.lime_explainer import explain_instance, make_lime_explainer
from scripts.bootstrap_confidence_intervals import bootstrap_group
import pandas as pd


def test_waveform_perturbations_preserve_shape_and_are_finite():
    x = np.linspace(-0.5, 0.5, 64000, dtype=np.float32)
    for y in (add_white_noise_snr(x, 20, 7), gain_change(x, -3), time_shift(x, 50)):
        assert y.shape == x.shape
        assert np.isfinite(y).all()


def test_stability_identical_attributions_score_one():
    x = np.array([0.1, -0.4, 0.3, 0.2])
    result = compare_ranked_attributions(x, x)
    assert result["spearman"] == 1.0
    assert abs(result["cosine"] - 1.0) < 1e-12
    assert result["top_5_jaccard"] == 1.0


def test_fidelity_holds_original_class_fixed():
    # The class-0 probability rises when a feature is removed, but evaluation
    # must continue to query class 1, which was the original predicted class.
    def predict_proba(x):
        p0 = np.clip(0.2 + 0.5 * (x[:, 0] == 0), 0, 1)
        return np.column_stack([p0, 1 - p0])

    x = np.array([1.0, 0.0], dtype=np.float32)
    rows = feature_fidelity(predict_proba, x, np.zeros_like(x), np.array([0, 1]),
                            fixed_class=1, budgets=[0.5], random_repeats=1)
    assert rows[0]["fixed_class"] == 1
    assert rows[0]["original_confidence"] == 0.8
    assert abs(rows[0]["deletion_confidence"] - 0.3) < 1e-12
    def predict_map(x):
        return predict_proba(np.asarray(x).reshape(len(x), -1))

    map_rows = map_fidelity(predict_map, np.array([[1.0, 0.0]]), np.zeros((1, 2)),
                            np.array([[1.0, 0.0]]), fixed_class=1,
                            budgets=[0.5], random_repeats=1)
    assert map_rows[0]["fixed_class"] == 1
    assert abs(map_rows[0]["deletion_confidence"] - 0.3) < 1e-12


def test_lime_high_dimensional_kernel_produces_nonzero_weights():
    rng = np.random.default_rng(1)
    train = rng.normal(size=(80, 40))
    names = [f"f{i}" for i in range(train.shape[1])]
    explainer = make_lime_explainer(train, names, ["no", "yes"])

    def probabilities(x):
        p = 1 / (1 + np.exp(-np.asarray(x)[:, 0]))
        return np.column_stack([1 - p, p])

    explanation = explain_instance(explainer, train[0], probabilities, 1,
                                   num_features=10, num_samples=200)
    weights = [weight for _, weight in explanation.as_map()[1]]
    assert any(abs(weight) > 1e-8 for weight in weights)


def test_confidence_interval_bootstrap_counts_speaker_clusters():
    rows = []
    for speaker, truth, pred in (("s1", 0, 0), ("s2", 1, 0), ("s3", 1, 1)):
        for _ in range(2):
            rows.append({"dataset": "X", "model": "ET", "speaker_global": speaker,
                         "y_true": truth, "y_pred": pred})
    output = bootstrap_group(pd.DataFrame(rows), ["dataset", "model"], 20, 0.95, 42, "within")
    assert len(output) == 3
    assert all(item["n_speakers"] == 3 and item["resampling_unit"] == "speaker" for item in output)
