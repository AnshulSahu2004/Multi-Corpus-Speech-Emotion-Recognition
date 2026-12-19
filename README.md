# Multi-Corpus Speech Emotion Recognition

Research code for speech emotion recognition across RAVDESS, EMOVO, and EMO-DB. The pipeline includes feature extraction, Extra Trees and CNN-BiLSTM models, and experiments on explanation stability and fidelity.

## Setup

Create a Python 3.10 environment from the project root.

```bash
python -m venv .venv
```

Activate it using `.\.venv\Scripts\Activate.ps1` on PowerShell or `source .venv/bin/activate` on macOS and Linux. Then install the dependencies.

```bash
python -m pip install -r requirements.txt
```

## Datasets

Obtain the datasets separately under their respective terms. Update the paths in `configs/experiment_config.yaml` to point to the local audio directories. The example paths are relative to the project root. Datasets, checkpoints, and generated outputs are excluded from Git.

## Run

From the project root, run the tests or the experiment pipeline.

```bash
python -m pytest
python scripts/run_all_experiments.py --branch extra_trees
```

Use `--branch cnn` for the CNN-BiLSTM branch or `--branch both` for both branches. The full pipeline requires the configured datasets and can take substantial time.
