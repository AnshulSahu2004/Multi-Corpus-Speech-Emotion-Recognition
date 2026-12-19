"""Execute the project stages in dependency order; stop at the first failure."""
import argparse
import subprocess
import sys
from pathlib import Path


def main(branch: str = "both") -> None:
    root = Path(__file__).resolve().parent.parent
    stages = [
        ["scripts/inspect_datasets.py"],
        ["scripts/extract_all_features.py"],
        ["scripts/run_within_corpus.py", "--branch", branch],
        ["scripts/run_cross_corpus.py", "--branch", branch],
        ["scripts/run_explainability.py"],
        ["scripts/run_stability.py"],
        ["scripts/run_fidelity.py"],
        ["scripts/bootstrap_confidence_intervals.py"],
    ]
    for stage in stages:
        command = [sys.executable, *stage]
        print("\n===", " ".join(stage), "===", flush=True)
        subprocess.run(command, cwd=root, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", choices=["both", "extra_trees", "cnn"], default="both")
    main(parser.parse_args().branch)
