from pathlib import Path
import argparse
import sys
import yaml

ROOT = Path.cwd().resolve()

sys.path.insert(0, str(ROOT / "experiments/grid_search"))
sys.path.insert(0, str(ROOT / "experiments/ssl_standard"))
sys.path.insert(0, str(ROOT / "experiments/ssl_balanced"))
sys.path.insert(0, str(ROOT / "experiments/ssl_partial"))

import evaluate_grid_search as grid

from fracture_ssl_experiment import FractureSSLExperiment
from fracture_ssl_balanced_experiment import FractureBalancedSSLExperiment
from fracture_ssl_partial_experiment import FracturePartialSSLExperiment


# Reuse the existing threshold evaluation methods.

class SSLThresholdEvaluationExperiment(
    grid.ThresholdEvaluationExperiment,
    FractureSSLExperiment,
):
    pass


class BalancedSSLThresholdEvaluationExperiment(
    grid.ThresholdEvaluationExperiment,
    FractureBalancedSSLExperiment,
):
    pass


class PartialSSLThresholdEvaluationExperiment(
    grid.ThresholdEvaluationExperiment,
    FracturePartialSSLExperiment,
):
    pass


METHODS = [
    "supervised",
    "supervised_control",
    "ssl_standard",
    "ssl_balanced",
    "ssl_partial",
]

EXPERIMENT_CLASSES = {
    "supervised": grid.ThresholdEvaluationExperiment,
    "supervised_control": grid.ThresholdEvaluationExperiment,
    "ssl_standard": SSLThresholdEvaluationExperiment,
    "ssl_balanced": BalancedSSLThresholdEvaluationExperiment,
    "ssl_partial": PartialSSLThresholdEvaluationExperiment,
}

RESULTS = ROOT / "results/multiseed"
OUTPUT = RESULTS / "evaluation"


def get_runs():
    runs = []

    for method in METHODS:
        manifest = RESULTS / f"{method}_best_checkpoints.yml"

        with manifest.open() as f:
            checkpoints = yaml.safe_load(f)

        expected = 20 if method == "supervised" else 15

        assert len(checkpoints) == expected, (
            f"{method}: expected {expected} checkpoints, "
            f"found {len(checkpoints)}"
        )

        for run_name, info in checkpoints.items():
            runs.append((method, run_name, info))

    assert len(runs) == 80

    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task_id", type=int)
    args = parser.parse_args()

    runs = get_runs()

    assert 0 <= args.task_id < len(runs)

    method, run_name, info = runs[args.task_id]

    ratio = info["ratio"]
    seed = info["seed"]

    output_dir = OUTPUT / method / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Task: {args.task_id}")
    print(f"Method: {method}")
    print(f"Run: {run_name}")
    print(f"Ratio: {ratio}")
    print(f"Seed: {seed}")

    # Avoid repeating successful evaluations.
    if (output_dir / "SUCCESS").is_file():
        print("Evaluation already completed. Skipping.")
        return

    # Override dataset name and experiment class.
    grid.DATASET_NAME = f"FracAtlas{ratio}"

    grid.ThresholdEvaluationExperiment = (
        EXPERIMENT_CLASSES[method]
    )

    validation, selections, test = grid.evaluate(
        run_name,
        info,
    )

    metadata = {
        "method": method,
        "ratio": ratio,
        "seed": seed,
    }

    outputs = {
        "validation_threshold_sweep.csv": validation,
        "selected_thresholds.csv": selections,
        "test_results.csv": test,
    }

    for filename, rows in outputs.items():
        rows = [
            {**metadata, **row}
            for row in rows
        ]

        grid.write_csv(output_dir / filename, rows)

    (output_dir / "SUCCESS").write_text("Completed\n")

    print(f"Results saved to {output_dir}")
    print("EVALUATION COMPLETE")


if __name__ == "__main__":
    main()