from pathlib import Path
import argparse
import sys
import yaml

ROOT = Path.cwd().resolve()

sys.path.insert(0, str(ROOT / "experiments/grid_search"))
sys.path.insert(0, str(ROOT / "experiments/ssl_standard"))

import evaluate_grid_search as grid

from fracture_ssl_experiment import FractureSSLExperiment


# Reuse the existing threshold accumulation methods,
# but use the SSL experiment class for SSL checkpoints.
class SSLThresholdEvaluationExperiment(
    grid.ThresholdEvaluationExperiment,
    FractureSSLExperiment,
):
    pass


METHODS = [
    "supervised",
    "supervised_control",
    "ssl_standard",
]

RESULTS = ROOT / "results/multiseed"
OUTPUT = RESULTS / "evaluation"


def get_runs():
    runs = []

    for method in METHODS:
        manifest = RESULTS / f"{method}_best_checkpoints.yml"

        with manifest.open() as f:
            checkpoints = yaml.safe_load(f)

        expected = 20 if method == "supervised" else 15
        assert len(checkpoints) == expected

        for run_name, info in checkpoints.items():
            runs.append((method, run_name, info))

    assert len(runs) == 50

    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task_id", type=int)
    args = parser.parse_args()

    runs = get_runs()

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

    # Override the dataset name in the existing evaluator.
    grid.DATASET_NAME = f"FracAtlas{ratio}"

    # Use the correct experiment class for SSL checkpoints.
    if method == "ssl_standard":
        grid.ThresholdEvaluationExperiment = (
            SSLThresholdEvaluationExperiment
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
