from pathlib import Path
import csv
import math

import torch
import yaml

from fxr.datasets import build_multimodal_datasets
from fracture_experiment import FractureTrainExperiment
from fracture_metrics import calculate_metrics


THRESHOLDS = [
    0.10, 0.20, 0.30, 0.40,
    0.45, 0.50, 0.55, 0.60,
    0.65, 0.70, 0.75, 0.80,
    0.85, 0.90, 0.95,
]

DATASET_NAME = "FracAtlas100"

MANIFEST = Path(
    "experiments/grid_search/grid_best_checkpoints.yml"
)

OUTPUT_DIR = Path("results/grid_search")


class ThresholdEvaluationExperiment(FractureTrainExperiment):

    def reset_threshold_metrics(self, thresholds):
        self.thresholds = thresholds

        self.threshold_stats = {
            threshold: {
                "n_images": 0,
                "n_positive": 0,
                "n_negative": 0,
                "dice_sum": 0.0,
                "iou_sum": 0.0,
                "positive_dice_sum": 0.0,
                "positive_iou_sum": 0.0,
                "tp": 0.0,
                "fp": 0.0,
                "fn": 0.0,
                "false_positive_images": 0,
                "missed_positive_images": 0,
            }
            for threshold in thresholds
        }

    @torch.no_grad()
    def compute_metrics(self, outputs):

        # Preserve the original FleXray metrics at threshold 0.5.
        original_metrics = super().compute_metrics(outputs)

        logits, masks = self._fracture_channels(outputs)

        probabilities = torch.sigmoid(logits.float())
        masks = masks.float()

        dims = (1, 2, 3)

        target_positive = masks.sum(dim=dims) > 0
        target_negative = ~target_positive

        n_images = masks.shape[0]
        n_positive = int(target_positive.sum().item())
        n_negative = n_images - n_positive

        for threshold in self.thresholds:

            metrics = calculate_metrics(
                logits,
                masks,
                threshold=threshold,
            )

            predicted_positive = (
                probabilities >= threshold
            ).flatten(1).any(dim=1)

            false_positive_images = (
                predicted_positive & target_negative
            ).sum().item()

            missed_positive_images = (
                ~predicted_positive & target_positive
            ).sum().item()

            stats = self.threshold_stats[threshold]

            stats["n_images"] += n_images
            stats["n_positive"] += n_positive
            stats["n_negative"] += n_negative

            stats["dice_sum"] += metrics["dice"].sum().item()
            stats["iou_sum"] += metrics["iou"].sum().item()

            stats["positive_dice_sum"] += (
                metrics["positive_dice"].sum().item()
            )

            stats["positive_iou_sum"] += (
                metrics["positive_iou"].sum().item()
            )

            stats["tp"] += metrics["tp"]
            stats["fp"] += metrics["fp"]
            stats["fn"] += metrics["fn"]

            stats["false_positive_images"] += (
                false_positive_images
            )

            stats["missed_positive_images"] += (
                missed_positive_images
            )

        return original_metrics

    def summarize_threshold_metrics(self):

        results = []

        for threshold, stats in self.threshold_stats.items():

            n = stats["n_images"]
            n_pos = stats["n_positive"]
            n_neg = stats["n_negative"]

            tp = stats["tp"]
            fp = stats["fp"]
            fn = stats["fn"]

            if n != 613:
                raise RuntimeError(
                    f"Expected 613 images, found {n}"
                )

            results.append({
                "threshold": threshold,

                "n_images": n,
                "n_positive": n_pos,
                "n_negative": n_neg,

                "dice": stats["dice_sum"] / n,
                "iou": stats["iou_sum"] / n,

                "positive_dice": (
                    stats["positive_dice_sum"] / n_pos
                    if n_pos else float("nan")
                ),

                "positive_iou": (
                    stats["positive_iou_sum"] / n_pos
                    if n_pos else float("nan")
                ),

                "precision": (
                    tp / (tp + fp)
                    if tp + fp > 0 else 1.0
                ),

                "recall": (
                    tp / (tp + fn)
                    if tp + fn > 0 else 1.0
                ),

                "false_positive_image_rate": (
                    stats["false_positive_images"] / n_neg
                    if n_neg else float("nan")
                ),

                "missed_positive_image_rate": (
                    stats["missed_positive_images"] / n_pos
                    if n_pos else float("nan")
                ),

                "false_positive_images": (
                    stats["false_positive_images"]
                ),

                "missed_positive_images": (
                    stats["missed_positive_images"]
                ),
            })

        return results


def print_results(results):

    print(
        f"\n{'Threshold':>10} "
        f"{'Dice':>8} "
        f"{'PosDice':>8} "
        f"{'PosIoU':>8} "
        f"{'Prec':>8} "
        f"{'Recall':>8} "
        f"{'FP Img':>8} "
        f"{'Missed':>8}"
    )

    for row in results:

        print(
            f"{row['threshold']:10.2f} "
            f"{row['dice']:8.4f} "
            f"{row['positive_dice']:8.4f} "
            f"{row['positive_iou']:8.4f} "
            f"{row['precision']:8.4f} "
            f"{row['recall']:8.4f} "
            f"{row['false_positive_image_rate']:8.4f} "
            f"{row['missed_positive_image_rate']:8.4f}",
            flush=True,
        )


def check_metric_consistency(native_metrics, sweep_results):

    default = next(
        row for row in sweep_results
        if row["threshold"] == 0.5
    )

    for metric in [
        "dice",
        "iou",
        "positive_dice",
        "positive_iou",
        "precision",
        "recall",
    ]:

        actual = default[metric]
        expected = native_metrics[metric]

        if not math.isclose(
            actual,
            expected,
            abs_tol=1e-4,
            rel_tol=1e-4,
        ):
            raise RuntimeError(
                f"Metric mismatch for {metric}: "
                f"native={expected}, sweep={actual}"
            )

    print("PASS: Threshold metrics match native metrics")


def evaluate(run_name, info):

    checkpoint = Path(info["checkpoint"]).resolve()
    run_dir = checkpoint.parent.parent
    epoch = info["epoch"] - 1

    print(f"\n{'=' * 70}")
    print(f"Evaluating: {run_name}")
    print(f"Checkpoint: {checkpoint}")
    print(f"{'=' * 70}", flush=True)

    with ThresholdEvaluationExperiment(
        path=str(run_dir),
        set_seed=True,
        load_data=True,
        load_optim=False,
    ) as experiment:

        experiment.load(tag=checkpoint.stem)

        # ---------------------------------------------
        # Validation threshold sweep
        # ---------------------------------------------

        experiment.reset_threshold_metrics(THRESHOLDS)

        val_metrics = experiment.run_phase("val", epoch)

        expected = info["expected_val_dice"]
        actual = val_metrics["positive_dice"]

        print(f"Expected validation Dice: {expected:.5f}")
        print(f"Actual validation Dice:   {actual:.5f}")

        if abs(actual - expected) > 0.001:
            raise RuntimeError(
                f"Validation sanity check failed: {run_name}"
            )

        val_results = (
            experiment.summarize_threshold_metrics()
        )

        check_metric_consistency(
            val_metrics,
            val_results,
        )

        print("\nValidation threshold sweep:")
        print_results(val_results)

        # Select thresholds using validation data only.
        # Break ties by choosing the threshold closest to 0.5.

        best_positive = max(
            val_results,
            key=lambda row: (
                row["positive_dice"],
                -abs(row["threshold"] - 0.5),
            ),
        )

        best_overall = max(
            val_results,
            key=lambda row: (
                row["dice"],
                -abs(row["threshold"] - 0.5),
            ),
        )

        selected_thresholds = [
            {
                "criterion": "default",
                "threshold": 0.5,
            },
            {
                "criterion": "best_positive_dice",
                "threshold": best_positive["threshold"],
            },
            {
                "criterion": "best_overall_dice",
                "threshold": best_overall["threshold"],
            },
        ]

        print("\nSelected validation thresholds:")

        for selection in selected_thresholds:
            print(selection)

        # ---------------------------------------------
        # Construct held-out test dataset
        # ---------------------------------------------

        config = experiment.config.to_dict()

        selected = {
            key: section
            for key, section in config["data"].items()
            if key in ("Xray", "CT")
        }

        experiment.dataset_bundle.close()

        test_bundle = build_multimodal_datasets(
            selected,
            include_validation=True,
            val_split="test",
        )

        try:

            experiment.dataset_bundle = test_bundle

            experiment.train_datasets = dict(
                test_bundle.train
            )

            experiment.val_datasets = dict(
                test_bundle.val
            )

            experiment.modalities = dict(
                test_bundle.modalities
            )

            experiment._channel_source_names = (
                experiment._collect_channel_source_names()
            )

            experiment._projection_cache.clear()

            test_size = len(
                experiment.val_datasets[DATASET_NAME]
            )

            if test_size != 613:
                raise RuntimeError(
                    f"Expected 613 test images, found {test_size}"
                )

            experiment.build_dataloader()
            experiment.test_dl = experiment.val_dl

            # Evaluate only the thresholds already selected.
            test_thresholds = sorted({
                row["threshold"]
                for row in selected_thresholds
            })

            experiment.reset_threshold_metrics(
                test_thresholds
            )

            test_metrics = experiment.run_phase(
                "test",
                epoch,
            )

            test_results = (
                experiment.summarize_threshold_metrics()
            )

            check_metric_consistency(
                test_metrics,
                test_results,
            )

            print("\nHeld-out test results:")
            print_results(test_results)

        finally:
            test_bundle.close()

    torch.cuda.empty_cache()

    # Attach model and checkpoint information.

    metadata = {
        "run_name": run_name,
        "best_epoch": info["epoch"],
    }

    validation_rows = [
        {**metadata, **row}
        for row in val_results
    ]

    validation_lookup = {
        row["threshold"]: row
        for row in val_results
    }

    test_lookup = {
        row["threshold"]: row
        for row in test_results
    }

    selection_rows = []
    test_rows = []

    for selection in selected_thresholds:

        threshold = selection["threshold"]

        selection_rows.append({
            **metadata,
            **selection,
            "val_positive_dice": (
                validation_lookup[threshold]["positive_dice"]
            ),
            "val_dice": (
                validation_lookup[threshold]["dice"]
            ),
        })

        test_rows.append({
            **metadata,
            "criterion": selection["criterion"],
            **test_lookup[threshold],
        })

    return validation_rows, selection_rows, test_rows


def write_csv(path, rows):

    if not rows:
        return

    with path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with MANIFEST.open() as f:
        checkpoints = yaml.safe_load(f)

    all_validation = []
    all_selections = []
    all_test = []

    for run_name, info in checkpoints.items():

        validation, selections, test = evaluate(
            run_name,
            info,
        )

        all_validation.extend(validation)
        all_selections.extend(selections)
        all_test.extend(test)

        # Save after each completed model.

        write_csv(
            OUTPUT_DIR / "validation_threshold_sweep.csv",
            all_validation,
        )

        write_csv(
            OUTPUT_DIR / "selected_thresholds.csv",
            all_selections,
        )

        write_csv(
            OUTPUT_DIR / "grid_test_results.csv",
            all_test,
        )

    print(f"\nResults saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()