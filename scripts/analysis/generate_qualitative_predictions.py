from pathlib import Path
import argparse
import csv
import hashlib

import numpy as np
import torch
import yaml

from fxr.datasets import build_multimodal_datasets
from fracture_experiment import FractureTrainExperiment


ROOT = Path.cwd().resolve()

RESULTS = ROOT / "results/multiseed"

OUTPUT = ROOT / "results/predictions/qualitative"


class PredictionExportMixin:

    def reset_predictions(self):
        self.saved_images = []
        self.saved_masks = []
        self.saved_probabilities = []

    @torch.no_grad()
    def compute_metrics(self, outputs):

        metrics = super().compute_metrics(outputs)

        logits, masks = self._fracture_channels(outputs)

        images = outputs["x"]

        probabilities = torch.sigmoid(logits.float())

        self.saved_images.append(
            images[:, 0].float().cpu().numpy()
        )

        self.saved_masks.append(
            masks[:, 0].cpu().numpy().astype(np.uint8)
        )

        self.saved_probabilities.append(
            probabilities[:, 0].cpu().numpy()
        )

        return metrics


class QualitativeEvaluationExperiment(
    PredictionExportMixin,
    FractureTrainExperiment,
):
    pass


def get_experiment_class(method):

    if method in ("supervised", "supervised_control"):
        return QualitativeEvaluationExperiment

    if method == "ssl_standard":
        from fracture_ssl_experiment import (
            FractureSSLExperiment,
        )

        base = FractureSSLExperiment

    elif method == "ssl_balanced":
        from fracture_ssl_balanced_experiment import (
            FractureBalancedSSLExperiment,
        )

        base = FractureBalancedSSLExperiment

    elif method == "ssl_partial":
        from fracture_ssl_partial_experiment import (
            FracturePartialSSLExperiment,
        )

        base = FracturePartialSSLExperiment

    else:
        raise ValueError(method)

    class SSLPredictionExperiment(
        PredictionExportMixin,
        base,
    ):
        pass

    return SSLPredictionExperiment


def get_run_information(method, ratio, seed):

    run_name = f"FracAtlas{ratio}_seed{seed}"

    manifest = (
        RESULTS / f"{method}_best_checkpoints.yml"
    )

    info = yaml.safe_load(
        manifest.read_text()
    )[run_name]

    checkpoint = ROOT / info["checkpoint"]

    assert checkpoint.is_file(), checkpoint

    evaluation_dir = (
        RESULTS / "evaluation" / method / run_name
    )

    with (
        evaluation_dir / "selected_thresholds.csv"
    ).open() as f:

        selected = next(
            row for row in csv.DictReader(f)
            if row["criterion"] == "best_positive_dice"
        )

    threshold = float(selected["threshold"])

    with (
        evaluation_dir / "test_results.csv"
    ).open() as f:

        expected = next(
            row for row in csv.DictReader(f)
            if row["criterion"] == "best_positive_dice"
        )

    return (
        run_name,
        info,
        checkpoint,
        threshold,
        expected,
    )


def export_predictions(method, ratio, seed):

    (
        run_name,
        info,
        checkpoint,
        threshold,
        expected,
    ) = get_run_information(method, ratio, seed)

    dataset_name = f"FracAtlas{ratio}"

    epoch = int(info["epoch"]) - 1

    experiment_class = get_experiment_class(method)

    print(f"Method: {method}")
    print(f"Run: {run_name}")
    print(f"Checkpoint: {checkpoint}")
    print(f"Threshold: {threshold}")
    print(f"Expected test Dice: {expected['positive_dice']}")

    run_dir = checkpoint.parent.parent

    with experiment_class(
        path=str(run_dir),
        set_seed=True,
        load_data=True,
        load_optim=False,
    ) as experiment:

        experiment.load(tag=checkpoint.stem)

        config = experiment.config.to_dict()

        selected = {
            key: section
            for key, section in config["data"].items()
            if key in ("Xray", "CT")
        }

        # Close the original dataset before reopening
        # the held-out test split.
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

            assert len(
                experiment.val_datasets[dataset_name]
            ) == 613

            experiment.build_dataloader()

            experiment.test_dl = experiment.val_dl

            experiment.reset_predictions()

            print("Running test inference...", flush=True)

            # Native evaluation handles EMA automatically.
            metrics = experiment.run_phase(
                "test", epoch
            )

            images = np.concatenate(
                experiment.saved_images, axis=0
            )

            masks = np.concatenate(
                experiment.saved_masks, axis=0
            )

            probabilities = np.concatenate(
                experiment.saved_probabilities, axis=0
            )

        finally:
            test_bundle.close()

    torch.cuda.empty_cache()

    assert images.shape == (613, 256, 256)
    assert masks.shape == images.shape
    assert probabilities.shape == images.shape

    assert np.isfinite(images).all()
    assert np.isfinite(probabilities).all()

    assert np.isin(masks, [0, 1]).all()

    # Calculate per-image metrics at the
    # validation-selected threshold.
    predictions = probabilities >= threshold

    targets = masks.astype(bool)

    intersection = (
        predictions & targets
    ).sum(axis=(1, 2))

    predicted_pixels = predictions.sum(axis=(1, 2))

    target_pixels = targets.sum(axis=(1, 2))

    denominator = predicted_pixels + target_pixels

    dice = np.divide(
        2.0 * intersection,
        denominator,
        out=np.ones(613, dtype=np.float64),
        where=denominator > 0,
    )

    positive = target_pixels > 0

    positive_dice = dice[positive].mean()

    assert positive.sum() == 108

    print(f"Positive images: {positive.sum()}")
    print(f"Negative images: {(~positive).sum()}")

    print(
        f"Exported positive Dice: "
        f"{positive_dice:.6f}"
    )

    expected_dice = float(expected["positive_dice"])

    assert abs(positive_dice - expected_dice) < 1e-4, (
        f"Metric mismatch: exported={positive_dice}, "
        f"expected={expected_dice}"
    )

    # Content-based identifiers allow us to align
    # identical X-rays across different models.
    image_keys = np.array([
        hashlib.sha256(
            np.ascontiguousarray(image).tobytes()
        ).hexdigest()
        for image in images
    ])

    output_dir = OUTPUT / method

    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    output_path = output_dir / f"{run_name}.npz"

    np.savez_compressed(
        output_path,
        images=images,
        masks=masks,
        probabilities=probabilities,
        image_keys=image_keys,
        dice=dice,
        positive=positive,
        predicted_pixels=predicted_pixels,
        target_pixels=target_pixels,
        threshold=np.float64(threshold),
        method=method,
        ratio=ratio,
        seed=seed,
        checkpoint=str(checkpoint),
    )

    print(f"Saved: {output_path}")

    print(
        f"Size: "
        f"{output_path.stat().st_size / 1024**2:.2f} MB"
    )

    print("SUCCESS")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "method",
        choices=[
            "supervised",
            "supervised_control",
            "ssl_standard",
            "ssl_balanced",
            "ssl_partial",
        ],
    )

    parser.add_argument("ratio", type=int)

    parser.add_argument("seed", type=int)

    args = parser.parse_args()

    export_predictions(
        args.method,
        args.ratio,
        args.seed,
    )
