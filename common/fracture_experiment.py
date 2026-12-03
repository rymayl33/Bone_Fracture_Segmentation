from fxr.experiment import FleXrayTrainExperiment
from fracture_metrics import calculate_metrics


class FractureTrainExperiment(FleXrayTrainExperiment):

    def _fracture_channels(self, outputs):
        logits = outputs["y_pred"]
        masks = outputs["y_true"]

        # Expected channel order: background, fracture
        if logits.shape[1] != 2 or masks.shape[1] != 2:
            raise ValueError(
                f"Unexpected shapes: "
                f"logits={logits.shape}, masks={masks.shape}"
            )

        return logits[:, 1:2], masks[:, 1:2]

    def compute_metrics(self, outputs):
        logits, masks = self._fracture_channels(outputs)

        metrics = calculate_metrics(logits, masks)

        tp = metrics["tp"]
        fp = metrics["fp"]
        fn = metrics["fn"]

        n_images = masks.shape[0]
        n_positive = metrics["positive_dice"].numel()

        loss = outputs["loss"]

        results = {
            "loss": float(loss.mean().item()),
            "dice": metrics["dice"].mean().item(),
            "iou": metrics["iou"].mean().item(),

            # Accumulate pixel counts through weighted means
            "tp_per_image": tp / n_images,
            "fp_per_image": fp / n_images,
            "fn_per_image": fn / n_images,
        }

        self._fracture_metric_counts = {
            "dice": n_images,
            "iou": n_images,
            "positive_dice": n_positive,
            "positive_iou": n_positive,
        }

        if n_positive > 0:
            results["positive_dice"] = (
                metrics["positive_dice"].mean().item()
            )
            results["positive_iou"] = (
                metrics["positive_iou"].mean().item()
            )

        return results

    def _metric_sample_counts(self, outputs):
        return self._fracture_metric_counts

    def run_phase(self, phase, epoch):
        metrics = super().run_phase(phase, epoch)

        eps = 1e-7

        # Convert aggregated pixel counts into precision/recall.
        # Handle both global and per-dataset metrics.
        prefixes = [
            key[:-len("tp_per_image")]
            for key in metrics
            if key.endswith("tp_per_image")
        ]

        for prefix in prefixes:
            tp = metrics.pop(prefix + "tp_per_image")
            fp = metrics.pop(prefix + "fp_per_image")
            fn = metrics.pop(prefix + "fn_per_image")

            metrics[prefix + "precision"] = (
                tp / (tp + fp)
                if tp + fp > 0 else 1.0
            )

            metrics[prefix + "recall"] = (
                tp / (tp + fn)
                if tp + fn > 0 else 1.0
            )

            metrics.setdefault(
                prefix + "positive_dice", float("nan")
            )
            metrics.setdefault(
                prefix + "positive_iou", float("nan")
            )
            
        print(f"\nEpoch {epoch + 1} | {phase.upper()}")

        for name, value in metrics.items():
            if "/" not in name:
                print(f"  {name}: {value:.5f}", flush=True)

        return metrics