import torch
from torch.utils.data import DataLoader

from fxr.experiment.segmentation import (
    _to_device,
    resolve_batch_inputs,
)

from fracture_experiment import FractureTrainExperiment
from fracture_ssl_dataset import UnlabeledFractureDataset
from fracture_ssl_balanced_loss import pseudo_label_loss


class FractureBalancedSSLExperiment(FractureTrainExperiment):

    def build_data(self, load_data):
        super().build_data(load_data)

        self.unlabeled_dl = None
        self.unlabeled_iter = None

        if not load_data:
            return

        dataset_names = list(self.train_datasets)

        if len(dataset_names) != 1:
            raise ValueError(
                "SSL expects exactly one labeled dataset."
            )

        dataset_name = dataset_names[0]
        ratio = int(dataset_name.replace("FracAtlas", ""))

        if ratio not in (10, 20, 30):
            raise ValueError(f"Invalid SSL ratio: {ratio}")

        dataset = UnlabeledFractureDataset(
            f"flexray_ssl/splits/unlabeled_{ratio}.csv"
        )

        self.unlabeled_dl = DataLoader(
            dataset,
            batch_size=2,
            shuffle=True,
            num_workers=0,
            drop_last=True,
        )

        self.lambda_u = 0.5
        self.foreground_threshold = 0.8
        self.background_threshold = 0.2

        print("\nSSL configuration:")
        print(f"  Dataset: {dataset_name}")
        print(f"  Unlabeled images: {len(dataset)}")
        print(f"  Unsupervised weight: {self.lambda_u}")
        print(f"  Foreground threshold: {self.foreground_threshold}")
        print(f"  Background threshold: {self.background_threshold}")
        print(f"  EMA decay: {self.ema.policy.decay}")

        if not self.ema.policy.enabled:
            raise RuntimeError("SSL requires EMA to be enabled.")

    def next_unlabeled_batch(self):

        if self.unlabeled_iter is None:
            self.unlabeled_iter = iter(self.unlabeled_dl)

        try:
            return next(self.unlabeled_iter)

        except StopIteration:
            self.unlabeled_iter = iter(self.unlabeled_dl)
            return next(self.unlabeled_iter)

    @torch.no_grad()
    def teacher_forward(self, image):

        was_training = self.model.training

        try:
            self.model.eval()

            with self.ema.use_ema_weights():
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype or torch.bfloat16,
                    enabled=self.amp_dtype is not None,
                ):
                    logits = self.forward_model(image)

            return logits.detach()

        finally:
            self.model.train(was_training)

    def augment_unlabeled(self, image):

        # Intensity-only augmentation preserves mask alignment.
        shape = (image.shape[0], 1, 1, 1)

        contrast = torch.empty(
            shape, device=image.device
        ).uniform_(0.9, 1.1)

        brightness = torch.empty(
            shape, device=image.device
        ).uniform_(-0.05, 0.05)

        noise = torch.randn_like(image) * 0.02

        return (
            image * contrast + brightness + noise
        ).clamp(0.0, 1.0)

    def run_step(self, batch, *, phase, backward):

        # Preserve the original validation and test pipeline.
        if phase != "train" or not backward:
            return super().run_step(
                batch,
                phase=phase,
                backward=backward,
            )

        dataset_name = batch.source_name

        # ---------------------------------------------
        # 1. Prepare labeled and unlabeled inputs.
        # ---------------------------------------------
        inputs = _to_device(
            resolve_batch_inputs(
                batch.batch,
                modality=batch.modality,
            ),
            self.device,
        )

        image, label = self._model_inputs(
            inputs,
            dataset_name=dataset_name,
        )

        unlabeled_batch = self.next_unlabeled_batch()

        unlabeled_image = unlabeled_batch["image"].to(
            self.device
        )

        # ---------------------------------------------
        # 2. Generate online teacher predictions.
        # ---------------------------------------------
        if not self.ema.initialized:
            self.ema.seed_from_model(self._global_step)

        teacher_input = self.normalizer(unlabeled_image)

        teacher_logits = self.teacher_forward(
            teacher_input
        )

        # ---------------------------------------------
        # 3. Supervised student forward pass.
        # ---------------------------------------------
        supervised_loss, logits, model_input, model_label = (
            self.forward_pass(
                image,
                label,
                phase=phase,
                dataset_name=dataset_name,
            )
        )

        # ---------------------------------------------
        # 4. Unsupervised student forward pass.
        # ---------------------------------------------
        student_input = self.augment_unlabeled(
            teacher_input
        )

        with torch.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype or torch.bfloat16,
            enabled=self.amp_dtype is not None,
        ):
            student_logits = self.forward_model(
                student_input
            )

        unsupervised_loss, ssl_stats = pseudo_label_loss(
            student_logits,
            teacher_logits,
            foreground_threshold=self.foreground_threshold,
            background_threshold=self.background_threshold,
        )

        # ---------------------------------------------
        # 5. Combined training objective.
        # ---------------------------------------------
        loss = (
            supervised_loss
            + self.lambda_u * unsupervised_loss
        )

        # ---------------------------------------------
        # 6. Update student and EMA teacher.
        # ---------------------------------------------
        scale_before_step = self.grad_scaler.get_scale()

        self.grad_scaler.scale(loss).backward()
        self.grad_scaler.step(self.optim)
        self.grad_scaler.update()

        optimizer_updated = (
            self.grad_scaler.get_scale() >= scale_before_step
        )

        if optimizer_updated:
            self.ema.update_after_optimizer_step(
                completed_optimizer_steps=self._global_step + 1
            )

            self._step_scheduler_on_batch_end()

        self.optim.zero_grad(set_to_none=True)

        # ---------------------------------------------
        # 7. Return metrics.
        # ---------------------------------------------
        outputs = {
            "loss": loss.detach(),
            "x": model_input.detach(),
            "y_pred": logits.detach(),
            "y_true": model_label.detach(),
            "dataset_name": dataset_name,
            "ssl_stats": {
                "supervised_loss": supervised_loss.detach().item(),
                **ssl_stats,
            },
        }

        self.run_callbacks("step", batch=outputs)

        return outputs

    def compute_metrics(self, outputs):

        metrics = super().compute_metrics(outputs)

        if "ssl_stats" in outputs:
            metrics.update(outputs["ssl_stats"])

        return metrics
