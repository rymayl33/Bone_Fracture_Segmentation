import torch
import torch.nn.functional as F


def pseudo_label_loss(
    student_logits,
    teacher_logits,
    foreground_threshold=0.8,
    background_threshold=0.2,
):
    student_logits = student_logits[:, 1:2].float()

    # Generate confident pseudo-labels
    with torch.no_grad():
        teacher_probs = torch.sigmoid(
            teacher_logits[:, 1:2].float()
        )

        foreground = teacher_probs >= foreground_threshold
        background = teacher_probs <= background_threshold

        valid_mask = foreground | background
        pseudo_labels = foreground.float()

    # Pixel-wise binary cross-entropy
    pixel_loss = F.binary_cross_entropy_with_logits(
        student_logits,
        pseudo_labels,
        reduction="none",
    )

    # Count confident pixels in each class
    num_fg = foreground.sum()
    num_bg = background.sum()

    # Normalize each class independently
    foreground_loss = (
        pixel_loss * foreground.float()
    ).sum() / num_fg.clamp_min(1)

    background_loss = (
        pixel_loss * background.float()
    ).sum() / num_bg.clamp_min(1)

    # Only include classes present in the batch
    has_fg = (num_fg > 0).float()
    has_bg = (num_bg > 0).float()

    num_classes = (has_fg + has_bg).clamp_min(1)

    loss = (
        has_fg * foreground_loss
        + has_bg * background_loss
    ) / num_classes

    # Logging
    stats = {
        "pseudo_loss": loss.detach().item(),
        "pseudo_fg_loss": foreground_loss.detach().item(),
        "pseudo_bg_loss": background_loss.detach().item(),
        "confidence_coverage": valid_mask.float().mean().item(),
        "pseudo_foreground": foreground.float().mean().item(),
        "pseudo_background": background.float().mean().item(),
        "pseudo_uncertain": (~valid_mask).float().mean().item(),
        "has_pseudo_foreground": has_fg.item(),
        "has_pseudo_background": has_bg.item(),
    }

    return loss, stats