import torch
import torch.nn.functional as F


def pseudo_label_loss(
    student_logits,
    teacher_logits,
    foreground_threshold=0.8,
    background_threshold=0.2,
):
    # Extract the fracture channel.
    student_logits = student_logits[:, 1:2].float()

    with torch.no_grad():
        teacher_probs = torch.sigmoid(
            teacher_logits[:, 1:2].float()
        )

        # Identify confident foreground and background.
        foreground = teacher_probs >= foreground_threshold
        background = teacher_probs <= background_threshold

        valid_mask = foreground | background

        pseudo_labels = foreground.float()

    # Compute pixel-wise BCE.
    pixel_loss = F.binary_cross_entropy_with_logits(
        student_logits,
        pseudo_labels,
        reduction="none",
    )

    # Exclude uncertain pixels from the loss.
    loss = (
        pixel_loss * valid_mask.float()
    ).sum() / valid_mask.sum().clamp_min(1)

    stats = {
        "pseudo_loss": loss.detach().item(),
        "confidence_coverage": (
            valid_mask.float().mean().item()
        ),
        "pseudo_foreground": (
            foreground.float().mean().item()
        ),
        "pseudo_background": (
            background.float().mean().item()
        ),
        "pseudo_uncertain": (
            (~valid_mask).float().mean().item()
        ),
    }

    return loss, stats
