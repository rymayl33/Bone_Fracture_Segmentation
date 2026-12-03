import torch


@torch.no_grad()
def calculate_metrics(logits, masks, threshold=0.5, eps=1e-7):
    predictions = (
        torch.sigmoid(logits.float()) >= threshold
    ).float()

    masks = masks.float()
    dims = (1, 2, 3)

    intersection = (predictions * masks).sum(dim=dims)
    pred_sum = predictions.sum(dim=dims)
    target_sum = masks.sum(dim=dims)

    dice = (2 * intersection + eps) / (
        pred_sum + target_sum + eps
    )

    iou = (intersection + eps) / (
        pred_sum + target_sum - intersection + eps
    )

    positive = target_sum > 0

    tp = (predictions * masks).sum()
    fp = (predictions * (1 - masks)).sum()
    fn = ((1 - predictions) * masks).sum()

    return {
        "dice": dice,
        "iou": iou,
        "positive_dice": dice[positive],
        "positive_iou": iou[positive],
        "tp": tp.item(),
        "fp": fp.item(),
        "fn": fn.item(),
    }