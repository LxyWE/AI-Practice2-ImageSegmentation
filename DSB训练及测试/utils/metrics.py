"""Segmentation metrics: IoU, mIoU, pixel accuracy."""
import numpy as np
import torch


def compute_iou(pred, target, num_classes, ignore_index=None):
    """
    Compute per-class IoU and mean IoU.

    Args:
        pred:  (H, W) or (N, H, W) predicted class indices
        target: (H, W) or (N, H, W) ground truth class indices
        num_classes: total number of classes
        ignore_index: class index to ignore (e.g., Void)

    Returns:
        iou:        (num_classes,) per-class IoU
        miou:       float, mean IoU (excluding ignored class)
        class_mask: (num_classes,) bool, which classes contributed
    """
    if pred.dim() == 2:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)

    ious = []
    for cls in range(num_classes):
        pred_cls = (pred == cls)
        target_cls = (target == cls)

        intersection = (pred_cls & target_cls).sum().float()
        union = (pred_cls | target_cls).sum().float()

        if union == 0:
            ious.append(float('nan'))
        else:
            ious.append((intersection / union).item())

    ious = np.array(ious)
    if ignore_index is not None:
        valid_mask = np.array([i != ignore_index for i in range(num_classes)])
    else:
        valid_mask = np.ones(num_classes, dtype=bool)

    miou = np.nanmean(ious[valid_mask])
    return ious, miou, valid_mask


def compute_pixel_accuracy(pred, target, ignore_index=None):
    """
    Compute overall pixel accuracy.

    Args:
        pred:   (N, H, W) predicted
        target: (N, H, W) ground truth

    Returns:
        acc: float, pixel accuracy
    """
    if ignore_index is not None:
        mask = target != ignore_index
        correct = (pred[mask] == target[mask]).sum().float()
        total = mask.sum().float()
    else:
        correct = (pred == target).sum().float()
        total = target.numel()
    return (correct / total).item() if total > 0 else 0.0


class ConfusionMatrix:
    """Accumulate predictions for computing IoU over an entire dataset."""

    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.mat = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred, target):
        """pred, target: (H, W) numpy arrays."""
        mask = (target >= 0) & (target < self.num_classes)
        k = (target[mask] * self.num_classes + pred[mask]).astype(np.int64)
        self.mat += np.bincount(k, minlength=self.num_classes ** 2).reshape(self.num_classes, self.num_classes)

    def compute_iou(self):
        """Return per-class IoU and mean IoU."""
        intersection = np.diag(self.mat)
        union = self.mat.sum(axis=0) + self.mat.sum(axis=1) - intersection
        iou = np.divide(intersection, union, out=np.full_like(intersection, np.nan, dtype=np.float64), where=union != 0)
        miou = np.nanmean(iou)
        return iou, miou

    def reset(self):
        self.mat.fill(0)
