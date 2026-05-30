"""OHEM CrossEntropy loss — focuses on hard examples."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class OhemCrossEntropy(nn.Module):
    """
    Online Hard Example Mining Cross Entropy loss.
    Only back-propagates the top-k hardest pixels (highest loss).
    Ignores the Void class (index 30).
    """

    def __init__(self, ignore_index=30, threshold=0.7, min_kept=100000):
        super().__init__()
        self.ignore_index = ignore_index
        self.threshold = threshold
        self.min_kept = min_kept
        self.criterion = nn.CrossEntropyLoss(ignore_index=ignore_index, reduction='none')

    def forward(self, pred, target):
        """
        Args:
            pred:   (N, C, H, W) logits
            target: (N, H, W) class indices
        """
        N, C, H, W = pred.shape
        loss = self.criterion(pred, target)  # (N, H, W)
        loss = loss.view(-1)

        # Filter out ignored pixels
        valid_mask = (target.view(-1) != self.ignore_index)
        loss = loss[valid_mask]

        if loss.numel() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)

        # Sort losses and keep hardest
        loss, _ = torch.sort(loss, descending=True)
        n_keep = max(min(self.min_kept, int(loss.numel() * (1 - self.threshold))), 1)

        if loss[n_keep - 1] > self.threshold:
            keep = loss >= self.threshold
            loss = loss[keep]
        else:
            loss = loss[:n_keep]

        return loss.mean()
