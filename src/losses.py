"""Loss functions for knee OA grading.

Supports three loss types (controlled by config):
  - cross_entropy:          plain CE, no class weights (baseline)
  - weighted_cross_entropy: CE with inverse-frequency class weights
  - focal:                  focal loss for hard-example mining

Class weights are always computed from the TRAINING set only.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal Loss (Lin et al., 2017) for class imbalance.

    Down-weights well-classified examples so the model focuses on
    hard cases. Useful when rare classes are being ignored.

    Args:
        gamma: Focusing parameter (higher = more focus on hard examples).
        weight: Optional per-class weights (tensor of shape [num_classes]).
    """

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal loss.

        Args:
            logits: Model output, shape (batch, num_classes).
            targets: Ground-truth labels, shape (batch,).

        Returns:
            Scalar loss.
        """
        ce_loss = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce_loss)  # probability of correct class
        focal = ((1 - pt) ** self.gamma) * ce_loss
        return focal.mean()


def create_loss(cfg: dict, class_weights: torch.Tensor | None = None) -> nn.Module:
    """Create a loss function from the experiment config.

    Args:
        cfg: Experiment config dict with a 'loss' section.
        class_weights: Tensor of shape (num_classes,) computed from
                       the TRAINING set. Only used when the loss type
                       requires it.

    Returns:
        A PyTorch loss module.
    """
    loss_cfg = cfg.get("loss", {})
    loss_name = loss_cfg.get("name", "cross_entropy")

    if loss_name == "cross_entropy":
        # Plain CE — no class weights (for baselines)
        return nn.CrossEntropyLoss()

    elif loss_name == "weighted_cross_entropy":
        # CE with class weights computed from training set
        if class_weights is None:
            raise ValueError(
                "weighted_cross_entropy requires class_weights from the training set"
            )
        return nn.CrossEntropyLoss(weight=class_weights)

    elif loss_name == "focal":
        gamma = loss_cfg.get("focal_gamma", 2.0)
        return FocalLoss(gamma=gamma, weight=class_weights)

    else:
        raise ValueError(f"Unknown loss: {loss_name}. Use: cross_entropy, weighted_cross_entropy, focal")
