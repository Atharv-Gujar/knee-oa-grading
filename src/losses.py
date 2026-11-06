"""Loss functions for knee OA grading.

Supports four loss types (controlled by config):
  - cross_entropy:          plain CE, no class weights (baseline)
  - weighted_cross_entropy: CE with inverse-frequency class weights
  - focal:                  focal loss for hard-example mining
  - corn:                   CORN ordinal loss (Shi et al., 2021)
                            Requires model.num_classes = K-1 (rank boundaries).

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


class CORNLoss(nn.Module):
    """CORN: Conditional Ordinal Rank Networks (Shi et al., 2021).

    Trains K-1 binary rank classifiers conditionally: rank-r classifier
    is trained only on samples where label >= r. This encourages each
    boundary to be learnt from the informative subset.

    The model head must output K-1 logits (one per rank boundary).
    Prediction: grade = sum(sigmoid(logits) > 0.5) over ranks.

    Reference: Shi et al., "Deep Neural Networks for Rank Consistent
    Ordinal Regression based on Conditional Probabilities", 2021.

    Args:
        num_classes: Number of ordinal classes K (e.g. 5 for KL 0-4).
                     The model is expected to output K-1 logits.
    """

    def __init__(self, num_classes: int = 5) -> None:
        super().__init__()
        self.num_ranks = num_classes - 1  # K-1 rank boundaries

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute CORN loss.

        Args:
            logits: Shape (B, K-1) — raw scores for each rank boundary.
            targets: Shape (B,) — ordinal labels in {0, ..., K-1}.

        Returns:
            Scalar loss averaged over rank boundaries.
        """
        loss_sum = torch.tensor(0.0, device=logits.device)
        for r in range(self.num_ranks):
            # Conditional subset: samples where label >= r
            mask = targets >= r
            if mask.sum() == 0:
                continue
            logit_r = logits[mask, r]
            # Binary target: 1 if label > r, 0 if label == r
            label_r = (targets[mask] > r).float()
            loss_sum = loss_sum + F.binary_cross_entropy_with_logits(logit_r, label_r)
        return loss_sum / self.num_ranks


def corn_predict(logits: torch.Tensor) -> torch.Tensor:
    """Convert CORN logits to ordinal grade predictions.

    CORN prediction uses the conditional probability chain rule (Shi et al., 2021):
        P(y > r) = P(y > 0) * P(y > 1 | y >= 1) * ... * P(y > r | y >= r)
                 = σ(logit_0) * σ(logit_1) * ... * σ(logit_r)

    This cumulative product is computed via torch.cumprod. Each factor is the
    conditional probability estimated by the r-th binary classifier during training.

    Args:
        logits: Shape (B, K-1) — raw rank-boundary scores from the model head.

    Returns:
        Shape (B,) — predicted grade in {0, ..., K-1}:
            grade = number of thresholds r where P(y > r) > 0.5
    """
    probs = torch.sigmoid(logits)              # (B, K-1) conditional probs
    cum_probs = torch.cumprod(probs, dim=1)    # (B, K-1) P(y > r) via chain rule
    return (cum_probs > 0.5).sum(dim=1).long() # grade = count of exceeded thresholds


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

    elif loss_name == "corn":
        # CORN ordinal loss (Shi et al., 2021).
        # Expects model output of shape (B, num_classes-1) — one logit per rank boundary.
        # num_classes is taken from cfg['model']['num_classes'] + 1 (since the head
        # outputs K-1 units for K classes).
        num_classes = cfg.get("model", {}).get("num_classes", 4) + 1  # K = (K-1 head) + 1
        return CORNLoss(num_classes=num_classes)

    else:
        raise ValueError(f"Unknown loss: {loss_name}. Use: cross_entropy, weighted_cross_entropy, focal, corn")
