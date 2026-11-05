"""Calibration utilities (Phase 5).

Implements temperature scaling to calibrate model probability outputs.
Calibration is fit on the VALIDATION set only and evaluated on the test set.

Usage:
    from src.calibrate import TemperatureScaler, compute_ece

    scaler = TemperatureScaler()
    scaler.fit(model, val_loader, device)      # fits T on val set
    calibrated_probs = scaler.calibrate(logits)
    ece = compute_ece(calibrated_probs, labels)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


class TemperatureScaler(nn.Module):
    """Temperature scaling for model calibration (Guo et al., 2017).

    A single scalar T is learned by minimising NLL on the VALIDATION set.
    It is applied post-hoc: calibrated_logit = logit / T.

    Args:
        init_temperature: Starting temperature (1.0 = no scaling).
    """

    def __init__(self, init_temperature: float = 1.0) -> None:
        super().__init__()
        self.temperature = nn.Parameter(
            torch.tensor([init_temperature], dtype=torch.float32)
        )

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Scale logits by the learned temperature.

        Args:
            logits: Raw model output, shape (N, num_classes).

        Returns:
            Scaled logits, same shape.
        """
        return logits / self.temperature.clamp(min=1e-4)

    def calibrate(self, logits: torch.Tensor) -> torch.Tensor:
        """Return calibrated probabilities (softmax of scaled logits).

        Args:
            logits: Raw model output, shape (N, num_classes).

        Returns:
            Probabilities, shape (N, num_classes).
        """
        return F.softmax(self.forward(logits), dim=1)

    @torch.no_grad()
    def fit(
        self,
        model: nn.Module,
        val_loader: DataLoader,
        device: torch.device,
        lr: float = 0.01,
        max_iter: int = 50,
        amp_enabled: bool = False,
    ) -> float:
        """Fit the temperature scalar on the validation set.

        Minimises NLL on the validation set by optimising T.
        The model weights are NOT changed.

        Args:
            model: Trained model in eval mode.
            val_loader: Validation DataLoader.
            device: torch device.
            lr: Learning rate for the temperature optimiser.
            max_iter: Number of optimisation steps.
            amp_enabled: Use AMP for forward pass.

        Returns:
            Learned temperature value.
        """
        # Collect all logits and labels from the val set
        model.eval()
        all_logits: list[torch.Tensor] = []
        all_labels: list[torch.Tensor] = []

        for batch in val_loader:
            images = batch["image"].to(device)
            labels = batch["label"]
            with torch.no_grad():
                with torch.autocast(device_type=device.type, enabled=amp_enabled):
                    logits = model(images)
            all_logits.append(logits.cpu())
            all_labels.append(torch.as_tensor(labels))

        logits_all = torch.cat(all_logits)       # (N, C)
        labels_all = torch.cat(all_labels).long()  # (N,)

        # Optimise temperature
        self.to("cpu")
        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)
        criterion = nn.CrossEntropyLoss()

        def eval_step() -> torch.Tensor:
            optimizer.zero_grad()
            scaled = self.forward(logits_all)
            loss = criterion(scaled, labels_all)
            loss.backward()
            return loss

        optimizer.step(eval_step)

        learned_T = float(self.temperature.item())
        print(f"  [Calibration] Learned temperature: {learned_T:.4f}")
        return learned_T


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute Expected Calibration Error (ECE).

    Args:
        probs: Predicted probabilities, shape (N, num_classes).
        labels: True integer labels, shape (N,).
        n_bins: Number of confidence bins.

    Returns:
        ECE as a float in [0, 1]. Lower is better.
    """
    confidences = probs.max(axis=1)       # predicted confidence
    predictions = probs.argmax(axis=1)    # predicted class
    accuracies = (predictions == labels).astype(float)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for lo, hi in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        n_in_bin = mask.sum()
        if n_in_bin == 0:
            continue
        avg_confidence = confidences[mask].mean()
        avg_accuracy = accuracies[mask].mean()
        ece += (n_in_bin / len(labels)) * abs(avg_confidence - avg_accuracy)

    return float(ece)

