"""Imbalance-aware classification losses."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as functional


class WeightedFocalLoss(nn.Module):
    """Multi-class focal loss with optional per-class alpha weights."""

    def __init__(self, class_weights: torch.Tensor, gamma: float = 2.0) -> None:
        super().__init__()
        if gamma < 0:
            raise ValueError("Focal-loss gamma cannot be negative.")
        self.class_weights: torch.Tensor
        self.register_buffer("class_weights", class_weights.detach().clone())
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return the mean focal loss for a batch."""
        cross_entropy = functional.cross_entropy(
            logits,
            targets,
            weight=self.class_weights,
            reduction="none",
        )
        target_probabilities = torch.softmax(logits, dim=1).gather(1, targets[:, None]).squeeze(1)
        modulation = (1.0 - target_probabilities).pow(self.gamma)
        return torch.mean(modulation * cross_entropy)


def build_loss(
    name: str,
    class_weights: torch.Tensor,
    label_smoothing: float = 0.0,
    focal_gamma: float = 2.0,
) -> nn.Module:
    """Construct a configured imbalance-aware training objective."""
    if name == "cross_entropy":
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    if name == "weighted_cross_entropy":
        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    if name == "weighted_focal":
        if label_smoothing:
            raise ValueError("Label smoothing is not supported with focal loss.")
        return WeightedFocalLoss(class_weights, gamma=focal_gamma)
    raise ValueError(f"Unsupported loss: {name}")
