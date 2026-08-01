"""Transfer-learning model construction and staged unfreezing."""

from __future__ import annotations

from typing import cast

import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50  # type: ignore[import-untyped]


def build_resnet50(num_classes: int, pretrained: bool = True, dropout: float = 0.2) -> nn.Module:
    """Create a ResNet50 with a task-specific classification head."""
    weights = ResNet50_Weights.DEFAULT if pretrained else None
    model = cast(nn.Module, resnet50(weights=weights))
    original_head = model.get_submodule("fc")
    if not isinstance(original_head, nn.Linear):
        raise TypeError("Expected the ResNet50 classification head to be linear.")
    model.add_module(
        "fc",
        nn.Sequential(nn.Dropout(p=dropout), nn.Linear(original_head.in_features, num_classes)),
    )
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Freeze all parameters except the classification head."""
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.get_submodule("fc").parameters():
        parameter.requires_grad = True


def unfreeze_final_stage(model: nn.Module) -> None:
    """Unfreeze ResNet layer4 and the classification head for fine-tuning."""
    freeze_backbone(model)
    for parameter in model.get_submodule("layer4").parameters():
        parameter.requires_grad = True


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Return only parameters that the current training stage may update."""
    return [parameter for parameter in model.parameters() if parameter.requires_grad]
