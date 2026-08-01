"""Transfer-learning model construction and staged unfreezing."""

from __future__ import annotations

from typing import cast

import torch.nn as nn
from torchvision.models import (  # type: ignore[import-untyped]
    EfficientNet_B0_Weights,
    ResNet50_Weights,
    efficientnet_b0,
    resnet50,
)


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


def build_efficientnet_b0(
    num_classes: int, pretrained: bool = True, dropout: float = 0.2
) -> nn.Module:
    """Create EfficientNet-B0 with a task-specific classification head."""
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = cast(nn.Module, efficientnet_b0(weights=weights))
    original_head = model.get_submodule("classifier")
    linear_layers = [module for module in original_head.modules() if isinstance(module, nn.Linear)]
    if not linear_layers:
        raise TypeError("Expected the EfficientNet-B0 classifier to contain a linear layer.")
    model.add_module(
        "classifier",
        nn.Sequential(nn.Dropout(p=dropout), nn.Linear(linear_layers[-1].in_features, num_classes)),
    )
    return model


def build_model(
    backbone: str, num_classes: int, pretrained: bool = True, dropout: float = 0.2
) -> nn.Module:
    """Build a supported transfer-learning backbone."""
    if backbone == "resnet50":
        return build_resnet50(num_classes, pretrained, dropout)
    if backbone == "efficientnet_b0":
        return build_efficientnet_b0(num_classes, pretrained, dropout)
    raise ValueError(f"Unsupported backbone: {backbone}")


def classification_head_name(model: nn.Module) -> str:
    """Return the registered head name for a supported backbone."""
    child_names = dict(model.named_children())
    if "fc" in child_names:
        return "fc"
    if "classifier" in child_names:
        return "classifier"
    raise TypeError("Model does not expose a supported classification head.")


def freeze_backbone(model: nn.Module) -> None:
    """Freeze all parameters except the classification head."""
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.get_submodule(classification_head_name(model)).parameters():
        parameter.requires_grad = True


def unfreeze_final_stage(model: nn.Module) -> None:
    """Unfreeze the final feature stage and classification head."""
    freeze_backbone(model)
    for module_name in fine_tune_module_names(model):
        for parameter in model.get_submodule(module_name).parameters():
            parameter.requires_grad = True


def fine_tune_module_names(model: nn.Module) -> tuple[str, ...]:
    """Return final-stage modules to train for each supported backbone."""
    child_names = dict(model.named_children())
    head_name = classification_head_name(model)
    if "layer4" in child_names:
        return ("layer4", head_name)
    if "features" in child_names:
        return ("features.7", "features.8", head_name)
    raise TypeError("Model does not expose a supported final feature stage.")


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Return only parameters that the current training stage may update."""
    return [parameter for parameter in model.parameters() if parameter.requires_grad]
