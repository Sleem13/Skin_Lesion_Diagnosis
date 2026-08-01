"""Single-image inference helpers shared by interactive research interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms  # type: ignore[import-untyped]

from skin_lesion.interpretability import generate_gradcam, overlay_gradcam, target_layer_name
from skin_lesion.modeling import build_model


@dataclass(frozen=True)
class ImagePrediction:
    """Serializable prediction details plus display-ready images."""

    class_names: tuple[str, ...]
    class_domains: tuple[str, ...]
    probabilities: tuple[float, ...]
    domain_probabilities: dict[str, float]
    predicted_index: int
    original: Image.Image
    gradcam: Image.Image

    @property
    def predicted_class(self) -> str:
        """Return the top-scoring class label."""
        return self.class_names[self.predicted_index]

    @property
    def predicted_domain(self) -> str:
        """Return the capture domain associated with the predicted class."""
        return self.class_domains[self.predicted_index]

    @property
    def confidence(self) -> float:
        """Return the top softmax score; this is not calibrated reliability."""
        return self.probabilities[self.predicted_index]


def select_device(prefer_cuda: bool = True) -> torch.device:
    """Select CUDA when requested and available, otherwise CPU."""
    return torch.device("cuda" if prefer_cuda and torch.cuda.is_available() else "cpu")


def load_checkpoint_model(
    checkpoint_path: Path, device: torch.device
) -> tuple[nn.Module, tuple[str, ...], dict[str, Any]]:
    """Load the selected ResNet50 checkpoint and its training metadata."""
    checkpoint = cast(
        dict[str, Any], torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    class_names = tuple(str(name) for name in checkpoint["class_names"])
    training_config = cast(dict[str, Any], checkpoint["training_config"])
    backbone = str(training_config.get("backbone", "resnet50"))
    model = build_model(
        backbone,
        len(class_names),
        pretrained=False,
        dropout=float(training_config["dropout"]),
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, class_names, training_config


def prepare_image(image: Image.Image, image_size: int) -> tuple[Image.Image, torch.Tensor]:
    """Apply the evaluation resize/crop and ImageNet normalization."""
    display_transform = transforms.Compose(
        [
            transforms.Resize(int(image_size * 256 / 224)),
            transforms.CenterCrop(image_size),
        ]
    )
    tensor_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    display = cast(Image.Image, display_transform(image.convert("RGB")))
    tensor = cast(torch.Tensor, tensor_transform(display)).unsqueeze(0)
    return display, tensor


def predict_image(
    model: nn.Module,
    image: Image.Image,
    class_names: tuple[str, ...],
    class_domains: tuple[str, ...],
    device: torch.device,
    image_size: int,
) -> ImagePrediction:
    """Run class inference, domain aggregation, and predicted-class Grad-CAM."""
    if len(class_names) != len(class_domains):
        raise ValueError("Every class must have one domain mapping.")
    display, tensor = prepare_image(image, image_size)
    device_tensor = tensor.to(device)
    with torch.inference_mode():
        probabilities_tensor = torch.softmax(model(device_tensor), dim=1)[0].cpu()
    probabilities = tuple(float(value) for value in probabilities_tensor.tolist())
    predicted_index = max(range(len(probabilities)), key=probabilities.__getitem__)
    domain_probabilities: dict[str, float] = {}
    for probability, domain in zip(probabilities, class_domains, strict=True):
        domain_probabilities[domain] = domain_probabilities.get(domain, 0.0) + probability
    backbone = "resnet50" if "layer4" in dict(model.named_children()) else "efficientnet_b0"
    cam = generate_gradcam(
        model,
        device_tensor,
        predicted_index,
        target_layer_name(backbone),
    )
    return ImagePrediction(
        class_names=class_names,
        class_domains=class_domains,
        probabilities=probabilities,
        domain_probabilities=domain_probabilities,
        predicted_index=predicted_index,
        original=display,
        gradcam=overlay_gradcam(display, cam),
    )
