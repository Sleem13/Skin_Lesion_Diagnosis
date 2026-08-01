"""Grad-CAM generation and representative failure-case selection."""

from __future__ import annotations

import html
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as functional
from PIL import Image, ImageOps
from torch.utils.data import DataLoader
from torchvision import transforms  # type: ignore[import-untyped]

from skin_lesion.data import DomainTransforms, ManifestDataset, load_manifest
from skin_lesion.modeling import build_model


@dataclass(frozen=True)
class Representative:
    """One selected correct, incorrect, or fallback image."""

    path: str
    true_index: int
    predicted_index: int
    confidence: float
    selection: str


def target_layer_name(backbone: str) -> str:
    """Return a spatial final-convolution layer suitable for Grad-CAM."""
    if backbone == "resnet50":
        return "layer4.2"
    if backbone == "efficientnet_b0":
        return "features.8"
    raise ValueError(f"Unsupported backbone for Grad-CAM: {backbone}")


def generate_gradcam(
    model: nn.Module,
    image: torch.Tensor,
    target_index: int,
    layer_name: str,
) -> torch.Tensor:
    """Generate a normalized H-by-W Grad-CAM tensor for one model input."""
    activation: torch.Tensor | None = None
    gradient: torch.Tensor | None = None

    def save_gradient(value: torch.Tensor) -> None:
        nonlocal gradient
        gradient = value.detach()

    def capture_activation(
        module: nn.Module, inputs: tuple[Any, ...], output: torch.Tensor
    ) -> None:
        del module, inputs
        nonlocal activation
        activation = output
        output.register_hook(save_gradient)  # type: ignore[no-untyped-call]

    handle = model.get_submodule(layer_name).register_forward_hook(capture_activation)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():  # type: ignore[no-untyped-call]
            logits = model(image)
            logits[0, target_index].backward()
        if activation is None or gradient is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations and gradients.")
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = functional.relu((weights * activation.detach()).sum(dim=1, keepdim=True))
        cam = functional.interpolate(
            cam, size=image.shape[-2:], mode="bilinear", align_corners=False
        )[0, 0]
        minimum, maximum = cam.min(), cam.max()
        return torch.div(torch.sub(cam, minimum), torch.clamp_min(maximum - minimum, 1e-8))
    finally:
        handle.remove()


@torch.inference_mode()
def select_representatives(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    device: torch.device,
    class_count: int,
) -> list[Representative]:
    """Select confident correct and incorrect cases for each true class."""
    best_correct: dict[int, Representative] = {}
    least_confident_correct: dict[int, Representative] = {}
    best_incorrect: dict[int, Representative] = {}
    model.eval()
    for batch in loader:
        logits = model(batch["image"].to(device, non_blocking=True))
        probabilities = torch.softmax(logits, dim=1)
        confidences, predictions = probabilities.max(dim=1)
        for path, target, prediction, confidence in zip(
            batch["path"],
            batch["target"].tolist(),
            predictions.cpu().tolist(),
            confidences.cpu().tolist(),
            strict=True,
        ):
            candidate = Representative(
                path=str(path),
                true_index=int(target),
                predicted_index=int(prediction),
                confidence=float(confidence),
                selection="correct" if target == prediction else "incorrect",
            )
            if target == prediction:
                if target not in best_correct or confidence > best_correct[target].confidence:
                    best_correct[target] = candidate
                if (
                    target not in least_confident_correct
                    or confidence < least_confident_correct[target].confidence
                ):
                    least_confident_correct[target] = candidate
            elif target not in best_incorrect or confidence > best_incorrect[target].confidence:
                best_incorrect[target] = candidate

    selected: list[Representative] = []
    for class_index in range(class_count):
        if class_index not in best_correct:
            raise ValueError(
                f"No correct test prediction is available for class index {class_index}."
            )
        selected.append(best_correct[class_index])
        if class_index in best_incorrect:
            selected.append(best_incorrect[class_index])
        else:
            fallback = least_confident_correct[class_index]
            selected.append(
                Representative(
                    path=fallback.path,
                    true_index=fallback.true_index,
                    predicted_index=fallback.predicted_index,
                    confidence=fallback.confidence,
                    selection="lowest-confidence-correct-fallback",
                )
            )
    return selected


def _prepare_image(path: Path, image_size: int) -> tuple[Image.Image, torch.Tensor]:
    resize_size = int(image_size * 256 / 224)
    display_transform = transforms.Compose(
        [transforms.Resize(resize_size), transforms.CenterCrop(image_size)]
    )
    tensor_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    with Image.open(path) as source:
        display = display_transform(source.convert("RGB"))
    return display, tensor_transform(display).unsqueeze(0)


def overlay_gradcam(display: Image.Image, cam: torch.Tensor) -> Image.Image:
    """Blend a normalized Grad-CAM tensor over its display image."""
    values = (cam.detach().cpu().clamp(0, 1) * 255).to(torch.uint8).flatten().tolist()
    grayscale = Image.frombytes("L", (cam.shape[1], cam.shape[0]), bytes(values))
    heatmap = ImageOps.colorize(grayscale, black="#000046", white="#ff2800")
    return Image.blend(display.convert("RGB"), heatmap, alpha=0.42)


def _write_gallery_html(
    representatives: list[Representative], class_names: list[str], output_dir: Path
) -> None:
    rows: list[str] = []
    for index, representative in enumerate(representatives):
        filename = f"{index + 1:02d}_{representative.selection}.jpg"
        rows.append(
            "<tr>"
            f"<td>{html.escape(class_names[representative.true_index])}</td>"
            f"<td>{html.escape(representative.selection)}</td>"
            f"<td>{html.escape(class_names[representative.predicted_index])}</td>"
            f"<td>{representative.confidence:.3f}</td>"
            f'<td><img src="{html.escape(filename)}" width="224"></td>'
            "</tr>"
        )
    document = (
        """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Grad-CAM Gallery</title>
<style>
body{font-family:system-ui;margin:2rem}table{border-collapse:collapse}
td,th{border:1px solid #ccc;padding:.5rem}img{display:block}
</style>
</head><body><h1>Grad-CAM Representative Gallery</h1>
<p><strong>Research and education only. Not a diagnostic device.</strong></p>
<p>Heatmaps explain the predicted class. Fallback rows are used when a class has no incorrect
test prediction.</p>
<table><thead><tr><th>True class</th><th>Selection</th><th>Prediction</th>
<th>Confidence</th><th>Overlay</th></tr></thead>
<tbody>"""
        + "\n".join(rows)
        + "</tbody></table></body></html>\n"
    )
    (output_dir / "index.html").write_text(document, encoding="utf-8")


def generate_gallery(
    checkpoint_path: Path,
    data_root: Path,
    manifest_path: Path,
    output_dir: Path,
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 4,
) -> list[Representative]:
    """Select cases, generate Grad-CAM overlays, and write local gallery metadata."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    class_names = [str(name) for name in checkpoint["class_names"]]
    training_config = checkpoint["training_config"]
    # Phase 1/2 checkpoints predate explicit backbone metadata and were ResNet50-only.
    backbone = str(training_config.get("backbone", "resnet50"))
    image_size = int(training_config["image_size"])
    model = build_model(
        backbone,
        len(class_names),
        pretrained=False,
        dropout=float(training_config["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    entries = load_manifest(manifest_path)
    dataset = ManifestDataset(
        data_root,
        entries,
        "test",
        class_names,
        DomainTransforms(image_size, training=False),
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )
    representatives = select_representatives(model, loader, device, len(class_names))
    output_dir.mkdir(parents=True, exist_ok=True)
    layer_name = target_layer_name(backbone)
    model.eval()
    for index, representative in enumerate(representatives):
        display, tensor = _prepare_image(data_root / representative.path, image_size)
        cam = generate_gradcam(model, tensor.to(device), representative.predicted_index, layer_name)
        overlay = overlay_gradcam(display, cam)
        overlay.save(
            output_dir / f"{index + 1:02d}_{representative.selection}.jpg",
            quality=92,
        )
    metadata = {
        "checkpoint": str(checkpoint_path),
        "backbone": backbone,
        "target_layer": layer_name,
        "representatives": [asdict(item) for item in representatives],
    }
    (output_dir / "gallery.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    _write_gallery_html(representatives, class_names, output_dir)
    return representatives
