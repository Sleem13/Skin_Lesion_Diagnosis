import torch
import torch.nn as nn

from skin_lesion.interpretability import generate_gradcam, target_layer_name


class TinyClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(4, 2)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        features = self.features(image)
        return self.classifier(self.pool(features).flatten(1))


def test_gradcam_returns_normalized_input_sized_map() -> None:
    model = TinyClassifier().eval()
    image = torch.randn(1, 3, 16, 16)

    cam = generate_gradcam(model, image, target_index=0, layer_name="features.0")

    assert cam.shape == torch.Size([16, 16])
    assert float(cam.min()) >= 0
    assert float(cam.max()) <= 1


def test_target_layers_are_defined_for_supported_backbones() -> None:
    assert target_layer_name("resnet50") == "layer4.2"
    assert target_layer_name("efficientnet_b0") == "features.8"
