import pytest

from skin_lesion.modeling import (
    build_model,
    classification_head_name,
    fine_tune_module_names,
    freeze_backbone,
    trainable_parameters,
    unfreeze_final_stage,
)


@pytest.mark.parametrize(
    ("backbone", "head", "final_stage"),
    [
        ("resnet50", "fc", "layer4"),
        ("efficientnet_b0", "classifier", "features.7"),
    ],
)
def test_supported_models_expose_staged_training_modules(
    backbone: str, head: str, final_stage: str
) -> None:
    model = build_model(backbone, num_classes=14, pretrained=False)

    freeze_backbone(model)
    frozen_trainable = sum(parameter.numel() for parameter in trainable_parameters(model))
    unfreeze_final_stage(model)
    fine_tune_trainable = sum(parameter.numel() for parameter in trainable_parameters(model))

    assert classification_head_name(model) == head
    assert final_stage in fine_tune_module_names(model)
    assert fine_tune_trainable > frozen_trainable > 0


def test_model_factory_rejects_unknown_backbone() -> None:
    with pytest.raises(ValueError, match="Unsupported backbone"):
        build_model("unknown", num_classes=14, pretrained=False)
