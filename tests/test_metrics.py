import pytest

from skin_lesion.metrics import classification_metrics, route_probabilities_by_domain


def test_metrics_are_perfect_for_perfect_predictions() -> None:
    result = classification_metrics(
        targets=[0, 0, 1, 1],
        probabilities=[[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8]],
        class_names=["A", "B"],
    )

    assert result.aggregate["accuracy"] == pytest.approx(1.0)
    assert result.aggregate["macro_f1"] == pytest.approx(1.0)
    assert result.aggregate["macro_auroc_ovr"] == pytest.approx(1.0)
    assert result.per_class["A"]["specificity"] == pytest.approx(1.0)
    assert result.confusion_matrix == [[2, 0], [0, 2]]


def test_metrics_handle_unobserved_class() -> None:
    result = classification_metrics(
        targets=[0, 0],
        probabilities=[[0.8, 0.2], [0.7, 0.3]],
        class_names=["A", "B"],
    )

    assert result.per_class["B"]["support"] == 0
    assert result.per_class["B"]["auroc_ovr"] is None
    assert result.aggregate["macro_f1"] == pytest.approx(1.0)


def test_domain_routing_masks_classes_outside_selected_domain() -> None:
    routed = route_probabilities_by_domain(
        probabilities=[[0.30, 0.25, 0.45], [0.10, 0.15, 0.75]],
        class_domains=["isic", "isic", "clinical"],
    )

    assert routed[0] == pytest.approx([0.30 / 0.55, 0.25 / 0.55, 0.0])
    assert routed[1] == pytest.approx([0.0, 0.0, 1.0])
