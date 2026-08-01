import pytest

from skin_lesion.metrics import classification_metrics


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
