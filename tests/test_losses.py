import pytest
import torch
import torch.nn.functional as functional

from skin_lesion.losses import WeightedFocalLoss, build_loss


def test_focal_gamma_zero_matches_weighted_cross_entropy() -> None:
    logits = torch.tensor([[2.0, -1.0], [-0.5, 1.5]])
    targets = torch.tensor([0, 1])
    weights = torch.tensor([0.7, 1.3])

    focal = WeightedFocalLoss(weights, gamma=0)(logits, targets)
    expected = functional.cross_entropy(logits, targets, weight=weights, reduction="none").mean()

    assert focal.item() == pytest.approx(expected.item())


def test_focal_loss_downweights_easy_examples() -> None:
    weights = torch.ones(2)
    easy_logits = torch.tensor([[6.0, -6.0]])
    hard_logits = torch.tensor([[0.1, -0.1]])
    target = torch.tensor([0])
    loss = WeightedFocalLoss(weights, gamma=2)

    assert loss(easy_logits, target) < loss(hard_logits, target)


def test_loss_factory_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="Unsupported loss"):
        build_loss("unknown", torch.ones(2))


def test_unweighted_cross_entropy_ignores_class_weights() -> None:
    logits = torch.tensor([[1.0, -1.0]])
    targets = torch.tensor([0])

    actual = build_loss("cross_entropy", torch.tensor([100.0, 0.01]))(logits, targets)
    expected = functional.cross_entropy(logits, targets)

    assert actual.item() == pytest.approx(expected.item())
