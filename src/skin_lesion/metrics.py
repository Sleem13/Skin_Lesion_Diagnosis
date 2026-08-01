"""Dependency-light multi-class metrics for overall and domain reporting."""

from __future__ import annotations

from dataclasses import dataclass


def _safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _binary_auc(labels: list[int], scores: list[float]) -> float | None:
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    ordered = sorted(zip(scores, labels, strict=True), key=lambda item: item[0])
    rank_sum = 0.0
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        average_rank = (index + 1 + end) / 2
        rank_sum += average_rank * sum(label for _, label in ordered[index:end])
        index = end
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


@dataclass(frozen=True)
class MetricsResult:
    """Serializable aggregate, per-class, and confusion-matrix metrics."""

    aggregate: dict[str, float | None]
    per_class: dict[str, dict[str, float | int | None]]
    confusion_matrix: list[list[int]]


def route_probabilities_by_domain(
    probabilities: list[list[float]], class_domains: list[str]
) -> list[list[float]]:
    """Apply a two-stage proxy: choose a domain, then classify only within that domain."""
    if not class_domains:
        raise ValueError("At least one class domain is required.")
    domains = list(dict.fromkeys(class_domains))
    routed: list[list[float]] = []
    for row in probabilities:
        if len(row) != len(class_domains):
            raise ValueError("Probability width must match the class-domain mapping.")
        domain_scores = {
            domain: sum(
                score
                for score, item_domain in zip(row, class_domains, strict=True)
                if item_domain == domain
            )
            for domain in domains
        }
        selected_domain = max(domains, key=domain_scores.__getitem__)
        masked = [
            score if domain == selected_domain else 0.0
            for score, domain in zip(row, class_domains, strict=True)
        ]
        total = sum(masked)
        routed.append([score / total for score in masked] if total else masked)
    return routed


def classification_metrics(
    targets: list[int],
    probabilities: list[list[float]],
    class_names: list[str],
) -> MetricsResult:
    """Compute PRD-required multi-class metrics from probabilities."""
    if not targets or len(targets) != len(probabilities):
        raise ValueError("Targets and probabilities must be non-empty and have equal length.")
    class_count = len(class_names)
    predictions = [max(range(class_count), key=row.__getitem__) for row in probabilities]
    matrix = [[0 for _ in range(class_count)] for _ in range(class_count)]
    for target, prediction in zip(targets, predictions, strict=True):
        matrix[target][prediction] += 1

    per_class: dict[str, dict[str, float | int | None]] = {}
    f1_scores: list[float] = []
    sensitivities: list[float] = []
    auc_values: list[float] = []
    total = len(targets)
    for index, name in enumerate(class_names):
        true_positive = matrix[index][index]
        false_negative = sum(matrix[index]) - true_positive
        false_positive = sum(row[index] for row in matrix) - true_positive
        true_negative = total - true_positive - false_negative - false_positive
        sensitivity = _safe_divide(true_positive, true_positive + false_negative)
        specificity = _safe_divide(true_negative, true_negative + false_positive)
        precision = _safe_divide(true_positive, true_positive + false_positive)
        f1 = _safe_divide(2 * precision * sensitivity, precision + sensitivity)
        support = true_positive + false_negative
        auc = _binary_auc(
            [int(target == index) for target in targets],
            [row[index] for row in probabilities],
        )
        if support > 0:
            f1_scores.append(f1)
            sensitivities.append(sensitivity)
        if auc is not None:
            auc_values.append(auc)
        per_class[name] = {
            "support": support,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "precision": precision,
            "f1": f1,
            "auroc_ovr": auc,
        }

    return MetricsResult(
        aggregate={
            "accuracy": sum(matrix[index][index] for index in range(class_count)) / total,
            "balanced_accuracy": sum(sensitivities) / len(sensitivities),
            "macro_f1": sum(f1_scores) / len(f1_scores),
            "macro_auroc_ovr": sum(auc_values) / len(auc_values) if auc_values else None,
            "samples": float(total),
        },
        per_class=per_class,
        confusion_matrix=matrix,
    )
