"""Leakage-resistant dataset splitting."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict

from skin_lesion.audit import ImageRecord
from skin_lesion.config import DatasetConfig


def _stable_tiebreaker(group_id: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{group_id}".encode()).hexdigest()


def _assignment_cost(
    split: str,
    group_counts: Counter[str],
    targets: dict[str, dict[str, float]],
    assigned: dict[str, Counter[str]],
    class_totals: Counter[str],
) -> tuple[float, int]:
    error_delta = 0.0
    for class_name, addition in group_counts.items():
        target = targets[split][class_name]
        current = assigned[split][class_name]
        scale = max(class_totals[class_name], 1)
        previous_error = ((current - target) / scale) ** 2
        next_error = ((current + addition - target) / scale) ** 2
        error_delta += next_error - previous_error
    return error_delta, ("train", "validation", "test").index(split)


def assign_splits(records: list[ImageRecord], config: DatasetConfig) -> None:
    """Assign duplicate-aware, approximately stratified splits in place.

    Perceptual duplicate groups are indivisible. A deterministic greedy objective
    minimizes class-level deviation from the requested proportions.
    """
    groups: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        if record.status != "ok":
            continue
        group_id = (
            record.near_duplicate_group or record.exact_duplicate_group or f"item:{record.path}"
        )
        groups[group_id].append(index)

    class_totals = Counter(record.class_name for record in records if record.status == "ok")
    fractions = {
        "train": config.train_fraction,
        "validation": config.validation_fraction,
        "test": config.test_fraction,
    }
    targets = {
        split: {name: total * fraction for name, total in class_totals.items()}
        for split, fraction in fractions.items()
    }
    assigned: dict[str, Counter[str]] = {split: Counter() for split in fractions}

    ordered_groups = sorted(
        groups.items(),
        key=lambda item: (-len(item[1]), _stable_tiebreaker(item[0], config.seed)),
    )
    for _, indices in ordered_groups:
        group_counts = Counter(records[index].class_name for index in indices)
        selected_split = min(
            fractions,
            key=lambda split: _assignment_cost(
                split, group_counts, targets, assigned, class_totals
            ),
        )
        for index in indices:
            records[index].split = selected_split
        assigned[selected_split].update(group_counts)


def split_counts(records: list[ImageRecord]) -> dict[str, dict[str, int]]:
    """Return nested split/class counts for reporting."""
    result: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        if record.split is not None:
            result[record.split][record.class_name] += 1
    return {split: dict(sorted(counts.items())) for split, counts in sorted(result.items())}
