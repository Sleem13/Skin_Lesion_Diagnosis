"""Configuration loading and validation."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetConfig:
    """Validated settings for dataset auditing and splitting."""

    classes: dict[str, str]
    image_extensions: frozenset[str]
    validation_fraction: float
    test_fraction: float
    seed: int
    near_duplicate_hamming_distance: int

    @property
    def train_fraction(self) -> float:
        """Return the fraction reserved for training."""
        return 1.0 - self.validation_fraction - self.test_fraction


def load_dataset_config(path: Path) -> DatasetConfig:
    """Load a dataset TOML file and reject unsafe split settings."""
    with path.open("rb") as config_file:
        raw = tomllib.load(config_file)

    dataset = raw["dataset"]
    classes = raw["classes"]
    config = DatasetConfig(
        classes={str(name): str(domain) for name, domain in classes.items()},
        image_extensions=frozenset(str(ext).lower() for ext in dataset["image_extensions"]),
        validation_fraction=float(dataset["validation_fraction"]),
        test_fraction=float(dataset["test_fraction"]),
        seed=int(dataset["seed"]),
        near_duplicate_hamming_distance=int(dataset["near_duplicate_hamming_distance"]),
    )
    if not config.classes:
        raise ValueError("At least one class must be configured.")
    if config.train_fraction <= 0:
        raise ValueError("Validation and test fractions must sum to less than 1.")
    if min(config.validation_fraction, config.test_fraction) < 0:
        raise ValueError("Split fractions cannot be negative.")
    if not 0 <= config.near_duplicate_hamming_distance <= 64:
        raise ValueError("Near-duplicate Hamming distance must be between 0 and 64.")
    return config
