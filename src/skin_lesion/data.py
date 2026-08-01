"""Manifest-driven PyTorch datasets and data loaders."""

from __future__ import annotations

import csv
import random
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler, WeightedRandomSampler
from torchvision import transforms  # type: ignore[import-untyped]

from skin_lesion.config import DatasetConfig

Split = Literal["train", "validation", "test"]


@dataclass(frozen=True)
class ManifestEntry:
    """A valid image selected from the Phase 0 manifest."""

    relative_path: str
    class_name: str
    domain: str
    split: Split


def load_manifest(path: Path) -> list[ManifestEntry]:
    """Load valid, split-assigned rows from a generated manifest."""
    entries: list[ManifestEntry] = []
    with path.open(encoding="utf-8", newline="") as manifest_file:
        for row in csv.DictReader(manifest_file):
            split = row["split"]
            if row["status"] != "ok" or split not in {"train", "validation", "test"}:
                continue
            entries.append(
                ManifestEntry(
                    relative_path=row["path"],
                    class_name=row["class_name"],
                    domain=row["domain"],
                    split=cast(Split, split),
                )
            )
    if not entries:
        raise ValueError(f"Manifest contains no valid split-assigned images: {path}")
    return entries


class DomainTransforms:
    """Apply domain-specific augmentation and shared ImageNet normalization."""

    def __init__(self, image_size: int, training: bool) -> None:
        normalization = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        evaluation = transforms.Compose(
            [
                transforms.Resize(int(image_size * 256 / 224)),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                normalization,
            ]
        )
        if not training:
            self.by_domain: dict[str, Callable[[Image.Image], torch.Tensor]] = {
                "isic": evaluation,
                "clinical": evaluation,
            }
            return

        self.by_domain = {
            "isic": transforms.Compose(
                [
                    transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomVerticalFlip(),
                    transforms.RandomRotation(25),
                    transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
                    transforms.ToTensor(),
                    normalization,
                ]
            ),
            "clinical": transforms.Compose(
                [
                    transforms.RandomResizedCrop(image_size, scale=(0.65, 1.0)),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomRotation(15),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
                    transforms.ToTensor(),
                    normalization,
                ]
            ),
        }

    def __call__(self, image: Image.Image, domain: str) -> torch.Tensor:
        """Transform an image according to its capture domain."""
        try:
            transform = self.by_domain[domain]
        except KeyError as error:
            raise ValueError(f"Unsupported image domain: {domain}") from error
        return transform(image)


class ManifestDataset(Dataset[dict[str, Any]]):
    """Load images using only paths and assignments from the audited manifest."""

    def __init__(
        self,
        root: Path,
        entries: list[ManifestEntry],
        split: Split,
        class_names: list[str],
        transform: DomainTransforms,
    ) -> None:
        self.root = root
        self.entries = [entry for entry in entries if entry.split == split]
        self.class_to_index = {name: index for index, name in enumerate(class_names)}
        self.transform = transform
        missing_labels = sorted(
            {entry.class_name for entry in self.entries} - self.class_to_index.keys()
        )
        if missing_labels:
            raise ValueError(f"Manifest contains unconfigured classes: {missing_labels}")
        if not self.entries:
            raise ValueError(f"Manifest contains no entries for split: {split}")

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> dict[str, Any]:
        entry = self.entries[index]
        image_path = self.root / Path(entry.relative_path)
        with Image.open(image_path) as image:
            tensor = self.transform(image.convert("RGB"), entry.domain)
        return {
            "image": tensor,
            "target": self.class_to_index[entry.class_name],
            "domain": entry.domain,
            "path": entry.relative_path,
        }


def class_weights(entries: list[ManifestEntry], class_names: list[str]) -> torch.Tensor:
    """Return inverse-frequency weights normalized to mean one for training rows."""
    counts = Counter(entry.class_name for entry in entries if entry.split == "train")
    missing = [name for name in class_names if counts[name] == 0]
    if missing:
        raise ValueError(f"Training split is missing classes: {missing}")
    total = sum(counts.values())
    weights = torch.tensor(
        [total / (len(class_names) * counts[name]) for name in class_names], dtype=torch.float32
    )
    return weights / weights.mean()


def seed_worker(worker_id: int) -> None:
    """Give each data-loader worker a deterministic random seed."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def build_loaders(
    data_root: Path,
    manifest_path: Path,
    dataset_config: DatasetConfig,
    image_size: int,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    sampling_strategy: str = "shuffle",
) -> tuple[dict[Split, DataLoader[dict[str, Any]]], list[ManifestEntry], list[str]]:
    """Create deterministic training, validation, and test loaders."""
    entries = load_manifest(manifest_path)
    class_names = list(dataset_config.classes)
    if sampling_strategy not in {"shuffle", "weighted"}:
        raise ValueError(f"Unsupported sampling strategy: {sampling_strategy}")
    generator = torch.Generator().manual_seed(dataset_config.seed)
    loaders: dict[Split, DataLoader[dict[str, Any]]] = {}
    for split in ("train", "validation", "test"):
        dataset = ManifestDataset(
            data_root,
            entries,
            split,
            class_names,
            DomainTransforms(image_size, training=split == "train"),
        )
        sampler: Sampler[int] | None = None
        if split == "train" and sampling_strategy == "weighted":
            counts = Counter(entry.class_name for entry in dataset.entries)
            sample_weights = [1.0 / counts[entry.class_name] for entry in dataset.entries]
            sampler = WeightedRandomSampler(
                sample_weights,
                num_samples=len(dataset),
                replacement=True,
                generator=generator,
            )
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=split == "train" and sampler is None,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=num_workers > 0,
            worker_init_fn=seed_worker,
            generator=generator,
        )
    return loaders, entries, class_names
