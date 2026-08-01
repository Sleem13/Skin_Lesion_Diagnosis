"""Dataset discovery, integrity checks, and duplicate analysis."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from skin_lesion.config import DatasetConfig
from skin_lesion.hashing import BKTree, difference_hash, hamming_distance, sha256_file


@dataclass
class ImageRecord:
    """One auditable image manifest row."""

    path: str
    class_name: str
    domain: str
    status: str
    width: int | None = None
    height: int | None = None
    image_format: str | None = None
    sha256: str | None = None
    dhash: str | None = None
    exact_duplicate_group: str | None = None
    near_duplicate_group: str | None = None
    cross_class_duplicate: bool = False
    split: str | None = None


def _class_for_path(path: Path, root: Path, classes: dict[str, str]) -> str | None:
    relative_parts = path.relative_to(root).parts[:-1]
    matches = [part for part in relative_parts if part in classes]
    return matches[-1] if matches else None


def discover_images(root: Path, config: DatasetConfig) -> tuple[list[tuple[Path, str]], list[Path]]:
    """Find supported images and report files outside configured class folders."""
    discovered: list[tuple[Path, str]] = []
    unclassified: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in config.image_extensions:
            continue
        class_name = _class_for_path(path, root, config.classes)
        if class_name is None:
            unclassified.append(path)
        else:
            discovered.append((path, class_name))
    return discovered, unclassified


def inspect_image(path: Path, root: Path, class_name: str, domain: str) -> ImageRecord:
    """Verify an image and extract stable metadata and hashes."""
    relative_path = path.relative_to(root).as_posix()
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
            image_format = image.format
            perceptual_hash = difference_hash(image)
        return ImageRecord(
            path=relative_path,
            class_name=class_name,
            domain=domain,
            status="ok",
            width=width,
            height=height,
            image_format=image_format,
            sha256=sha256_file(path),
            dhash=f"{perceptual_hash:016x}",
        )
    except (OSError, UnidentifiedImageError, ValueError) as error:
        return ImageRecord(
            path=relative_path,
            class_name=class_name,
            domain=domain,
            status=f"corrupt:{type(error).__name__}",
        )


def assign_duplicate_groups(records: list[ImageRecord], radius: int) -> None:
    """Annotate exact and transitive perceptual duplicate groups in place."""
    valid_indices = [index for index, record in enumerate(records) if record.status == "ok"]
    exact: dict[str, list[int]] = defaultdict(list)
    for index in valid_indices:
        digest = records[index].sha256
        if digest is not None:
            exact[digest].append(index)

    for group_number, indices in enumerate(
        (indices for indices in exact.values() if len(indices) > 1), start=1
    ):
        group_id = f"exact-{group_number:05d}"
        classes = {records[index].class_name for index in indices}
        for index in indices:
            records[index].exact_duplicate_group = group_id
            records[index].cross_class_duplicate = len(classes) > 1

    # Use fixed representatives rather than transitive union. Perceptual distance is
    # not semantically transitive; chaining A~B~C can otherwise create giant false clusters.
    tree = BKTree()
    representative_groups: dict[int, list[int]] = {}
    for index in valid_indices:
        hash_text = records[index].dhash
        if hash_text is None:
            continue
        image_hash = int(hash_text, 16)
        matching_hashes = tree.query(image_hash, radius)
        if matching_hashes:
            representative = min(
                matching_hashes,
                key=lambda candidate: (hamming_distance(image_hash, candidate), candidate),
            )
            representative_groups[representative].append(index)
        else:
            tree.add(image_hash)
            representative_groups[image_hash] = [index]

    duplicate_groups = [indices for indices in representative_groups.values() if len(indices) > 1]
    duplicate_groups.sort(key=lambda indices: records[min(indices)].path)
    for group_number, indices in enumerate(duplicate_groups, start=1):
        group_id = f"near-{group_number:05d}"
        classes = {records[index].class_name for index in indices}
        for index in indices:
            records[index].near_duplicate_group = group_id
            records[index].cross_class_duplicate |= len(classes) > 1


def _cross_class_group_count(records: list[ImageRecord], attribute: str) -> int:
    grouped_classes: dict[str, set[str]] = defaultdict(set)
    for record in records:
        group_id = getattr(record, attribute)
        if group_id is not None:
            grouped_classes[group_id].add(record.class_name)
    return sum(len(classes) > 1 for classes in grouped_classes.values())


def build_summary(
    records: list[ImageRecord], config: DatasetConfig, unclassified: list[Path], root: Path
) -> dict[str, Any]:
    """Build a JSON-serializable audit summary."""
    valid = [record for record in records if record.status == "ok"]
    counts = Counter(record.class_name for record in valid)
    domain_counts = Counter(record.domain for record in valid)
    missing = sorted(set(config.classes) - set(counts))
    return {
        "dataset_root": str(root.resolve()),
        "total_discovered": len(records),
        "valid_images": len(valid),
        "corrupt_images": len(records) - len(valid),
        "unclassified_images": [path.relative_to(root).as_posix() for path in unclassified],
        "class_counts": {name: counts.get(name, 0) for name in config.classes},
        "domain_counts": dict(sorted(domain_counts.items())),
        "missing_classes": missing,
        "exact_duplicate_groups": len(
            {record.exact_duplicate_group for record in valid if record.exact_duplicate_group}
        ),
        "near_duplicate_groups": len(
            {record.near_duplicate_group for record in valid if record.near_duplicate_group}
        ),
        "cross_class_duplicate_images": sum(record.cross_class_duplicate for record in valid),
        "exact_cross_class_groups": _cross_class_group_count(valid, "exact_duplicate_group"),
        "near_cross_class_groups": _cross_class_group_count(valid, "near_duplicate_group"),
        "largest_near_duplicate_group": max(
            Counter(
                record.near_duplicate_group
                for record in valid
                if record.near_duplicate_group is not None
            ).values(),
            default=0,
        ),
    }


def write_manifest(records: list[ImageRecord], path: Path) -> None:
    """Write records to CSV using stable column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(ImageRecord.__dataclass_fields__)
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(asdict(record) for record in records)


def write_summary(summary: dict[str, Any], path: Path) -> None:
    """Write human-readable JSON summary output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def audit_dataset(root: Path, config: DatasetConfig) -> tuple[list[ImageRecord], dict[str, Any]]:
    """Run the complete Phase 0 image audit."""
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist or is not a directory: {root}")
    discovered, unclassified = discover_images(root, config)
    records = [
        inspect_image(path, root, class_name, config.classes[class_name])
        for path, class_name in discovered
    ]
    assign_duplicate_groups(records, config.near_duplicate_hamming_distance)
    return records, build_summary(records, config, unclassified, root)
