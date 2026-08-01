import csv
from pathlib import Path

import pytest
import torch
from PIL import Image

from skin_lesion.data import DomainTransforms, ManifestDataset, class_weights, load_manifest


def write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = ["path", "class_name", "domain", "status", "split"]
    with path.open("w", encoding="utf-8", newline="") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_manifest_dataset_loads_audited_image(tmp_path: Path) -> None:
    image_path = tmp_path / "train" / "A" / "one.jpg"
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (40, 30), "red").save(image_path)
    manifest_path = tmp_path / "manifest.csv"
    write_manifest(
        manifest_path,
        [
            {
                "path": "train/A/one.jpg",
                "class_name": "A",
                "domain": "isic",
                "status": "ok",
                "split": "train",
            }
        ],
    )

    entries = load_manifest(manifest_path)
    dataset = ManifestDataset(
        tmp_path, entries, "train", ["A"], DomainTransforms(32, training=False)
    )
    sample = dataset[0]

    assert sample["image"].shape == torch.Size([3, 32, 32])
    assert sample["target"] == 0
    assert class_weights(entries, ["A"]).item() == pytest.approx(1.0)


def test_domain_transforms_reject_unknown_domain() -> None:
    with pytest.raises(ValueError, match="Unsupported image domain"):
        DomainTransforms(32, training=False)(Image.new("RGB", (32, 32)), "unknown")
