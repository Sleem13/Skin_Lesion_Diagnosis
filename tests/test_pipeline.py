import csv
from pathlib import Path

from PIL import Image

from skin_lesion.audit import ImageRecord, audit_dataset, write_manifest
from skin_lesion.config import DatasetConfig
from skin_lesion.split import assign_splits, split_counts


def make_config() -> DatasetConfig:
    return DatasetConfig(
        classes={"Class A": "isic", "Class B": "clinical"},
        image_extensions=frozenset({".png"}),
        validation_fraction=0.2,
        test_fraction=0.2,
        seed=42,
        near_duplicate_hamming_distance=0,
    )


def save_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (24, 16), color).save(path)


def test_audit_detects_duplicates_and_writes_manifest(tmp_path: Path) -> None:
    save_image(tmp_path / "Class A" / "one.png", (255, 0, 0))
    duplicate = tmp_path / "Class A" / "duplicate.png"
    duplicate.write_bytes((tmp_path / "Class A" / "one.png").read_bytes())
    save_image(tmp_path / "Class B" / "two.png", (0, 0, 255))

    records, summary = audit_dataset(tmp_path, make_config())
    assign_splits(records, make_config())
    manifest_path = tmp_path / "output" / "manifest.csv"
    write_manifest(records, manifest_path)

    assert summary["valid_images"] == 3
    assert summary["exact_duplicate_groups"] == 1
    duplicate_splits = {record.split for record in records if record.class_name == "Class A"}
    assert len(duplicate_splits) == 1
    with manifest_path.open(encoding="utf-8") as manifest_file:
        assert len(list(csv.DictReader(manifest_file))) == 3


def test_audit_reports_missing_and_unclassified_images(tmp_path: Path) -> None:
    save_image(tmp_path / "Class A" / "one.png", (1, 2, 3))
    save_image(tmp_path / "Unknown" / "mystery.png", (3, 2, 1))

    _, summary = audit_dataset(tmp_path, make_config())

    assert summary["missing_classes"] == ["Class B"]
    assert summary["unclassified_images"] == ["Unknown/mystery.png"]


def test_splitter_matches_requested_proportions_for_unique_images() -> None:
    records = [
        ImageRecord(path=f"Class A/{index}.png", class_name="Class A", domain="isic", status="ok")
        for index in range(100)
    ]

    assign_splits(records, make_config())

    counts = split_counts(records)
    assert counts["train"]["Class A"] == 60
    assert counts["validation"]["Class A"] == 20
    assert counts["test"]["Class A"] == 20
