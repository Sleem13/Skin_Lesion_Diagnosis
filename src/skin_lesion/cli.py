"""Command-line entry point for reproducible project workflows."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import torch

from skin_lesion.audit import audit_dataset, write_manifest, write_summary
from skin_lesion.config import load_dataset_config
from skin_lesion.data import build_loaders, class_weights
from skin_lesion.interpretability import generate_gallery
from skin_lesion.losses import build_loss
from skin_lesion.modeling import build_model
from skin_lesion.split import assign_splits, split_counts
from skin_lesion.training import (
    evaluate,
    load_training_config,
    seed_everything,
    select_device,
    train_baseline,
    write_evaluation,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the project CLI parser."""
    parser = argparse.ArgumentParser(prog="skin-lesion")
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser("audit", help="Audit images and generate a split manifest.")
    audit.add_argument("--data-root", type=Path, required=True, help="Root of the class folders.")
    audit.add_argument(
        "--config", type=Path, default=Path("config/dataset.toml"), help="Dataset TOML config."
    )
    audit.add_argument(
        "--output-dir", type=Path, default=Path("data/processed"), help="Generated output folder."
    )
    audit.add_argument(
        "--allow-missing-classes",
        action="store_true",
        help="Return success even if configured classes are absent.",
    )

    train = subparsers.add_parser("train", help="Train and evaluate the ResNet50 baseline.")
    train.add_argument("--data-root", type=Path, default=Path("data/raw/isic2019-composite"))
    train.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    train.add_argument("--dataset-config", type=Path, default=Path("config/dataset.toml"))
    train.add_argument("--training-config", type=Path, default=Path("config/baseline.toml"))
    train.add_argument("--output-dir", type=Path, default=Path("artifacts/resnet50-baseline"))
    train.add_argument(
        "--smoke",
        action="store_true",
        help="Run one CPU-safe batch without downloading pretrained weights.",
    )

    interpret = subparsers.add_parser(
        "interpret", help="Generate a representative Grad-CAM gallery."
    )
    interpret.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/phase2-weighted-sampler/best_model.pt"),
    )
    interpret.add_argument("--data-root", type=Path, default=Path("data/raw/isic2019-composite"))
    interpret.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    interpret.add_argument("--output-dir", type=Path, default=Path("artifacts/gradcam-gallery"))
    interpret.add_argument("--batch-size", type=int, default=64)
    interpret.add_argument("--num-workers", type=int, default=4)

    compare = subparsers.add_parser(
        "compare-architecture",
        help="Compare unified predictions with a two-stage domain-routing proxy.",
    )
    compare.add_argument(
        "--checkpoint", type=Path, default=Path("artifacts/phase2-weighted-sampler/best_model.pt")
    )
    compare.add_argument("--data-root", type=Path, default=Path("data/raw/isic2019-composite"))
    compare.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    compare.add_argument("--dataset-config", type=Path, default=Path("config/dataset.toml"))
    compare.add_argument(
        "--training-config", type=Path, default=Path("config/phase2_weighted_sampler.toml")
    )
    compare.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/architecture-comparison")
    )
    return parser


def run_audit(args: argparse.Namespace) -> int:
    """Execute the audit subcommand."""
    config = load_dataset_config(args.config)
    records, summary = audit_dataset(args.data_root, config)
    assign_splits(records, config)
    summary["split_counts"] = split_counts(records)
    write_manifest(records, args.output_dir / "manifest.csv")
    write_summary(summary, args.output_dir / "audit_summary.json")
    print(json.dumps(summary, indent=2))
    if summary["missing_classes"] and not args.allow_missing_classes:
        print("Audit failed: one or more configured classes are missing.")
        return 2
    if summary["corrupt_images"] or summary["unclassified_images"]:
        print("Audit failed: corrupt or unclassified images require review.")
        return 3
    return 0


def run_train(args: argparse.Namespace) -> int:
    """Execute baseline training and final validation/test evaluation."""
    dataset_config = load_dataset_config(args.dataset_config)
    training_config = load_training_config(args.training_config)
    max_batches = None
    if args.smoke:
        training_config = replace(
            training_config,
            batch_size=2,
            num_workers=0,
            epochs_head=1,
            epochs_finetune=0,
            pretrained=False,
            use_amp=False,
            pin_memory=False,
        )
        max_batches = 1
    seed_everything(training_config.seed)
    device = select_device()
    print(f"Using device: {device}")
    if device.type == "cpu" and not args.smoke:
        print("Refusing full ResNet50 training on CPU; use --smoke or run on a CUDA host.")
        return 4

    loaders, entries, class_names = build_loaders(
        args.data_root,
        args.manifest,
        dataset_config,
        training_config.image_size,
        training_config.batch_size,
        training_config.num_workers,
        training_config.pin_memory and device.type == "cuda",
        training_config.sampling_strategy,
    )
    weights = class_weights(entries, class_names)
    model = build_model(
        training_config.backbone,
        len(class_names),
        training_config.pretrained,
        training_config.dropout,
    )
    checkpoint_path = train_baseline(
        model,
        loaders,
        class_names,
        weights,
        training_config,
        args.output_dir,
        device,
        max_batches,
    )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    criterion = build_loss(
        training_config.loss_name,
        weights.to(device),
        label_smoothing=training_config.label_smoothing,
        focal_gamma=training_config.focal_gamma,
    )
    for split in ("validation", "test"):
        loss, results = evaluate(model, loaders[split], criterion, device, class_names, max_batches)
        write_evaluation(results, args.output_dir, split)
        print(f"{split}: loss={loss:.4f}, macro_f1={results['overall'].aggregate['macro_f1']:.4f}")
    print(f"Best checkpoint: {checkpoint_path}")
    return 0


def run_interpret(args: argparse.Namespace) -> int:
    """Generate local Grad-CAM overlays from a trained checkpoint."""
    device = select_device()
    print(f"Using device: {device}")
    representatives = generate_gallery(
        args.checkpoint,
        args.data_root,
        args.manifest,
        args.output_dir,
        device,
        args.batch_size,
        args.num_workers,
    )
    print(f"Generated {len(representatives)} overlays in {args.output_dir}")
    return 0


def run_architecture_comparison(args: argparse.Namespace) -> int:
    """Evaluate unified inference against a deterministic domain-routing prototype."""
    dataset_config = load_dataset_config(args.dataset_config)
    training_config = load_training_config(args.training_config)
    seed_everything(training_config.seed)
    device = select_device()
    print(f"Using device: {device}")
    loaders, entries, class_names = build_loaders(
        args.data_root,
        args.manifest,
        dataset_config,
        training_config.image_size,
        training_config.batch_size,
        training_config.num_workers,
        training_config.pin_memory and device.type == "cuda",
        "shuffle",
    )
    weights = class_weights(entries, class_names)
    model = build_model(training_config.backbone, len(class_names), False, training_config.dropout)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    criterion = build_loss(
        training_config.loss_name,
        weights.to(device),
        label_smoothing=training_config.label_smoothing,
        focal_gamma=training_config.focal_gamma,
    )
    domains = [dataset_config.classes[name] for name in class_names]
    _, unified = evaluate(model, loaders["test"], criterion, device, class_names)
    _, hierarchical = evaluate(
        model, loaders["test"], criterion, device, class_names, class_domains=domains
    )
    write_evaluation(unified, args.output_dir, "unified_test")
    write_evaluation(hierarchical, args.output_dir, "hierarchical_proxy_test")
    comparison = {
        "prototype": "posterior domain aggregation followed by within-domain class routing",
        "unified_macro_f1": unified["overall"].aggregate["macro_f1"],
        "hierarchical_proxy_macro_f1": hierarchical["overall"].aggregate["macro_f1"],
        "selected_architecture": "unified",
        "rationale": (
            "Prefer the simpler unified head unless routing materially improves held-out macro F1."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "comparison.json").write_text(
        json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(comparison, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and dispatch a project command."""
    args = build_parser().parse_args(argv)
    if args.command == "audit":
        return run_audit(args)
    if args.command == "train":
        return run_train(args)
    if args.command == "interpret":
        return run_interpret(args)
    if args.command == "compare-architecture":
        return run_architecture_comparison(args)
    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
