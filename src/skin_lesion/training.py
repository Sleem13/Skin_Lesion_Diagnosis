"""Transfer-learning, evaluation, and artifact writing."""

from __future__ import annotations

import csv
import json
import random
import tomllib
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from skin_lesion.data import Split
from skin_lesion.losses import build_loss
from skin_lesion.metrics import MetricsResult, classification_metrics, route_probabilities_by_domain
from skin_lesion.modeling import (
    classification_head_name,
    fine_tune_module_names,
    freeze_backbone,
    trainable_parameters,
    unfreeze_final_stage,
)


@dataclass(frozen=True)
class TrainingConfig:
    """Baseline training hyperparameters loaded from TOML."""

    seed: int
    image_size: int
    batch_size: int
    num_workers: int
    epochs_head: int
    epochs_finetune: int
    learning_rate_head: float
    learning_rate_finetune: float
    weight_decay: float
    label_smoothing: float
    use_amp: bool
    pin_memory: bool
    pretrained: bool
    dropout: float
    loss_name: str
    focal_gamma: float
    sampling_strategy: str
    backbone: str


def load_training_config(path: Path) -> TrainingConfig:
    """Load baseline configuration and validate supported architecture settings."""
    with path.open("rb") as config_file:
        raw = tomllib.load(config_file)
    training, model, loss = raw["training"], raw["model"], raw["loss"]
    if model["backbone"] not in {"resnet50", "efficientnet_b0"}:
        raise ValueError(f"Unsupported backbone: {model['backbone']}")
    config = TrainingConfig(
        seed=int(training["seed"]),
        image_size=int(training["image_size"]),
        batch_size=int(training["batch_size"]),
        num_workers=int(training["num_workers"]),
        epochs_head=int(training["epochs_head"]),
        epochs_finetune=int(training["epochs_finetune"]),
        learning_rate_head=float(training["learning_rate_head"]),
        learning_rate_finetune=float(training["learning_rate_finetune"]),
        weight_decay=float(training["weight_decay"]),
        label_smoothing=float(training["label_smoothing"]),
        use_amp=bool(training["use_amp"]),
        pin_memory=bool(training["pin_memory"]),
        pretrained=bool(model["pretrained"]),
        dropout=float(model["dropout"]),
        loss_name=str(loss["name"]),
        focal_gamma=float(loss["focal_gamma"]),
        sampling_strategy=str(training["sampling_strategy"]),
        backbone=str(model["backbone"]),
    )
    if min(config.batch_size, config.image_size) <= 0:
        raise ValueError("Image and batch sizes must be positive.")
    if min(config.epochs_head, config.epochs_finetune) < 0:
        raise ValueError("Epoch counts cannot be negative.")
    if config.sampling_strategy not in {"shuffle", "weighted"}:
        raise ValueError(f"Unsupported sampling strategy: {config.sampling_strategy}")
    return config


def seed_everything(seed: int) -> None:
    """Seed Python and PyTorch and request deterministic CUDA operations."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_device() -> torch.device:
    """Prefer CUDA while retaining a documented CPU fallback."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _move_batch(batch: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    images = batch["image"].to(device, non_blocking=True)
    targets = batch["target"].to(device, non_blocking=True)
    return images, targets


def run_training_epoch(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.GradScaler,
    amp_enabled: bool,
    trainable_module_names: tuple[str, ...],
    max_batches: int | None = None,
) -> float:
    """Train for one epoch and return sample-weighted mean loss."""
    # Keep frozen BatchNorm running statistics fixed during transfer learning.
    model.eval()
    for module_name in trainable_module_names:
        model.get_submodule(module_name).train()
    total_loss, total_samples = 0.0, 0
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images, targets = _move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        context = (
            torch.autocast(device_type=device.type, enabled=True) if amp_enabled else nullcontext()
        )
        with context:
            logits = model(images)
            loss = criterion(logits, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        batch_size = targets.size(0)
        total_loss += loss.detach().item() * batch_size
        total_samples += batch_size
    return total_loss / max(total_samples, 1)


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    criterion: nn.Module,
    device: torch.device,
    class_names: list[str],
    max_batches: int | None = None,
    class_domains: list[str] | None = None,
) -> tuple[float, dict[str, MetricsResult]]:
    """Evaluate overall and separately for each image domain."""
    model.eval()
    losses, sample_count = 0.0, 0
    targets_by_scope: dict[str, list[int]] = {"overall": []}
    probabilities_by_scope: dict[str, list[list[float]]] = {"overall": []}
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images, targets = _move_batch(batch, device)
        logits = model(images)
        loss = criterion(logits, targets)
        probabilities = torch.softmax(logits, dim=1).cpu().tolist()
        if class_domains is not None:
            probabilities = route_probabilities_by_domain(probabilities, class_domains)
        target_values = targets.cpu().tolist()
        domains = list(batch["domain"])
        batch_size = len(target_values)
        losses += loss.item() * batch_size
        sample_count += batch_size
        for target, probability, domain in zip(target_values, probabilities, domains, strict=True):
            for scope in ("overall", str(domain)):
                targets_by_scope.setdefault(scope, []).append(target)
                probabilities_by_scope.setdefault(scope, []).append(probability)
    results = {
        scope: classification_metrics(targets, probabilities_by_scope[scope], class_names)
        for scope, targets in targets_by_scope.items()
        if targets
    }
    return losses / max(sample_count, 1), results


def _serialize_metrics(results: dict[str, MetricsResult]) -> dict[str, Any]:
    return {
        scope: {
            "aggregate": result.aggregate,
            "per_class": result.per_class,
            "confusion_matrix": result.confusion_matrix,
        }
        for scope, result in results.items()
    }


def write_evaluation(results: dict[str, MetricsResult], output_dir: Path, split: str) -> None:
    """Write JSON metrics plus per-scope confusion matrices."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{split}_metrics.json").write_text(
        json.dumps(_serialize_metrics(results), indent=2) + "\n", encoding="utf-8"
    )
    for scope, result in results.items():
        with (output_dir / f"{split}_{scope}_confusion_matrix.csv").open(
            "w", encoding="utf-8", newline=""
        ) as matrix_file:
            csv.writer(matrix_file).writerows(result.confusion_matrix)


def save_checkpoint(
    model: nn.Module,
    path: Path,
    class_names: list[str],
    config: TrainingConfig,
    epoch: int,
    score: float,
) -> None:
    """Persist weights and the metadata required for safe evaluation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "class_names": class_names,
            "training_config": asdict(config),
            "epoch": epoch,
            "validation_macro_f1": score,
        },
        path,
    )


def train_baseline(
    model: nn.Module,
    loaders: Mapping[Split, DataLoader[dict[str, Any]]],
    class_names: list[str],
    weights: torch.Tensor,
    config: TrainingConfig,
    output_dir: Path,
    device: torch.device,
    max_batches: int | None = None,
) -> Path:
    """Run frozen-head and final-stage fine-tuning, retaining best macro-F1 model."""
    model.to(device)
    criterion = build_loss(
        config.loss_name,
        weights.to(device),
        label_smoothing=config.label_smoothing,
        focal_gamma=config.focal_gamma,
    )
    amp_enabled = config.use_amp and device.type == "cuda"
    scaler = torch.GradScaler(device.type, enabled=amp_enabled)
    stages = (
        (
            "head",
            config.epochs_head,
            config.learning_rate_head,
            freeze_backbone,
            (classification_head_name(model),),
        ),
        (
            "finetune",
            config.epochs_finetune,
            config.learning_rate_finetune,
            unfreeze_final_stage,
            fine_tune_module_names(model),
        ),
    )
    history: list[dict[str, float | int | str]] = []
    best_score = -1.0
    best_path = output_dir / "best_model.pt"
    global_epoch = 0
    for stage_name, epochs, learning_rate, configure_stage, trainable_module_names in stages:
        if epochs == 0:
            continue
        configure_stage(model)
        optimizer = AdamW(
            trainable_parameters(model), lr=learning_rate, weight_decay=config.weight_decay
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
        for _ in range(epochs):
            global_epoch += 1
            training_loss = run_training_epoch(
                model,
                loaders["train"],
                criterion,
                optimizer,
                device,
                scaler,
                amp_enabled,
                trainable_module_names,
                max_batches,
            )
            validation_loss, validation_results = evaluate(
                model,
                loaders["validation"],
                criterion,
                device,
                class_names,
                max_batches,
            )
            score = float(validation_results["overall"].aggregate["macro_f1"] or 0.0)
            history.append(
                {
                    "epoch": global_epoch,
                    "stage": stage_name,
                    "train_loss": training_loss,
                    "validation_loss": validation_loss,
                    "validation_macro_f1": score,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                }
            )
            if score > best_score:
                best_score = score
                save_checkpoint(model, best_path, class_names, config, global_epoch, score)
            print(
                f"epoch={global_epoch} stage={stage_name} train_loss={training_loss:.4f} "
                f"validation_loss={validation_loss:.4f} validation_macro_f1={score:.4f}",
                flush=True,
            )
            scheduler.step()

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "history.csv").open("w", encoding="utf-8", newline="") as history_file:
        fieldnames = list(history[0]) if history else []
        writer = csv.DictWriter(history_file, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(history)
    if not best_path.exists():
        raise ValueError("Training configuration ran zero epochs; no checkpoint was produced.")
    return best_path
