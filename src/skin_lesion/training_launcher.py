"""Safe background launcher for user-triggered Streamlit training jobs."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainingJob:
    """A background process plus its portable output metadata."""

    process: subprocess.Popen[str]
    log_path: Path
    command: tuple[str, ...]


def launch_training(
    project_root: Path,
    training_config: Path,
    output_dir: Path,
) -> TrainingJob:
    """Launch one ISIC training command without invoking a shell."""
    data_root = project_root / "data" / "raw" / "isic2019"
    manifest = project_root / "data" / "processed" / "manifest.csv"
    dataset_config = project_root / "config" / "dataset.toml"
    required = (data_root, manifest, dataset_config, training_config)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Required training inputs are missing: {', '.join(missing)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "training.log"
    command = (
        sys.executable,
        "-m",
        "skin_lesion.cli",
        "train",
        "--data-root",
        str(data_root),
        "--manifest",
        str(manifest),
        "--dataset-config",
        str(dataset_config),
        "--training-config",
        str(training_config),
        "--output-dir",
        str(output_dir),
    )
    creation_flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            cwd=project_root,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            creationflags=creation_flags,
        )
    return TrainingJob(process=process, log_path=log_path, command=command)
