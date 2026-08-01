# Composite ISIC 2019 Skin Condition Classification

> **Research and education only.** This project is not a diagnostic device and must not be
> used to make patient-care decisions.

A reproducible PyTorch research pipeline for a composite dataset containing eight ISIC 2019
dermoscopic lesion classes and six clinical-photo infectious/healthy classes. The mixed image
domains are evaluated separately as well as together.

The product scope and acceptance criteria live in
[`PRD_ISIC2019_Skin_Lesion_Classification.md`](PRD_ISIC2019_Skin_Lesion_Classification.md).

## Current status

Phase 0 is underway. The repository currently provides:

- strict 14-class/domain configuration;
- recursive image discovery and integrity validation;
- image dimensions, format, SHA-256, and perceptual dHash collection;
- scalable exact and near-duplicate grouping;
- cross-class duplicate warnings;
- deterministic, approximately stratified splits that keep duplicate groups together;
- CSV manifest and JSON audit summary output;
- automated formatting, lint, type checks, and tests.

The Phase 1 ResNet50 training and evaluation pipeline is implemented. Full training requires a
CUDA-capable PyTorch environment; Grad-CAM and the EfficientNet comparison remain subsequent
milestones.

The completed local scan is summarized in
[`reports/phase0_data_audit.md`](reports/phase0_data_audit.md). It confirmed that the delivered
splits contain exact-duplicate leakage, so the generated group-aware split manifest should be
used for modeling.

Phase 1 implementation and compute readiness are documented in
[`reports/phase1_baseline_readiness.md`](reports/phase1_baseline_readiness.md).

## Project layout

```text
config/                  Dataset and experiment configuration
src/skin_lesion/         Reusable pipeline package
tests/                   Fast automated tests
data/raw/                Local dataset (ignored by Git)
data/processed/          Generated manifests (ignored by Git)
artifacts/               Model outputs (ignored by Git)
reports/generated/       Generated reports (ignored by Git)
```

## Setup

Python 3.11 or newer is required. Use a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Install the GPU/modeling dependencies when training work begins:

```powershell
python -m pip install -e ".[dev,train]"
```

Choose the appropriate PyTorch CUDA build for the target machine when needed; see the official
PyTorch installation selector rather than assuming a CUDA version.

## Dataset placement and Phase 0 audit

Download the Kaggle dataset separately and keep it outside version control. The audit accepts
wrapper directories, provided each image has one of the configured class folders among its
ancestors.

```powershell
skin-lesion audit --data-root data/raw/isic2019-composite
```

Generated files:

- `data/processed/manifest.csv` — one row per classified image, including hashes and split;
- `data/processed/audit_summary.json` — counts, missing classes, and duplicate warnings.

The command exits non-zero for missing classes, corrupt images, or supported images that are not
under a configured class folder. Use `--allow-missing-classes` only for partial development data.

## Quality checks

```powershell
ruff format .
ruff check .
mypy
pytest
```

## Phase 1 baseline

The baseline uses ImageNet-pretrained ResNet50, class-weighted cross-entropy, a frozen-head stage,
then staged unfreezing of `layer4`. Training uses mixed precision on CUDA and saves the checkpoint
with the best validation macro F1. Evaluation reports accuracy, balanced accuracy, macro F1,
one-vs-rest AUROC, per-class sensitivity/specificity, and confusion matrices overall and by image
domain.

```powershell
skin-lesion train
```

On a CPU-only development machine, validate the complete pipeline with one bounded batch:

```powershell
skin-lesion train --smoke --output-dir artifacts/resnet50-smoke
```

Full CPU training is deliberately rejected because it is not practical for this dataset.

## Data and licensing

Dataset files are intentionally not committed. The ISIC-derived portion is described by the
source dataset as CC BY-NC; the provenance and redistribution terms of the six added clinical
classes still require verification before any public release of derived reports or imagery.
