# ISIC 2019 Skin Lesion Classification

> **Research and education only.** This project is not a diagnostic device and must not be
> used to make patient-care decisions.

A reproducible PyTorch research pipeline for eight ISIC 2019 dermoscopic lesion classes. The six
previously bundled clinical-photo classes are excluded from the active dataset and preserved
locally under `data/raw/excluded-clinical` for recoverability.

The product scope and acceptance criteria live in
[`PRD_ISIC2019_Skin_Lesion_Classification.md`](PRD_ISIC2019_Skin_Lesion_Classification.md).

## Current status

The active ISIC-only pipeline provides:

- strict eight-class ISIC configuration;
- recursive image discovery and integrity validation;
- image dimensions, format, SHA-256, and perceptual dHash collection;
- scalable exact and near-duplicate grouping;
- cross-class duplicate warnings;
- deterministic, approximately stratified splits that keep duplicate groups together;
- CSV manifest and JSON audit summary output;
- automated formatting, lint, type checks, and tests.

The first ISIC-only ResNet50 run is complete. The selected epoch-9 checkpoint reached validation
macro F1 0.7066 and held-out test macro F1 0.7178. Melanoma sensitivity on the test set was
0.7139, which is insufficient for clinical use. The ResNet50 and EfficientNet-B0 checkpoints are
published in `artifacts/` through Git LFS.
EfficientNet-B0 completed with validation macro F1 0.5806 and test macro F1 0.6013; ResNet50
therefore remains selected using validation performance.
Historical composite-dataset metrics and checkpoints must not be treated as results for the
current ISIC-only scope.

The former composite-dataset work is retained as historical documentation. Its metrics do not
apply to the current eight-class scope. The original scan is summarized in
[`reports/phase0_data_audit.md`](reports/phase0_data_audit.md). It confirmed that the delivered
splits contain exact-duplicate leakage, so the generated group-aware split manifest should be
used for modeling.

The current eight-class audit is documented in
[`reports/isic_only_data_audit.md`](reports/isic_only_data_audit.md).
The exact input transforms, split controls, imbalance handling, and post-training documentation
checklist are recorded in [`docs/preprocessing.md`](docs/preprocessing.md).
The completed ResNet50 environment, metrics, per-class results, and limitations are documented in
[`reports/isic_resnet50_results.md`](reports/isic_resnet50_results.md).
The controlled ResNet50-versus-EfficientNet-B0 decision is documented in
[`reports/isic_backbone_comparison.md`](reports/isic_backbone_comparison.md).

Phase 1 implementation and compute readiness are documented in
[`reports/phase1_baseline_readiness.md`](reports/phase1_baseline_readiness.md).
The completed baseline results and error analysis are in
[`reports/phase1_baseline_results.md`](reports/phase1_baseline_results.md).
The unified-versus-hierarchical routing decision is in
[`reports/phase1_architecture_comparison.md`](reports/phase1_architecture_comparison.md).
The controlled imbalance-strategy comparison is in
[`reports/phase2_imbalance_results.md`](reports/phase2_imbalance_results.md).
The formal backbone selection is in
[`reports/phase3_backbone_comparison.md`](reports/phase3_backbone_comparison.md).
The interpretability and high-confidence failure analysis is in
[`reports/phase4_gradcam_error_analysis.md`](reports/phase4_gradcam_error_analysis.md).

## Final ISIC-only deliverables

- [`PRD_ISIC2019_Skin_Lesion_Classification.md`](PRD_ISIC2019_Skin_Lesion_Classification.md) — version 2.0 product requirements and final compliance matrix.
- [`reports/final/ISIC2019_Skin_Lesion_Classification_Report.md`](reports/final/ISIC2019_Skin_Lesion_Classification_Report.md) — source-controlled final technical report.
- [`reports/final/ISIC2019_Skin_Lesion_Classification_Report.docx`](reports/final/ISIC2019_Skin_Lesion_Classification_Report.docx) — accessible eight-class academic report.
- [`output/pdf/ISIC2019_Skin_Lesion_Classification_Report.pdf`](output/pdf/ISIC2019_Skin_Lesion_Classification_Report.pdf) — visually verified eight-page final report.
- [`reports/final/ISIC2019_Skin_Lesion_Classification_Summary.pptx`](reports/final/ISIC2019_Skin_Lesion_Classification_Summary.pptx) — visually verified 11-slide summary with editable native charts and sourced speaker notes.

These final documents use the eight-class ISIC-only evidence. The retained notebook describes an
earlier composite phase and is explicitly marked as historical rather than final-model evidence.

## Project layout

```text
config/                  Dataset and experiment configuration
src/skin_lesion/         Reusable pipeline package
tests/                   Fast automated tests
data/raw/                Local dataset (ignored by Git)
data/processed/          Generated manifests (ignored by Git)
artifacts/               Model outputs (ignored by Git)
reports/generated/       Generated reports (ignored by Git)
notebooks/                Reproducible EDA and evaluation
reports/final/            Academic report and presentation
output/pdf/               Final PDF report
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
skin-lesion audit --data-root data/raw/isic2019
```

Generated files:

- `data/processed/manifest.csv` — one row per classified image, including hashes and split;
- `data/processed/audit_summary.json` — counts, missing classes, and duplicate warnings.

The command exits non-zero for missing classes, corrupt images, or supported images that are not
under a configured class folder. Use `--allow-missing-classes` only for partial development data.

## Research UI

Install the training and UI dependencies, then start the local dashboard:

```powershell
python -m pip install -e ".[train,ui]"
python -m streamlit run streamlit_app.py
```

The UI has separate **ISIC inference** and **Train model** pages. Inference loads the local
`artifacts/isic-resnet50/best_model.pt` checkpoint. The training page launches a background CUDA
run only after explicit confirmation; opening the application never starts training.

## Quality checks

```powershell
ruff format .
ruff check .
mypy
pytest
```

## ISIC-only training

The default preset uses ImageNet-pretrained ResNet50, weighted sampling, ordinary cross-entropy,
a frozen-head stage, then staged unfreezing of `layer4`. Training uses mixed precision on CUDA and
saves the checkpoint with the best validation macro F1. Treat a run as complete only after its
process exits successfully and its final artifacts and metrics have been verified.

```powershell
skin-lesion train --training-config config/isic_resnet50.toml --output-dir artifacts/isic-resnet50
```

On a CPU-only development machine, validate the complete pipeline with one bounded batch:

```powershell
skin-lesion train --smoke --output-dir artifacts/resnet50-smoke
```

Full CPU training is deliberately rejected because it is not practical for this dataset.

Generate the local Grad-CAM gallery after training:

```powershell
skin-lesion interpret --checkpoint artifacts/isic-resnet50/best_model.pt
```

## Data and licensing

Dataset files are intentionally not committed. The active ISIC-derived dataset is described by
the source dataset as CC BY-NC. The excluded clinical archive remains local and outside the active
pipeline.
