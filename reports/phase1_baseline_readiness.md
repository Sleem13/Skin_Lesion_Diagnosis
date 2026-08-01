# Phase 1 ResNet50 Baseline Readiness

> **Research and education only.** This project is not a diagnostic device and must not be used
> to make patient-care decisions.

**Implementation date:** August 1, 2026  
**Status:** Pipeline-ready; full training pending CUDA execution

## Implemented baseline

- Manifest-only image loading, preventing accidental reuse of the leaking vendor splits.
- A fixed, documented class-index order from `config/dataset.toml`.
- ImageNet normalization for pretrained ResNet50 compatibility.
- Domain-aware training augmentation:
  - dermoscopic images: moderate crops, horizontal/vertical flips, rotation, and restrained color
    jitter;
  - clinical images: wider crop variation, horizontal flips, restrained rotation, and stronger
    lighting/color variation.
- Inverse-frequency class-weighted cross-entropy, normalized to mean weight one.
- Frozen classification-head training followed by staged unfreezing of ResNet `layer4`.
- AdamW, cosine learning-rate scheduling, deterministic seeds, and CUDA mixed precision.
- Best-checkpoint selection by validation macro F1.
- Structured training history, overall/domain metrics, per-class sensitivity and specificity,
  one-vs-rest AUROC, and confusion matrices.

## Smoke-test result

The complete pipeline passed a bounded real-data CPU smoke test using:

```powershell
skin-lesion train --smoke --output-dir artifacts/resnet50-smoke
```

The test exercised real image loading, both audit-manifest lookup and transforms, a forward and
backward pass, checkpoint persistence/recovery, and validation/test artifact generation. Smoke
metrics are deliberately not reported as model performance: the test uses random initialization,
one training batch, and one evaluation batch.

## Compute finding

The current machine exposes PyTorch `2.13.0+cpu` with no CUDA device. The CLI rejects an accidental
full ResNet50 run on CPU because it would not meet the PRD's practical training-time requirement.
Full baseline training should be run on a CUDA host after installing a matching CUDA-enabled
PyTorch build.

## Full-run command

```powershell
skin-lesion train --output-dir artifacts/resnet50-baseline
```

Expected local artifacts include `best_model.pt`, `history.csv`, validation/test metrics JSON, and
overall/domain confusion-matrix CSV files. The `artifacts/` directory is ignored by Git.

## Interpretation constraints

The two image domains represent different clinical tasks. Overall metrics must never be used alone:
the full run must report ISIC and clinical-domain metrics separately and explicitly inspect
cross-domain errors. Perceptual duplicate candidates and the two exact cross-class label conflicts
identified in Phase 0 remain data-quality limitations until manually adjudicated.
