# ISIC-only preprocessing and training record

This document records the data preparation and input pipeline used by the current eight-class
ISIC experiment. It describes the implementation and configuration, not a completed model result.

## Active dataset

- Source root: `data/raw/isic2019`
- Audited images: 25,331 dermoscopic images
- Classes: 8 ISIC lesion classes from `config/dataset.toml`
- Excluded data: 11,325 clinical photographs preserved under
  `data/raw/excluded-clinical`
- Loader source of truth: `data/processed/manifest.csv`

Raw images, generated manifests, logs, and model artifacts are local-only and excluded from Git.
The training loader does not discover images directly from folders. It accepts only manifest rows
whose status is `ok` and whose split is `train`, `validation`, or `test`.

## Integrity and leakage controls

The audit records image format, dimensions, SHA-256, and perceptual dHash. The current audit found
no corrupt or unclassified images. Exact duplicates and near-duplicate candidates are grouped
before split assignment so that a group cannot be divided across training, validation, and test.

Split assignment is deterministic with seed 42 and targets a 70/15/15 distribution while
approximately preserving class proportions:

| Split | Images | Use |
|---|---:|---|
| Train | 17,733 | Parameter optimization |
| Validation | 3,800 | Epoch selection by macro F1 |
| Test | 3,798 | Final held-out evaluation only |

The audit reported 50 exact-duplicate groups and 1,303 perceptual near-duplicate candidate groups.
Two exact cross-class groups and 633 near-duplicate cross-class candidates should be reviewed when
interpreting model errors. A perceptual-hash match is a review signal, not proof of duplication.

## Image decoding and color handling

Each selected file is opened with Pillow and converted to three-channel RGB before transforms.
The configured model input is 224 by 224 pixels. No segmentation, hair removal, color constancy,
or handcrafted lesion masking is currently applied.

## Training augmentation

Augmentation is applied only to training images and is sampled independently when an image is
loaded:

1. Random resized crop to 224 by 224, with scale sampled from 0.75 to 1.0.
2. Random horizontal flip with the torchvision default probability of 0.5.
3. Random vertical flip with the torchvision default probability of 0.5.
4. Random rotation within plus or minus 25 degrees.
5. Color jitter with brightness 0.12, contrast 0.12, and saturation 0.08.
6. Conversion to a floating-point tensor.
7. ImageNet normalization.

The active manifest contains only the `isic` domain, so only the ISIC training transform is
reachable in this experiment.

## Validation, test, and inference transforms

Validation, test, and Streamlit inference use the same deterministic preprocessing:

1. Resize the shorter image edge to 256 pixels for a 224-pixel configured input.
2. Center crop to 224 by 224.
3. Convert to a floating-point tensor.
4. Apply ImageNet normalization.

Normalization values are:

| Channel | Mean | Standard deviation |
|---|---:|---:|
| Red | 0.485 | 0.229 |
| Green | 0.456 | 0.224 |
| Blue | 0.406 | 0.225 |

Keeping evaluation and inference transforms identical prevents avoidable preprocessing drift.

## Class imbalance handling

Both ISIC presets use a `WeightedRandomSampler`. Each training image receives weight equal to the
inverse frequency of its class. The sampler draws 17,733 samples per epoch with replacement,
giving minority classes a greater expected sampling frequency.

The configured loss is ordinary cross-entropy with no label smoothing. Class weighting is not
also applied inside the loss for these presets, avoiding a second imbalance correction.

## Training configuration being recorded

The ResNet50 and EfficientNet-B0 presets share these settings:

| Setting | Value |
|---|---:|
| Seed | 42 |
| Batch size | 32 |
| Data-loader workers | 4 |
| Classifier-head epochs | 2 |
| Fine-tuning epochs | 8 |
| Head learning rate | 0.001 |
| Fine-tuning learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Dropout | 0.2 |
| Mixed precision | Enabled on CUDA |
| Optimizer | AdamW |
| Scheduler | Cosine annealing within each stage |

Both backbones start from ImageNet-pretrained weights. The classifier head is trained first while
the feature extractor is frozen. The final feature stage is then unfrozen for fine-tuning. Frozen
batch-normalization running statistics remain fixed. The checkpoint with the highest validation
macro F1 is retained as `best_model.pt`.

Python and PyTorch random generators are seeded. CUDA deterministic operations are requested and
cuDNN benchmarking is disabled. Some hardware and library combinations can still introduce small
numerical differences, so the final run must also record its package versions and GPU model.

## Items to add after training finishes

Do not fill these fields from intermediate output. Record them only after the process exits and
the final artifacts are verified:

- completion status and exit code;
- selected backbone and exact configuration file;
- PyTorch, torchvision, CUDA, and driver versions;
- GPU model, elapsed time, and peak memory if available;
- best epoch and validation macro F1 from the checkpoint metadata;
- validation and held-out test metrics;
- per-class sensitivity, specificity, F1, and AUROC;
- confusion matrix and notable cross-class duplicate-related errors;
- checkpoint path and a SHA-256 checksum;
- Streamlit inference and Grad-CAM verification result.

The held-out test set should be reported once for the selected checkpoint and must not be used to
choose a backbone, epoch, threshold, or preprocessing change.

## Completed ResNet50 run

The first ISIC-only ResNet50 run completed successfully on August 1, 2026. It used PyTorch
2.5.1+cu121, torchvision 0.20.1+cu121, CUDA 12.1, and an NVIDIA RTX 2000 Ada Generation GPU.
Epoch 9 was selected by validation macro F1. The final validation and held-out test results,
per-class metrics, runtime, environment, limitations, and checkpoint checksum are recorded in
`reports/isic_resnet50_results.md`.

The matching EfficientNet-B0 run completed successfully on August 1, 2026. Epoch 10 achieved
validation macro F1 0.5806 and held-out test macro F1 0.6013. ResNet50 remains selected because
its validation macro F1 is higher by 0.1260. The controlled comparison and EfficientNet checksum
are recorded in `reports/isic_backbone_comparison.md`.
