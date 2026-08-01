# Phase 1 ResNet50 Baseline Results

> **Research and education only.** This model is not a diagnostic device and must not be used to
> make patient-care decisions.

**Run date:** August 1, 2026  
**Backbone:** ImageNet-pretrained ResNet50  
**Hardware:** NVIDIA RTX 2000 Ada Generation, 16 GB VRAM  
**Software:** PyTorch 2.5.1 + CUDA 12.1, torchvision 0.20.1  
**Training time:** approximately 12 minutes for 10 epochs

## Outcome

The best checkpoint was epoch 9, selected by validation macro F1. Epoch 10 improved validation
loss slightly but not macro F1, so it was correctly rejected by the checkpoint policy.

| Split / scope | Samples | Accuracy | Balanced accuracy | Macro F1 | Macro AUROC (OvR) |
|---|---:|---:|---:|---:|---:|
| Validation — overall | 5,500 | 0.827 | 0.842 | 0.817 | 0.984 |
| Validation — ISIC | 3,800 | 0.755 | 0.732 | 0.689 | 0.957 |
| Validation — clinical | 1,700 | 0.988 | 0.989 | 0.988 | 1.000 |
| Test — overall | 5,496 | 0.825 | 0.832 | **0.800** | 0.983 |
| Test — ISIC | 3,798 | 0.754 | 0.719 | **0.666** | 0.955 |
| Test — clinical | 1,698 | 0.984 | 0.982 | **0.981** | 0.999 |

The large domain gap is the dominant result. Clinical-photo categories are almost perfectly
separated, while the more visually similar dermoscopic classes remain substantially harder. This
supports retaining domain-separated reporting. It does not by itself prove clinical validity: the
clinical subset has weaker documented provenance, likely collection-specific cues, and unresolved
near-duplicate candidates that may inflate performance despite group-aware splitting.

## Test performance by class

| Class | Support | Sensitivity | Specificity | F1 | AUROC |
|---|---:|---:|---:|---:|---:|
| Actinic keratoses | 130 | 0.662 | 0.979 | 0.520 | 0.968 |
| Basal cell carcinoma | 498 | 0.745 | 0.980 | 0.764 | 0.983 |
| Benign keratosis-like lesions | 393 | 0.664 | 0.964 | 0.623 | 0.944 |
| Dermatofibroma | 36 | 0.639 | 0.996 | 0.575 | 0.970 |
| Melanocytic nevi | 1,931 | 0.809 | 0.955 | 0.855 | 0.974 |
| Melanoma | 678 | 0.686 | 0.948 | 0.667 | 0.943 |
| Squamous cell carcinoma | 94 | 0.649 | 0.985 | 0.513 | 0.985 |
| Vascular lesions | 38 | 0.895 | 0.998 | 0.810 | 0.999 |
| Chickenpox | 169 | 0.959 | 0.998 | 0.956 | 0.999 |
| Cowpox | 148 | 1.000 | 0.999 | 0.977 | 1.000 |
| Healthy | 256 | 1.000 | 0.999 | 0.994 | 1.000 |
| HFMD | 362 | 0.989 | 0.999 | 0.990 | 1.000 |
| Measles | 124 | 0.968 | 1.000 | 0.980 | 1.000 |
| Monkeypox | 639 | 0.980 | 0.998 | 0.983 | 1.000 |

Sensitivity is the clinically important weakness for several ISIC classes, notably
Dermatofibroma (0.639), Squamous cell carcinoma (0.649), Actinic keratoses (0.662), benign
keratosis-like lesions (0.664), and Melanoma (0.686). High AUROC alongside lower operating-point
sensitivity suggests that calibration/threshold analysis may help, but it cannot replace improved
class discrimination.

## Error analysis

The most frequent directed test errors were:

| True class | Predicted class | Images |
|---|---|---:|
| Melanocytic nevi | Melanoma | 182 |
| Melanoma | Melanocytic nevi | 119 |
| Melanocytic nevi | Benign keratosis-like lesions | 99 |
| Melanoma | Benign keratosis-like lesions | 46 |
| Basal cell carcinoma | Actinic keratoses | 45 |
| Melanocytic nevi | Basal cell carcinoma | 43 |
| Benign keratosis-like lesions | Melanoma | 37 |
| Benign keratosis-like lesions | Melanocytic nevi | 27 |
| Basal cell carcinoma | Squamous cell carcinoma | 26 |

Only 3 of 5,496 test images crossed the domain boundary, all from ISIC classes into clinical
classes; none of the clinical images were predicted as ISIC. The model has therefore learned a
very strong domain distinction. The remaining errors are overwhelmingly within the dermoscopic
domain, especially the clinically important Melanoma–Melanocytic nevi pair.

## Training history

| Epoch | Stage | Train loss | Validation loss | Validation macro F1 |
|---:|---|---:|---:|---:|
| 1 | Head | 1.3360 | 1.0811 | 0.5644 |
| 2 | Head | 1.0145 | 0.9830 | 0.5825 |
| 3 | Fine-tune | 0.8626 | 0.7826 | 0.6399 |
| 4 | Fine-tune | 0.6196 | 0.6112 | 0.7277 |
| 5 | Fine-tune | 0.4998 | 0.5857 | 0.7488 |
| 6 | Fine-tune | 0.4210 | 0.5589 | 0.7687 |
| 7 | Fine-tune | 0.3414 | 0.4960 | 0.7958 |
| 8 | Fine-tune | 0.2792 | 0.4966 | 0.8083 |
| **9** | **Fine-tune** | **0.2423** | **0.4951** | **0.8168** |
| 10 | Fine-tune | 0.2156 | 0.4887 | 0.8165 |

## Decision and next experiment

The ResNet50 run is a valid baseline and satisfies Phase 1. Phase 2 should focus on ISIC minority
class sensitivity rather than the already saturated clinical-domain performance. The recommended
controlled experiments are focal loss versus the current weighted cross-entropy, stronger
minority-class augmentation, and calibration/threshold analysis. Weighted sampling should be
tested separately so its effect is not confounded with a simultaneous loss change.

All checkpoints and raw metric artifacts remain under `artifacts/resnet50-baseline` and are ignored
by Git. This report contains the portable result summary.

