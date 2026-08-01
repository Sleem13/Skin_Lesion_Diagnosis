# Phase 2 Imbalance Strategy Results

> **Research and education only.** These models are not diagnostic devices and must not be used
> to make patient-care decisions.

**Run date:** August 1, 2026  
**Backbone:** ImageNet-pretrained ResNet50  
**Controlled variables:** identical split, seed, transforms, schedule, optimizer, and checkpoint
criterion

## Decision

Select **balanced weighted sampling with ordinary cross-entropy**. It produced the strongest test
macro F1 and improved the difficult ISIC domain without sacrificing the clinical domain. Reject
weighted focal loss with gamma 2.0 for this pipeline.

| Strategy | Accuracy | Balanced accuracy | Macro F1 | ISIC macro F1 | Clinical macro F1 |
|---|---:|---:|---:|---:|---:|
| Weighted cross-entropy baseline | 0.825 | 0.832 | 0.800 | 0.666 | 0.981 |
| Weighted focal loss, gamma 2 | 0.815 | 0.824 | 0.783 | 0.642 | 0.973 |
| **Weighted sampler + cross-entropy** | **0.841** | **0.842** | **0.831** | **0.714** | **0.986** |

Relative to the baseline, weighted sampling improved overall macro F1 by 0.030 and ISIC macro F1
by 0.049. It also reduced cross-domain test errors from three images to two.

## Per-class effect of weighted sampling

| Class | Baseline sensitivity | Sampler sensitivity | Delta | Baseline F1 | Sampler F1 | Delta |
|---|---:|---:|---:|---:|---:|---:|
| Actinic keratoses | 0.662 | 0.600 | -0.062 | 0.520 | 0.565 | +0.046 |
| Basal cell carcinoma | 0.745 | 0.833 | +0.088 | 0.764 | 0.808 | +0.044 |
| Benign keratosis-like lesions | 0.664 | 0.690 | +0.025 | 0.623 | 0.634 | +0.011 |
| Dermatofibroma | 0.639 | 0.639 | 0.000 | 0.575 | 0.687 | +0.112 |
| Melanocytic nevi | 0.809 | 0.831 | +0.022 | 0.855 | 0.864 | +0.009 |
| Melanoma | 0.686 | 0.680 | -0.006 | 0.667 | 0.670 | +0.003 |
| Squamous cell carcinoma | 0.649 | 0.638 | -0.011 | 0.513 | 0.609 | +0.097 |
| Vascular lesions | 0.895 | 0.947 | +0.053 | 0.810 | 0.878 | +0.069 |
| Chickenpox | 0.959 | 0.964 | +0.006 | 0.956 | 0.953 | -0.003 |
| Cowpox | 1.000 | 1.000 | 0.000 | 0.977 | 0.990 | +0.013 |
| Healthy | 1.000 | 0.996 | -0.004 | 0.994 | 0.996 | +0.002 |
| HFMD | 0.989 | 0.989 | 0.000 | 0.990 | 0.994 | +0.004 |
| Measles | 0.968 | 1.000 | +0.032 | 0.980 | 0.996 | +0.016 |
| Monkeypox | 0.980 | 0.981 | +0.002 | 0.983 | 0.983 | 0.000 |

The sampler's F1 gains for Dermatofibroma and SCC came mainly from fewer false positives rather
than better sensitivity. Actinic keratoses sensitivity fell despite improved F1. Therefore Phase 2
improves aggregate class balance but does not resolve all clinically relevant minority-class
sensitivity weaknesses.

## Focal-loss rejection

Weighted focal loss reduced overall macro F1 by 0.017 and ISIC macro F1 by 0.024 versus baseline.
It slightly improved Melanoma sensitivity (+0.013) and SCC F1 (+0.042), but most other classes
declined. The configured gamma 2.0 objective is retained as reproducible experiment code, not as
the selected training strategy.

## Phase 3 handoff

Use weighted sampling plus ordinary cross-entropy for the EfficientNet comparison so the backbone
experiment inherits the strongest known imbalance setup. Continue reporting the baseline alongside
the improved ResNet50 so architecture and imbalance effects remain distinguishable.

