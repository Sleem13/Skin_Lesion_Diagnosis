# Phase 3 Backbone Comparison

> **Research and education only.** These models are not diagnostic devices and must not be used
> to make patient-care decisions.

**Run date:** August 1, 2026  
**Compared backbones:** ResNet50 and EfficientNet-B0  
**Shared setup:** ImageNet initialization, weighted sampler, cross-entropy, audited split, seed 42,
224-pixel inputs, two head epochs, eight final-stage fine-tuning epochs

## Decision

Select **ResNet50**. EfficientNet-B0 is substantially smaller but did not meet the accuracy,
macro-F1, or domain-level performance of ResNet50 under the controlled schedule.

| Backbone | Parameters | Checkpoint | Accuracy | Balanced accuracy | Macro F1 | Macro AUROC |
|---|---:|---:|---:|---:|---:|---:|
| **ResNet50** | 23.54M | 90.1 MB | **0.841** | **0.842** | **0.831** | **0.983** |
| EfficientNet-B0 | 4.03M | 15.6 MB | 0.772 | 0.784 | 0.729 | 0.973 |

EfficientNet-B0 uses approximately 83% fewer parameters and a checkpoint about 5.8 times smaller.
That efficiency does not outweigh its 0.101 absolute macro-F1 deficit for this coursework/R&D
objective.

## Domain comparison

| Backbone / domain | Accuracy | Balanced accuracy | Macro F1 | Macro AUROC |
|---|---:|---:|---:|---:|
| ResNet50 — ISIC | **0.776** | **0.732** | **0.714** | **0.956** |
| EfficientNet-B0 — ISIC | 0.694 | 0.650 | 0.570 | 0.930 |
| ResNet50 — clinical | **0.986** | **0.988** | **0.986** | **1.000** |
| EfficientNet-B0 — clinical | 0.949 | 0.963 | 0.945 | 0.998 |

The largest gap is again in the difficult dermoscopic domain: EfficientNet-B0 trails ResNet50 by
0.144 ISIC macro F1. This comparison therefore reinforces rather than changes the Phase 2 model
selection.

## Per-class F1 comparison

| Class | ResNet50 | EfficientNet-B0 | Delta (B0 − ResNet) |
|---|---:|---:|---:|
| Actinic keratoses | 0.565 | 0.404 | -0.161 |
| Basal cell carcinoma | 0.808 | 0.676 | -0.132 |
| Benign keratosis-like lesions | 0.634 | 0.517 | -0.117 |
| Dermatofibroma | 0.687 | 0.385 | -0.302 |
| Melanocytic nevi | 0.864 | 0.823 | -0.041 |
| Melanoma | 0.670 | 0.621 | -0.049 |
| Squamous cell carcinoma | 0.609 | 0.464 | -0.145 |
| Vascular lesions | 0.878 | 0.674 | -0.204 |
| Chickenpox | 0.953 | 0.870 | -0.083 |
| Cowpox | 0.990 | 0.960 | -0.030 |
| Healthy | 0.996 | 0.973 | -0.023 |
| HFMD | 0.994 | 0.963 | -0.031 |
| Measles | 0.996 | 0.938 | -0.058 |
| Monkeypox | 0.983 | 0.942 | -0.041 |

EfficientNet-B0 underperformed on every class by F1. Its SCC sensitivity was higher (0.713 versus
0.638), but lower precision reduced SCC F1 to 0.464. A longer or more extensively unfrozen B0
schedule could be explored as a stretch experiment, but the PRD's formal two-backbone comparison
is complete and does not justify replacing ResNet50.

## Phase 4 handoff

Use the Phase 2 ResNet50 weighted-sampler checkpoint for Grad-CAM and failure-case analysis. The
gallery should prioritize the Melanoma–Melanocytic nevi confusion pair and low-sensitivity ISIC
classes while retaining correct/incorrect examples from every class.

