# ISIC 2019 Skin Lesion Classification

## Final research report

**Author:** Muhammad<br>
**Date:** August 1, 2026<br>
**Selected model:** ResNet50 with weighted sampling<br>
**Status:** Final ISIC-only research implementation

> **Research and education only.** This system is not a diagnostic or triage device and must not
> be used for patient-care decisions.

## Abstract

This project implements an eight-class ISIC 2019 dermoscopic lesion classifier using a
manifest-driven PyTorch transfer-learning pipeline. The final dataset contains 25,331 valid images.
Exact and perceptual duplicate grouping is performed before a deterministic, approximately
stratified 70/15/15 split so duplicate groups cannot cross partitions. ResNet50 and
EfficientNet-B0 were trained under the same weighted-sampling, staged fine-tuning protocol.
ResNet50 was selected at epoch 9 using validation macro F1 of 0.7066. On the held-out 3,798-image
test set, it achieved 0.7823 accuracy, 0.7146 balanced accuracy, 0.7178 macro F1, and 0.9554 macro
one-vs-rest AUROC. EfficientNet-B0 reached test macro F1 0.6013 and was not selected. The work is a
coursework and research artifact; the absence of healthy, unknown, and out-of-distribution classes
prevents general healthy-skin or lesion-detection claims.

## 1. Scope and PRD revision

The initial planning document described a 14-class composite dataset. The implemented project was
intentionally narrowed to the eight official ISIC dermoscopic lesion classes. The 11,325 unrelated
clinical photographs were removed from the active data root and preserved locally under
`data/raw/excluded-clinical`.

The final supported classes are actinic keratoses, basal cell carcinoma, benign keratosis-like
lesions, dermatofibroma, melanocytic nevi, melanoma, squamous cell carcinoma, and vascular lesions.
Healthy skin, images without a visible centered lesion, ordinary clinical photographs, and unknown
conditions are unsupported.

Historical composite reports are retained for traceability but do not describe the final model.

## 2. Dataset audit and leakage controls

### 2.1 Class distribution

| Class | Images |
|---|---:|
| Actinic keratoses | 867 |
| Basal cell carcinoma | 3,323 |
| Benign keratosis-like lesions | 2,624 |
| Dermatofibroma | 239 |
| Melanocytic nevi | 12,875 |
| Melanoma | 4,522 |
| Squamous cell carcinoma | 628 |
| Vascular lesions | 253 |
| **Total** | **25,331** |

All supported images were readable. No corrupt or unclassified image remained in the active root.
The distribution is highly imbalanced: melanocytic nevi represents 50.8% of the dataset, while
dermatofibroma and vascular lesions each contain fewer than 260 images.

### 2.2 Duplicate-aware split

| Split | Images | Purpose |
|---|---:|---|
| Train | 17,733 | Parameter optimization |
| Validation | 3,800 | Epoch and backbone selection |
| Test | 3,798 | Final held-out evaluation |

The audit computes SHA-256 and perceptual dHash before split assignment. It found 50 exact
duplicate groups and 1,303 near-duplicate candidate groups. Two exact cross-class groups and 633
near-duplicate cross-class candidates require caution during error interpretation. Duplicate groups
remain indivisible during splitting, reducing direct cross-split leakage.

Perceptual-hash proximity is a screening signal, not manual duplicate adjudication.

## 3. Preprocessing and training protocol

Images are decoded with Pillow, converted to RGB, and mapped exclusively through the audited
manifest. The model input is 224 x 224 pixels.

Training augmentation consists of:

- random resized crop with scale 0.75 to 1.0;
- horizontal and vertical flips, each with probability 0.5;
- rotation within plus or minus 25 degrees;
- restrained brightness, contrast, and saturation jitter;
- ImageNet tensor normalization.

Validation, test, and Streamlit inference use deterministic resize to 256 pixels, center crop to
224 x 224, tensor conversion, and the same ImageNet normalization.

Class imbalance is handled by inverse-frequency weighted sampling with replacement. Each epoch
draws 17,733 training samples. The objective is ordinary cross-entropy without class weighting or
label smoothing, preventing a second imbalance correction.

Both backbones used ImageNet initialization, batch size 32, seed 42, AdamW, cosine annealing,
weight decay 0.0001, and CUDA mixed precision. The classifier head trained for two epochs at
learning rate 0.001. The final feature stage then trained for eight epochs at learning rate 0.0001.
The checkpoint with the highest validation macro F1 was retained.

## 4. Backbone comparison

Model selection used validation performance, not the held-out test set.

| Backbone | Selected epoch | Validation macro F1 | Test accuracy | Test balanced accuracy | Test macro F1 | Test macro AUROC |
|---|---:|---:|---:|---:|---:|---:|
| **ResNet50** | 9 | **0.7066** | **0.7823** | **0.7146** | **0.7178** | **0.9554** |
| EfficientNet-B0 | 10 | 0.5806 | 0.7027 | 0.6606 | 0.6013 | 0.9276 |

ResNet50 leads validation macro F1 by 0.1260 and remains the selected inference backbone.
EfficientNet-B0 is approximately 82.7% smaller on disk, but its reduced classification quality
does not meet the current objective as well as ResNet50.

## 5. Selected ResNet50 results

### 5.1 Aggregate metrics

| Split | Images | Accuracy | Balanced accuracy | Macro F1 | Macro AUROC |
|---|---:|---:|---:|---:|---:|
| Validation | 3,800 | 0.7782 | 0.7030 | 0.7066 | 0.9566 |
| Test | 3,798 | 0.7823 | 0.7146 | 0.7178 | 0.9554 |

### 5.2 Held-out test metrics by class

| Class | Support | Precision | Sensitivity | Specificity | F1 | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Actinic keratoses | 130 | 0.6174 | 0.5462 | 0.9880 | 0.5796 | 0.9436 |
| Basal cell carcinoma | 498 | 0.7365 | 0.8474 | 0.9542 | 0.7880 | 0.9770 |
| Benign keratosis-like lesions | 393 | 0.6196 | 0.6590 | 0.9533 | 0.6387 | 0.9271 |
| Dermatofibroma | 36 | 0.8750 | 0.5833 | 0.9992 | 0.7000 | 0.9613 |
| Melanocytic nevi | 1,931 | 0.8991 | 0.8400 | 0.9025 | 0.8685 | 0.9480 |
| Melanoma | 678 | 0.6657 | 0.7139 | 0.9221 | 0.6890 | 0.9143 |
| Squamous cell carcinoma | 94 | 0.6000 | 0.6064 | 0.9897 | 0.6032 | 0.9734 |
| Vascular lesions | 38 | 0.8333 | 0.9211 | 0.9981 | 0.8750 | 0.9988 |

Macro metrics are materially lower than overall accuracy because of class imbalance. The lowest
sensitivities occur for actinic keratoses and dermatofibroma. Melanoma sensitivity of 0.7139 is
insufficient for clinical use.

## 6. Error analysis

The dominant bidirectional confusion is melanocytic nevi versus melanoma: 163 nevi were predicted
as melanoma and 120 melanomas were predicted as nevi. Other frequent errors include nevi predicted
as benign keratosis-like lesions, nevi predicted as basal cell carcinoma, and benign
keratosis-like lesions predicted as melanoma.

These errors are clinically meaningful because benign-versus-malignant confusion cannot be reduced
to overall accuracy. Small-class supports also make individual estimates uncertain.

A deterministic post-training smoke case was an actinic keratosis that ResNet50 labeled squamous
cell carcinoma with softmax 0.9829. This high-confidence error demonstrates that softmax output is
not calibrated certainty.

## 7. Interpretability and Streamlit interface

Predicted-class Grad-CAM is implemented and tested for both ResNet50 and EfficientNet-B0. The local
Streamlit interface displays the model input, relative class scores, and a Grad-CAM overlay. It also
enforces these guardrails:

- only lesion-centered dermoscopic images are supported;
- the user must acknowledge that healthy and no-lesion images are unsupported;
- the output is labeled the most similar supported class;
- high softmax scores must be discarded for healthy or out-of-scope images;
- Grad-CAM does not prove clinically valid reasoning.

The current final deliverable does not include a complete correct/incorrect Grad-CAM gallery for
every class. That PRD requirement remains partial.

## 8. Reproducibility

The completed runs used PyTorch 2.5.1+cu121, torchvision 0.20.1+cu121, CUDA 12.1, and an NVIDIA RTX
2000 Ada Generation GPU. ResNet50 completed in approximately 10 minutes 34 seconds; EfficientNet-B0
completed in approximately 10 minutes 43 seconds.

The selected local checkpoint is Git-ignored:

```text
artifacts/isic-resnet50/best_model.pt
SHA-256: 496e6a0c40832e1f1714bab4537345177632800d72edffcb65f857e1045cd937
```

Core commands:

```powershell
skin-lesion audit --data-root data/raw/isic2019
skin-lesion train --training-config config/isic_resnet50.toml --output-dir artifacts/isic-resnet50
skin-lesion train --training-config config/isic_efficientnet_b0.toml --output-dir artifacts/isic-efficientnet-b0
python -m streamlit run streamlit_app.py
```

These commands document reproduction; no training was rerun while final documents were updated.

## 9. PRD verification summary

The final implementation satisfies the audited data pipeline, reproducibility, imbalance handling,
two-backbone comparison, staged fine-tuning, CUDA execution, comprehensive metrics, error analysis,
README, preprocessing record, Word/PDF report, presentation, and guarded Streamlit interface.

Two items remain partial:

1. The retained notebook documents historical composite experiments rather than the final
   eight-class run.
2. A full final-checkpoint correct/incorrect Grad-CAM gallery for every class was not regenerated.

These gaps do not change the reported checkpoint metrics, but they must remain visible rather than
being represented as complete.

## 10. Ethical and clinical limitations

- The system is not a diagnostic or triage device.
- There is no healthy, no-lesion, unknown, or out-of-distribution class.
- Unsupported inputs can receive confident lesion-class scores.
- No prospective, external-hospital, device-shift, calibration, or regulatory validation exists.
- Skin-tone, demographic, anatomical-site, and subgroup metadata are unavailable.
- Duplicate screening cannot resolve all label noise or visually similar cross-class candidates.
- AUROC and specificity do not compensate for clinically important sensitivity gaps.
- ISIC data licensing and attribution requirements apply; raw images are not published in Git.

## 11. Conclusion

The project delivers a reproducible, leakage-aware eight-class ISIC research pipeline. ResNet50
with weighted sampling is the selected model, achieving held-out test macro F1 0.7178 and macro
AUROC 0.9554. EfficientNet-B0 offers a smaller checkpoint but lower balanced performance. The
results are credible for coursework and engineering evaluation, but healthy-skin behavior,
high-confidence errors, sensitivity gaps, missing subgroup data, and absent external validation
make clinical use inappropriate.

## References and project evidence

- ISIC 2019 Challenge, lesion diagnosis task: <https://challenge.isic-archive.com/landing/2019/>
- Project dataset audit: `reports/isic_only_data_audit.md`
- Preprocessing record: `docs/preprocessing.md`
- ResNet50 results: `reports/isic_resnet50_results.md`
- Backbone comparison: `reports/isic_backbone_comparison.md`
- Versioned configurations: `config/dataset.toml`, `config/isic_resnet50.toml`, and
  `config/isic_efficientnet_b0.toml`
