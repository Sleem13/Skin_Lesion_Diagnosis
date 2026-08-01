# ISIC-only ResNet50 results

> Research and education only. This model is not a diagnostic or triage device and must not be
> used for patient-care decisions.

## Run status

The ISIC-only ResNet50 run completed successfully on August 1, 2026. Training used the audited,
duplicate-aware manifest and the settings in `config/isic_resnet50.toml`. The process completed all
10 configured epochs and wrote validation and held-out test evaluations.

| Run detail | Value |
|---|---|
| Backbone | ImageNet-pretrained ResNet50 |
| Device | NVIDIA RTX 2000 Ada Generation, 16,380 MiB |
| PyTorch | 2.5.1+cu121 |
| torchvision | 0.20.1+cu121 |
| CUDA runtime | 12.1 |
| NVIDIA driver | 596.72 |
| Logged elapsed time | Approximately 10 minutes 34 seconds |
| Selected checkpoint epoch | 9 |
| Selection criterion | Highest validation macro F1 |
| Checkpoint | `artifacts/isic-resnet50/best_model.pt` (local, Git-ignored) |
| Checkpoint SHA-256 | `496e6a0c40832e1f1714bab4537345177632800d72edffcb65f857e1045cd937` |

## Aggregate results

| Split | Images | Accuracy | Balanced accuracy | Macro F1 | Macro AUROC OVR |
|---|---:|---:|---:|---:|---:|
| Validation | 3,800 | 0.7782 | 0.7030 | 0.7066 | 0.9566 |
| Test | 3,798 | 0.7823 | 0.7146 | 0.7178 | 0.9554 |

The test set was evaluated after checkpoint selection. It was not used to choose an epoch or tune
the preprocessing pipeline.

## Held-out test results by class

| Class | Support | Precision | Sensitivity | Specificity | F1 | AUROC OVR |
|---|---:|---:|---:|---:|---:|---:|
| Actinic keratoses | 130 | 0.6174 | 0.5462 | 0.9880 | 0.5796 | 0.9436 |
| Basal cell carcinoma | 498 | 0.7365 | 0.8474 | 0.9542 | 0.7880 | 0.9770 |
| Benign keratosis-like lesions | 393 | 0.6196 | 0.6590 | 0.9533 | 0.6387 | 0.9271 |
| Dermatofibroma | 36 | 0.8750 | 0.5833 | 0.9992 | 0.7000 | 0.9613 |
| Melanocytic nevi | 1,931 | 0.8991 | 0.8400 | 0.9025 | 0.8685 | 0.9480 |
| Melanoma | 678 | 0.6657 | 0.7139 | 0.9221 | 0.6890 | 0.9143 |
| Squamous cell carcinoma | 94 | 0.6000 | 0.6064 | 0.9897 | 0.6032 | 0.9734 |
| Vascular lesions | 38 | 0.8333 | 0.9211 | 0.9981 | 0.8750 | 0.9988 |

## Interpretation and limitations

The macro metrics are materially lower than overall accuracy because the dataset is imbalanced.
Sensitivity is weakest for actinic keratoses and dermatofibroma, and the small support for several
classes makes their estimates uncertain. Melanoma sensitivity is 0.7139; this is insufficient for
clinical use and must not be interpreted as a safety claim.

The audit identified two exact cross-class duplicate groups and 633 perceptual near-duplicate
cross-class candidates. Duplicate groups were kept within one split, but label conflicts and
visually similar lesions remain important error-analysis targets. Perceptual-hash candidates need
visual review before drawing conclusions about individual failures.

The model was trained and evaluated on ISIC dermoscopic imagery. Performance does not establish
generalization to clinical photographs, different acquisition devices, prospective cohorts, or
real-world prevalence. External validation, calibration analysis, subgroup analysis, and clinical
review are outside this completed run.

A post-training pipeline smoke test successfully loaded the checkpoint on CUDA and generated
normalized probabilities and a 224 by 224 Grad-CAM overlay. Its deterministic test example was an
actinic keratosis that the model incorrectly labeled squamous cell carcinoma with softmax 0.9829.
One example is not an aggregate evaluation, but this high-confidence error directly demonstrates
why softmax must not be presented as calibrated certainty.

## Local artifacts

The following generated files are intentionally excluded from Git:

- `best_model.pt`
- `history.csv`
- `training.log`
- validation and test metric JSON files
- validation and test confusion-matrix CSV files

The source configuration, preprocessing record, and this results summary are version-controlled so
the local artifact can be traced without publishing the 94 MB checkpoint.
