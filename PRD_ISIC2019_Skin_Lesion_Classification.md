# Product Requirements Document

## ISIC 2019 Skin Lesion Classification

| Field | Final detail |
|---|---|
| Document status | Implementation verified; final reporting phase |
| Author | Muhammad |
| Date | August 1, 2026 |
| Version | 2.0 - final ISIC-only scope |
| Dataset | ISIC 2019 dermoscopic images, eight supported lesion classes |
| Framework | PyTorch transfer learning |
| Selected model | ResNet50 with weighted sampling and cross-entropy |
| Intended use | Coursework and research demonstration only |

> **Research and education only.** This project is not a diagnostic or triage device and must not
> be used for patient-care decisions.

## 1. Final scope decision

The initial planning document described a 14-class composite dataset containing eight ISIC
dermoscopic classes and six unrelated clinical-photo classes. During implementation, the project
was deliberately narrowed to the official eight-class ISIC lesion task. The clinical photographs
were removed from the active data root and preserved locally under `data/raw/excluded-clinical`.

This revision supersedes the former composite requirements. Historical composite reports remain
in `reports/` for traceability but are not evidence for the final model.

The supported classes are:

1. Actinic keratoses
2. Basal cell carcinoma
3. Benign keratosis-like lesions
4. Dermatofibroma
5. Melanocytic nevi
6. Melanoma
7. Squamous cell carcinoma
8. Vascular lesions

Healthy skin, images without a centered lesion, ordinary clinical photographs, and unknown
conditions are outside the label space. The model always compares an input with the eight
supported lesion classes; its softmax output cannot establish that a lesion exists.

## 2. Product objective

Build a reproducible PyTorch pipeline that audits ISIC images, prevents duplicate leakage,
trains and compares transfer-learning backbones, evaluates class-imbalanced performance, provides
Grad-CAM research output, and exposes a guarded local Streamlit interface.

The project serves two goals:

- produce a rigorous coursework artifact with reproducible code and final documentation;
- demonstrate a research workflow for dermoscopic classification without making clinical claims.

## 3. Final dataset requirements

| Requirement | Verified outcome |
|---|---|
| Active root | `data/raw/isic2019` |
| Valid images | 25,331 |
| Classes | 8 ISIC dermoscopic lesion classes |
| Corrupt or unclassified images | 0 |
| Excluded clinical images | 11,325, preserved locally and excluded from Git |
| Split | Duplicate-aware 70/15/15 target with seed 42 |
| Actual split sizes | 17,733 train; 3,800 validation; 3,798 test |
| Exact duplicate groups | 50 |
| Near-duplicate candidate groups | 1,303 at dHash Hamming radius 4 |
| Cross-class risks | 2 exact groups and 633 near-duplicate candidate groups |

Duplicate groups are indivisible during split assignment. The generated manifest is the source of
truth for data loading; vendor folder splits are not used by training.

## 4. Functional requirements and verification

| ID | Requirement | Status | Verification |
|---|---|---|---|
| FR1 | Audit the raw dataset and create a definitive manifest | Complete | Manifest and audit summary cover 25,331 valid images |
| FR2 | Create approximately stratified train/validation/test splits | Complete | Seeded 17,733/3,800/3,798 assignment |
| FR3 | Detect duplicates before splitting and prevent leakage | Complete | SHA-256 plus perceptual dHash grouping precedes assignment |
| FR4 | Address class imbalance | Complete | Inverse-frequency `WeightedRandomSampler` is used for training |
| FR5 | Define preprocessing for the active image domain | Complete | ISIC-specific training augmentation and deterministic evaluation transforms documented |
| FR6 | Apply rotation, flip, crop, and restrained color augmentation | Complete | Implemented only for the training split |
| FR7 | Compare ResNet50 and EfficientNet | Complete | ResNet50 and EfficientNet-B0 trained under the same schedule |
| FR8 | Select an architecture using validation evidence | Complete | ResNet50 selected by validation macro F1, not test performance |
| FR9 | Use staged transfer learning | Complete | Two head-only epochs followed by eight final-stage fine-tuning epochs |
| FR10 | Justify loss and imbalance handling | Complete | Ordinary cross-entropy paired with weighted sampling; no double weighting |
| FR11 | Use CUDA mixed precision | Complete | Both final runs completed on NVIDIA RTX 2000 Ada Generation |
| FR12 | Report accuracy, balanced accuracy, macro F1, AUROC, sensitivity, specificity, and confusion matrix | Complete | Validation and held-out test artifacts generated for both backbones |
| FR13 | Analyze major confusion patterns | Complete | Nevus/melanoma is the dominant bidirectional confusion |
| FR14 | Provide Grad-CAM interpretability | Partial | Grad-CAM is implemented, unit-tested, and available in Streamlit; a full final-checkpoint gallery for every class is not included |
| FR15 | Provide an annotated notebook | Partial | Existing notebook documents the historical composite experiments and must not be treated as the final eight-class result |
| FR16 | Provide a written Word/PDF report | Complete | Final ISIC-only DOCX and PDF regenerated from verified artifacts |
| FR17 | Provide a condensed presentation | Complete | Final ISIC-only PPTX regenerated with the selected results and limitations |
| FR18 | Document setup, reproduction, and limitations | Complete | README and preprocessing record updated |

## 5. Training specification

| Setting | Final value |
|---|---|
| Input size | 224 x 224 RGB |
| Normalization | ImageNet mean and standard deviation |
| Batch size | 32 |
| Seed | 42 |
| Workers | 4 |
| Sampling | Weighted sampling with replacement |
| Loss | Cross-entropy, label smoothing 0 |
| Head stage | 2 epochs at learning rate 0.001 |
| Fine-tuning stage | 8 epochs at learning rate 0.0001 |
| Optimizer | AdamW, weight decay 0.0001 |
| Scheduler | Cosine annealing within each stage |
| Mixed precision | Enabled on CUDA |
| Selection rule | Highest validation macro F1 |

## 6. Final model decision

| Backbone | Selected epoch | Validation macro F1 | Test accuracy | Test balanced accuracy | Test macro F1 | Test macro AUROC |
|---|---:|---:|---:|---:|---:|---:|
| **ResNet50** | 9 | **0.7066** | **0.7823** | **0.7146** | **0.7178** | **0.9554** |
| EfficientNet-B0 | 10 | 0.5806 | 0.7027 | 0.6606 | 0.6013 | 0.9276 |

ResNet50 remains the selected inference model because it leads validation macro F1 by 0.1260.
EfficientNet-B0 is approximately 82.7% smaller on disk, but model selection prioritizes balanced
classification quality rather than checkpoint size.

## 7. Interface requirements

The local Streamlit application must:

- load only the selected eight-class ResNet50 checkpoint;
- never start training automatically;
- require explicit confirmation before launching a training process;
- state that only lesion-centered dermoscopic images are supported;
- state that healthy skin, no-lesion inputs, and clinical photographs are unsupported;
- describe the output as the most similar supported class, not a diagnosis;
- warn that softmax scores are not calibrated certainty;
- show Grad-CAM only as a research visualization, not proof of clinical reasoning.

## 8. Non-functional requirements

| Category | Final requirement |
|---|---|
| Reproducibility | Fixed seeds, versioned TOML configurations, manifest-driven loading, logged history |
| Hardware | CUDA required for practical full training; bounded CPU smoke mode only |
| Code quality | Ruff formatting/lint, mypy, and automated tests must pass |
| Data governance | Raw data, manifests, logs, and checkpoints remain excluded from Git |
| Ethics | Every external-facing artifact carries a research-only disclaimer |
| Reporting | Metrics must identify split, sample count, selection method, and limitations |

## 9. Acceptance criteria

- [x] End-to-end audit, training, evaluation, inference, and reporting pipeline implemented.
- [x] Macro F1 and per-class sensitivity reported for all eight supported classes.
- [x] Two transfer-learning backbones compared under a shared protocol.
- [x] Final checkpoint selected using validation macro F1.
- [x] Duplicate-aware held-out test split used once for final reporting.
- [x] Streamlit interface includes explicit unsupported-input guardrails.
- [x] Word, PDF, Markdown, PPTX, README, and preprocessing documentation updated.
- [ ] Full final-checkpoint correct/incorrect Grad-CAM gallery for every class.
- [ ] Final eight-class notebook refresh; the retained notebook is historical.

## 10. Clinical and ethical limitations

- The model has no healthy, no-lesion, unknown, or out-of-distribution class.
- A high softmax score can occur for unsupported or incorrectly classified images.
- Test melanoma sensitivity is 0.7139 and does not support clinical use.
- Skin-tone, demographic, anatomical-site, and acquisition metadata are unavailable.
- No prospective, external-hospital, calibration, subgroup, or regulatory validation was performed.
- Small class supports make several per-class estimates uncertain.
- Cross-class duplicate candidates and possible label conflicts remain error-analysis risks.
- ISIC-derived data is non-commercial research data; source licensing and attribution apply.

## 11. Final deliverables

- `README.md`
- `docs/preprocessing.md`
- `reports/isic_only_data_audit.md`
- `reports/isic_resnet50_results.md`
- `reports/isic_backbone_comparison.md`
- `reports/final/ISIC2019_Skin_Lesion_Classification_Report.md`
- `reports/final/ISIC2019_Skin_Lesion_Classification_Report.docx`
- `output/pdf/ISIC2019_Skin_Lesion_Classification_Report.pdf`
- `reports/final/ISIC2019_Skin_Lesion_Classification_Summary.pptx`

Generated data and model artifacts remain local under `data/processed/` and `artifacts/`.
