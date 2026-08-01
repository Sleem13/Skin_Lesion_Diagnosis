# Product Requirements Document (PRD)
## Multi-Class Skin Lesion & Viral Skin Disease Classification — Composite ISIC 2019 Dataset (PyTorch Transfer Learning)

| Field | Detail |
|---|---|
| **Document status** | Draft — Planning phase only (no implementation yet) |
| **Author** | Muhammad |
| **Date** | August 1, 2026 |
| **Version** | 1.1 (updated — dataset scope confirmed from actual folder listing) |
| **Dataset source** | [ISIC 2019 Skin Lesion Images for Classification — Kaggle (salviohexia)](https://www.kaggle.com/datasets/salviohexia/isic-2019-skin-lesion-images-for-classification) |
| **Primary framework** | PyTorch (transfer learning) |
| **Track(s)** | Coursework deliverable + Hospital Analytics R&D exploration |

---

## 1. Purpose

Design and scope a deep learning image classification system that assigns dermoscopic skin lesion images to their diagnostic category using the ISIC 2019 dataset. The project serves two simultaneous goals:

1. **Coursework deliverable** — a rigorous, well-documented CNN/transfer-learning project suitable for academic submission and evaluation.
2. **Hospital Analytics R&D exploration** — a technically credible proof-of-concept for how CNN-based triage/decision-support tooling could plug into a hospital analytics workflow (with explicit non-diagnostic framing — see Section 12).

This document defines *what* will be built and *why*. No code, notebooks, or environment setup are produced at this stage.

---

## 2. Background

The ISIC (International Skin Imaging Collaboration) 2019 Challenge dataset is a widely used benchmark for dermoscopic image classification, originally released with 25,331 training images across **8 official diagnostic classes**: Melanoma (MEL), Melanocytic Nevus (NV), Basal Cell Carcinoma (BCC), Actinic Keratosis (AK), Benign Keratosis (BKL), Dermatofibroma (DF), Vascular Lesion (VASC), and Squamous Cell Carcinoma (SCC).

✅ **Scope confirmed from the actual delivered folder structure:** this Kaggle repackaging is a **composite dataset of 14 classes**, not the original 8. It merges the 8 official ISIC dermoscopic lesion classes above with **6 additional classes of viral/infectious skin disease clinical photos**: Chickenpox, Cowpox, Healthy, HFMD (Hand-Foot-and-Mouth Disease), Measles, and Monkeypox.

This is a materially different — and materially more interesting — problem than pure ISIC classification, and it changes the project's framing in two important ways:

1. **Two distinct image domains are mixed in one label space.** The 8 ISIC classes are close-up, magnified **dermoscopic** images (specialist equipment, standardized framing). The 6 added classes are almost certainly ordinary **clinical/smartphone-style photographs** of skin rashes (different lighting, framing, resolution, and background variability). This domain heterogeneity is now a first-class design concern (see Section 6 and 7.1), not an edge case.
2. **The clinical question broadens.** It's no longer only "what type of dermoscopic lesion is this" (oncologic triage) — it now also includes "which infectious/viral rash is this" (public-health-relevant differential, notably monkeypox vs. chickenpox vs. measles, which are commonly confused visually). Both problems are legitimate, but they carry different clinical stakes and downstream actions, which the reporting must not blur together (see Section 12).

---

## 3. Problem Statement

Manual visual assessment of skin conditions is time-intensive and subject to inter-observer variability across two related but distinct problems present in this dataset: (1) dermoscopic lesion triage, where categories such as melanoma vs. benign nevus can appear visually similar even to trained clinicians, and (2) infectious rash differentiation, where visually similar viral exanthems (e.g., monkeypox, chickenpox, measles) require different public-health responses despite overlapping presentation. A well-validated multi-class CNN classifier can serve as a **decision-support reference point** — never a standalone diagnostic tool — and as a technically rigorous demonstration of applied deep learning on a clinically grounded, imbalanced, multi-domain medical imaging dataset.

---

## 4. Goals & Objectives

| # | Goal | Success Indicator |
|---|---|---|
| G1 | Build a reproducible PyTorch transfer-learning pipeline for full multi-class classification of all lesion categories present in the dataset | Pipeline runs end-to-end on a fresh environment from raw images to evaluation report |
| G2 | Achieve strong, clinically meaningful performance despite class imbalance | Macro-averaged F1 and per-class sensitivity reported, not just overall accuracy |
| G3 | Produce coursework-ready documentation and a hospital-analytics-style reporting layer | Notebook + written report + presentation-ready summary (Markdown/PDF/PPTX) |
| G4 | Make model behavior interpretable | Grad-CAM (or equivalent) visualizations for a representative sample per class |
| G5 | Establish a defensible ethical/clinical framing | Explicit non-diagnostic disclaimer and bias/limitations section in all deliverables |

### Non-Goals (Out of Scope)
- Regulatory-grade clinical validation or FDA/CE-style claims
- Real-time or production deployment (API, mobile app, hospital EMR integration)
- Prospective clinical trial or patient-facing tooling
- Multi-modal fusion with patient metadata (age, sex, anatomical site) — flagged as a **possible Phase 2 extension**, not in this PRD's core scope

---

## 5. Users & Stakeholders

| Stakeholder | Interest |
|---|---|
| Muhammad (author) | Coursework grade, portfolio artifact, applied hospital-AI R&D skill-building |
| Course instructor | Technical rigor, correct methodology, clear evaluation, academic presentation quality |
| Hospital analytics function (internal R&D framing) | Feasibility signal for future CNN-assisted triage tooling; reporting format compatibility with existing dashboard/PPTX workflow |
| End clinicians (indirect, illustrative only) | Would eventually need interpretability and reliability guarantees this PRD's scope does *not* certify |

---

## 6. Dataset Requirements

| Item | Requirement |
|---|---|
| Source | Kaggle: `salviohexia/isic-2019-skin-lesion-images-for-classification` |
| Class count | **14 confirmed classes** (from delivered folder listing): Actinic keratoses, Basal cell carcinoma, Benign keratosis-like lesions, Dermatofibroma, Melanocytic nevi, Melanoma, Squamous cell carcinoma, Vascular lesions (8 ISIC dermoscopic classes) + Chickenpox, Cowpox, Healthy, HFMD, Measles, Monkeypox (6 clinical-photo viral disease classes) |
| Volume | Per-class image counts not yet audited — required in Phase 0 before any imbalance strategy is finalized |
| Domain heterogeneity | Two distinct image capture domains in one label space: standardized dermoscopic close-ups (8 ISIC classes) vs. variable clinical/smartphone-style photographs (6 viral-disease classes) — treated as a primary risk, not a footnote |
| Known data-quality risks | Likely severe class imbalance both within the ISIC subset (NV typically dominates) and between the two domains (viral-disease folders are typically far smaller than the ISIC archive); duplicate/near-duplicate images within the ISIC subset (documented in prior literature); the 6 non-ISIC classes commonly draw from web-sourced image collections with less rigorous ground-truth verification than ISIC's clinically confirmed diagnoses — provenance to be checked in Phase 0, not assumed |
| Licensing | CC-BY-NC applies to the ISIC-derived portion; licensing for the 6 added viral-disease classes is **unconfirmed** and must be checked before any external publication of the report |

---

## 7. Functional Requirements

### 7.1 Data Pipeline
- FR1: Ingest and validate the 14-class raw folder structure; produce a definitive per-class image-count manifest
- FR2: Stratified train/validation/test split preserving class proportions across all 14 classes
- FR3: Duplicate/near-duplicate detection prior to splitting, focused on the ISIC dermoscopic subset (to prevent leakage across splits)
- FR4: Class-imbalance-aware sampling strategy (weighted sampler and/or class-weighted loss), sized to handle imbalance both within the ISIC subset and between the two domains
- FR5: Domain-aware preprocessing decision — determine whether the ISIC (dermoscopic) and viral-disease (clinical-photo) subsets need separate normalization/augmentation pipelines, or whether a single unified pipeline is adequate; document the choice and rationale
- FR6: Augmentation pipeline (rotation, flip, color jitter, and domain-appropriate transforms) sized to the smallest classes

### 7.2 Modeling
- FR7: Transfer-learning backbones evaluated: ResNet50 (baseline) and at least one EfficientNet variant (e.g., EfficientNet-B0/B3) as comparison
- FR8: Model architecture decision — single unified 14-class classifier vs. two-stage/hierarchical model (domain classifier → domain-specific lesion/disease classifier); decision justified empirically in Phase 0/1, not assumed upfront
- FR9: Fine-tuning strategy defined (frozen backbone → staged unfreezing) rather than full retraining from scratch
- FR10: Loss function selection justified against class imbalance (e.g., class-weighted cross-entropy or focal loss)
- FR11: Mixed-precision training and GPU (CUDA) execution, consistent with prior environment setup conventions

### 7.3 Evaluation
- FR12: Metrics beyond raw accuracy: macro F1, per-class sensitivity/specificity, balanced accuracy, multi-class AUROC (one-vs-rest), confusion matrix — reported both overall and split by domain (ISIC vs. viral-disease subset)
- FR13: Error analysis on most-confused class pairs, both within-domain (e.g., melanoma vs. benign nevus) and cross-domain (e.g., any viral-rash images misclassified as dermoscopic lesions or vice versa)
- FR14: Interpretability layer — Grad-CAM or comparable saliency method on representative correct/incorrect predictions per class

### 7.4 Reporting Deliverables
- FR15: Annotated Jupyter notebook (EDA → modeling → evaluation)
- FR16: Written report suitable for academic submission (Word/PDF)
- FR17: Condensed presentation-ready summary (PPTX or Markdown-to-slide format), consistent with existing hospital analytics reporting conventions
- FR18: README documenting environment, reproduction steps, and known limitations

---

## 8. Non-Functional Requirements

| Category | Requirement |
|---|---|
| Reproducibility | Fixed seeds, versioned environment file, documented hardware assumptions |
| Hardware | GPU (CUDA) required for practical training times; CPU fallback documented but not optimized |
| Code quality | Modular, commented, no hard-coded paths; production-quality style consistent with prior EDA notebook work |
| Documentation | Every design decision (backbone choice, loss function, imbalance strategy) justified in-notebook and in the report |
| Ethics/compliance | CC-BY-NC attribution honored; explicit "not a diagnostic device" disclaimer in every external-facing deliverable |

---

## 9. Technical Approach Summary

- **Framework:** PyTorch (`torchvision` for backbones/transforms; `albumentations` optional for advanced augmentation)
- **Backbones:** ResNet50 as baseline; EfficientNet-B0/B3 as comparison arm
- **Architecture shape:** unified 14-class head vs. hierarchical (domain → subtype) — both prototyped at small scale in Phase 1 before committing
- **Imbalance handling:** `WeightedRandomSampler` and/or class-weighted / focal loss — final choice justified empirically, not assumed, and evaluated separately for within-ISIC imbalance and cross-domain imbalance
- **Validation strategy:** Stratified hold-out, with k-fold cross-validation as a stretch goal if time allows
- **Interpretability:** Grad-CAM overlays included in the final report, not just the notebook
- **Experiment tracking:** Lightweight (structured run logs/CSV); external tools (e.g., MLflow/W&B) noted as optional, not required

---

## 10. Milestones & Phased Plan

| Phase | Scope | Key Output |
|---|---|---|
| Phase 0 | Data audit — confirm true class count/structure, check for duplicates and imbalance severity | Finalized class manifest + EDA notebook |
| Phase 1 | Baseline model (ResNet50, minimal augmentation) | Baseline metrics report |
| Phase 2 | Imbalance handling + augmentation tuning | Improved macro F1 vs. baseline |
| Phase 3 | EfficientNet comparison arm + backbone selection | Comparative benchmark table |
| Phase 4 | Interpretability (Grad-CAM) + error analysis | Annotated failure-case gallery |
| Phase 5 | Final reporting (Word/PDF report, PPTX summary, README) | Submission-ready deliverable set |

*(Durations intentionally omitted — to be timeboxed once Phase 0 confirms real class/data scope.)*

---

## 11. Success Metrics / Acceptance Criteria

- Full pipeline runs end-to-end without manual intervention
- Macro F1 and per-class sensitivity reported for **every** confirmed class, not just aggregate accuracy
- At least two backbone architectures formally compared with a documented selection rationale
- Interpretability visualizations included for both correct and misclassified samples
- All deliverables carry an explicit non-diagnostic-use disclaimer

---

## 12. Ethical & Clinical Considerations

- This system is a **research/educational artifact**, not a diagnostic or triage device, and must be labeled as such in every deliverable.
- ISIC-derived datasets are known in the literature to have **skin-tone and demographic representation imbalances**; this limitation must be stated explicitly in the final report rather than implied.
- **The 14-class label space mixes two clinically different kinds of condition** — oncologic/dermatologic lesions (malignancy risk) and infectious viral diseases (public-health/contagion risk). The reporting must never present these as a single undifferentiated "skin disease classifier"; a misclassification between a malignancy category and an infectious-disease category is a categorically different kind of error than a misclassification within either group, and this must be called out explicitly in the error analysis (FR13).
- Public datasets of monkeypox/chickenpox/measles-type images have, in the broader literature, sometimes relied on web-scraped or loosely curated sources with weaker ground-truth verification than clinically confirmed ISIC diagnoses. This project should verify and state the actual provenance of the 6 non-ISIC classes in this specific dataset during Phase 0 rather than assume either way, and disclose whatever is found.
- No patient-identifying information is expected in this public dataset, but licensing (CC-BY-NC for the ISIC portion; unconfirmed for the added classes) and attribution requirements must be honored in any published output.

---

## 13. Open Questions / Confirmation Needed Before Build

1. **Unified vs. hierarchical model architecture** — should this be one 14-way classifier, or a two-stage model (domain → subtype)? Recommend deciding empirically in Phase 1 rather than upfront.
2. **Per-class image counts** — how severe is the imbalance, both within the ISIC subset and between the ISIC and viral-disease subsets? Required before finalizing the sampling/loss strategy.
3. **Provenance and licensing of the 6 added classes** (Chickenpox, Cowpox, Healthy, HFMD, Measles, Monkeypox) — source and license unconfirmed; needed before any external publication of results.
4. Solo effort or team-based (prior coursework projects have involved a 5-person team) — affects scope and division of labor.
5. Target compute environment — local GPU vs. cloud (Colab/Kaggle kernels) — affects batch size and training time assumptions.
6. Whether the hospital-analytics R&D angle requires a Power BI-facing output in addition to the PPTX/Word deliverables, consistent with prior reporting work.

---

## 14. Appendix — Confirmed 14-Class Dataset Structure

| Folder / Class | Domain | Nature |
|---|---|---|
| Actinic keratoses | ISIC dermoscopic | Pre-malignant lesion |
| Basal cell carcinoma | ISIC dermoscopic | Malignant lesion |
| Benign keratosis-like lesions | ISIC dermoscopic | Benign lesion |
| Dermatofibroma | ISIC dermoscopic | Benign lesion |
| Melanocytic nevi | ISIC dermoscopic | Benign lesion (mole) |
| Melanoma | ISIC dermoscopic | Malignant lesion |
| Squamous cell carcinoma | ISIC dermoscopic | Malignant lesion |
| Vascular lesions | ISIC dermoscopic | Benign vascular lesion |
| Chickenpox | Clinical photo | Viral infectious disease |
| Cowpox | Clinical photo | Viral infectious disease |
| HFMD | Clinical photo | Viral infectious disease (Hand-Foot-and-Mouth) |
| Measles | Clinical photo | Viral infectious disease |
| Monkeypox | Clinical photo | Viral infectious disease |
| Healthy | Clinical photo | No condition (negative/control class) |

*Confirmed directly from the delivered folder listing. Per-class image counts, exact image domain per folder, and licensing/provenance of the 6 non-ISIC classes remain to be audited in Phase 0.*
