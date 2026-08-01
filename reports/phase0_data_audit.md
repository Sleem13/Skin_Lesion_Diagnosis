# Phase 0 Data Audit — Composite Skin Lesion Dataset

> **Research and education only.** This project is not a diagnostic device and these findings
> must not be used to make patient-care decisions.

**Audit date:** August 1, 2026  
**Audit tool version:** 0.1.0  
**Local dataset:** `data/raw/isic2019-composite` (not tracked by Git)

## Executive summary

The delivered dataset contains 36,656 readable JPEG images across all 14 configured classes.
No corrupt images or images outside recognized class folders were found. The class distribution
is severely imbalanced: Melanocytic nevi contains 12,875 images while Dermatofibroma contains
239, a ratio of approximately 53.9:1. The ISIC domain contains 25,331 images and the clinical
domain contains 11,325.

The supplied train/validation/test folders must not be used as delivered. The audit found 319
exact-duplicate groups, containing 641 images, that span those original splits. A further 1,503
perceptual-hash candidate groups span the original splits and require visual confirmation. The
generated manifest instead assigns each exact/perceptual candidate group to one deterministic
70/15/15 split to reduce leakage risk.

## Confirmed class manifest

| Class | Domain | Images | Train | Validation | Test |
|---|---:|---:|---:|---:|---:|
| Actinic keratoses | ISIC | 867 | 607 | 130 | 130 |
| Basal cell carcinoma | ISIC | 3,323 | 2,326 | 499 | 498 |
| Benign keratosis-like lesions | ISIC | 2,624 | 1,837 | 394 | 393 |
| Dermatofibroma | ISIC | 239 | 167 | 36 | 36 |
| Melanocytic nevi | ISIC | 12,875 | 9,013 | 1,931 | 1,931 |
| Melanoma | ISIC | 4,522 | 3,166 | 678 | 678 |
| Squamous cell carcinoma | ISIC | 628 | 440 | 94 | 94 |
| Vascular lesions | ISIC | 253 | 177 | 38 | 38 |
| Chickenpox | Clinical | 1,125 | 787 | 169 | 169 |
| Cowpox | Clinical | 990 | 693 | 149 | 148 |
| Healthy | Clinical | 1,710 | 1,197 | 257 | 256 |
| HFMD | Clinical | 2,415 | 1,691 | 362 | 362 |
| Measles | Clinical | 825 | 577 | 124 | 124 |
| Monkeypox | Clinical | 4,260 | 2,982 | 639 | 639 |
| **Total** | **Both** | **36,656** | **25,660** | **5,500** | **5,496** |

## Integrity and duplicate findings

| Check | Result |
|---|---:|
| Valid images | 36,656 |
| Corrupt images | 0 |
| Unclassified images | 0 |
| Exact duplicate groups | 979 |
| Exact cross-class groups | 2 |
| Near-duplicate candidate groups (dHash radius 4) | 3,046 |
| Near-duplicate candidate groups crossing classes | 644 |
| Largest near-duplicate candidate group | 157 images |

Perceptual hashes are a screening mechanism, not proof that two images are duplicates. Candidate
groups, especially cross-class groups, need contact-sheet review before images are removed or
labels are changed. The two exact cross-class conflicts are higher-priority label-quality issues:
both contain byte-identical files labeled as Melanocytic nevi in one location and Melanoma in
another.

## Provenance discrepancy

The PRD names the Kaggle package
`salviohexia/isic-2019-skin-lesion-images-for-classification`. The README bundled with the moved
dataset instead identifies `ahmedxc4/skin-ds` and says it merges ISIC 2019/HAM-derived material
with MSLDv2.0. That README cites the MSLDv2.0 paper but does not state a redistribution license
for the clinical-photo subset. This discrepancy must be resolved against the actual download
record and Kaggle dataset page before external publication.

The bundled README also says “15 categories” while listing and delivering 14. The observed folder
structure and this audit confirm 14.

## Phase 0 decisions

1. Reject the supplied split assignments because exact leakage is confirmed.
2. Use the generated group-aware manifest as the source of split membership.
3. Visually review cross-class exact and near-duplicate candidates before training.
4. Compare unified and hierarchical models empirically, as required by the PRD.
5. Start the ResNet50 baseline with class-weighted cross-entropy; compare weighted sampling as a
   controlled Phase 2 experiment rather than combining both without evidence.
6. Report metrics overall and separately for the ISIC and clinical domains.

## Local generated artifacts

- `data/processed/manifest.csv`
- `data/processed/audit_summary.json`

Both are derived local data and intentionally ignored by Git. Rerun the audit with:

```powershell
skin-lesion audit --data-root data/raw/isic2019-composite
```

