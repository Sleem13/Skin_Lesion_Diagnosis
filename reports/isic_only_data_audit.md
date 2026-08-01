# ISIC-only data audit

## Active scope

- Active root: `data/raw/isic2019`
- Valid dermoscopic images: 25,331
- Classes: 8
- Corrupt or unclassified images: 0
- Clinical images in active root: 0
- Preserved excluded clinical images: 11,325 under `data/raw/excluded-clinical`

## Class counts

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

## Duplicate-aware split

| Split | Images |
|---|---:|
| Train | 17,733 |
| Validation | 3,800 |
| Test | 3,798 |

The audit found 50 exact duplicate groups and 1,303 near-duplicate candidate groups. Duplicate
groups remain intact during deterministic split assignment. Two byte-identical cross-class groups
and 633 near-duplicate cross-class candidate groups require caution during future error analysis.

No training was run as part of this reformatting step.
