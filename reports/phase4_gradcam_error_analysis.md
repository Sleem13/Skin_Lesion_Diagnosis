# Phase 4 Grad-CAM and Error Analysis

> **Research and education only.** Grad-CAM is not a clinical explanation or proof of causal model
reasoning. This model is not a diagnostic device.

**Run date:** August 1, 2026  
**Selected model:** ResNet50 with weighted sampling  
**Checkpoint:** Phase 2 epoch 10  
**Target layer:** `layer4.2`

## Gallery output

The local gallery contains 28 overlays: one highest-confidence correct prediction and one
highest-confidence incorrect prediction for each true class. Cowpox and Measles had no incorrect
test prediction, so their second panel is the lowest-confidence correct prediction and is clearly
labeled as a fallback.

Open the local gallery at `artifacts/gradcam-gallery/index.html`. It includes:

- `index.html` — browsable table with true class, prediction, confidence, and overlay;
- `gallery.json` — reproducible selection metadata and source manifest paths;
- 28 JPEG overlays — center-cropped model input blended with its predicted-class activation map.

These files are deliberately ignored by Git because they contain derivatives of source images and
the clinical-subset redistribution license remains unresolved.

## Selection findings

The gallery includes high-confidence failures from every class that produced a test error. Examples
include:

| True class | Incorrect prediction | Confidence |
|---|---|---:|
| Actinic keratoses | Benign keratosis-like lesions | 0.999 |
| Basal cell carcinoma | Dermatofibroma | 1.000 |
| Benign keratosis-like lesions | Basal cell carcinoma | 0.996 |
| Dermatofibroma | Squamous cell carcinoma | 0.988 |
| Melanocytic nevi | Vascular lesions | 1.000 |
| Melanoma | Basal cell carcinoma | 1.000 |
| Squamous cell carcinoma | Actinic keratoses | 0.999 |
| Chickenpox | Monkeypox | 1.000 |
| HFMD | Cowpox | 0.951 |
| Monkeypox | Chickenpox | 0.950 |

These values show that softmax confidence is not calibrated reliability. A model can be nearly
certain and wrong, including on clinically consequential pairs. Calibration analysis is therefore
recommended before any decision-support interpretation.

## Visual QA

Representative dermoscopic and clinical overlays were visually inspected after generation. The
maps are correctly registered to the 224-pixel center-cropped inputs and contain non-uniform spatial
activation. Some maps concentrate on lesion/rash regions, but that observation must not be elevated
to a claim that the model learned clinically valid morphology. Background, acquisition, compression,
and collection-source cues may still contribute.

## Error-analysis interpretation

Quantitative Phase 2 results showed only two cross-domain errors in 5,496 test images, so most
failures occur within a domain. The Grad-CAM gallery reinforces the need to analyze:

1. Melanoma versus Melanocytic nevi, the largest bidirectional confusion pair.
2. Actinic keratoses, SCC, and benign keratosis-like lesions, where sensitivity remains limited.
3. Chickenpox versus Monkeypox and other clinical rash pairs despite high aggregate clinical scores.
4. Whether high-performing clinical classes are using disease morphology or collection-specific
   shortcuts.

## Reproduction

```powershell
skin-lesion interpret \
  --checkpoint artifacts/phase2-weighted-sampler/best_model.pt \
  --output-dir artifacts/gradcam-gallery
```

The command scans the audited test split, selects cases deterministically from model outputs,
generates predicted-class Grad-CAM, and writes the local HTML gallery.

