# ISIC-only backbone comparison

> Research and education only. Neither model is a diagnostic or triage device.

## Decision

**ResNet50 remains the selected inference backbone.** Model selection used validation macro F1,
not the held-out test set. ResNet50 achieved validation macro F1 0.7066 compared with 0.5806 for
EfficientNet-B0, an absolute advantage of 0.1260.

Both runs used the same audited eight-class manifest, duplicate-aware splits, 224 by 224 input,
weighted sampler, cross-entropy loss, seed 42, batch size 32, two classifier-head epochs, eight
fine-tuning epochs, AdamW optimizer, cosine scheduling, and CUDA mixed precision.

## Aggregate comparison

| Backbone | Selected epoch | Validation macro F1 | Test accuracy | Test balanced accuracy | Test macro F1 | Test macro AUROC OVR |
|---|---:|---:|---:|---:|---:|---:|
| **ResNet50** | 9 | **0.7066** | **0.7823** | **0.7146** | **0.7178** | **0.9554** |
| EfficientNet-B0 | 10 | 0.5806 | 0.7027 | 0.6606 | 0.6013 | 0.9276 |

EfficientNet-B0's local checkpoint is 16,371,174 bytes compared with 94,417,150 bytes for
ResNet50, a reduction of approximately 82.7%. That storage advantage does not compensate for the
validation macro-F1 loss in the current research objective.

## EfficientNet-B0 held-out test results

| Class | Support | Precision | Sensitivity | Specificity | F1 | AUROC OVR |
|---|---:|---:|---:|---:|---:|---:|
| Actinic keratoses | 130 | 0.3592 | 0.5692 | 0.9640 | 0.4405 | 0.9302 |
| Basal cell carcinoma | 498 | 0.6871 | 0.7189 | 0.9506 | 0.7026 | 0.9548 |
| Benign keratosis-like lesions | 393 | 0.5173 | 0.4555 | 0.9510 | 0.4844 | 0.8718 |
| Dermatofibroma | 36 | 0.5128 | 0.5556 | 0.9949 | 0.5333 | 0.9181 |
| Melanocytic nevi | 1,931 | 0.8848 | 0.7752 | 0.8956 | 0.8264 | 0.9230 |
| Melanoma | 678 | 0.5779 | 0.6563 | 0.8958 | 0.6146 | 0.8764 |
| Squamous cell carcinoma | 94 | 0.3647 | 0.6596 | 0.9708 | 0.4697 | 0.9491 |
| Vascular lesions | 38 | 0.6296 | 0.8947 | 0.9947 | 0.7391 | 0.9970 |

The EfficientNet run completed successfully on August 1, 2026, in approximately 10 minutes 43
seconds on an NVIDIA RTX 2000 Ada Generation GPU. Its local checkpoint is
`artifacts/isic-efficientnet-b0/best_model.pt` with SHA-256
`3d1a997243e374a1e2a00c095d7815dd175508a6b1066754b350c57331f9e934`.

## Limitations

This comparison covers one seed and one shared training schedule. It does not establish that
ResNet50 is universally superior to EfficientNet-B0. A deployment focused on storage, memory, or
latency would require measured inference benchmarks and could justify a different tradeoff.

Neither checkpoint has a healthy-skin, no-lesion, unknown, or out-of-distribution class. Healthy
skin can still receive a confident supported-class score, so the Streamlit interface must retain
its lesion-centered-input restriction and unsupported-input warnings.
