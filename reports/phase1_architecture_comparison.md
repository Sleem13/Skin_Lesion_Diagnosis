# Phase 1 Architecture Comparison

## Question

Should the project retain one unified 14-class head, or impose a two-stage domain-to-class
decision rule?

## Prototype

The comparison uses the selected ResNet50 checkpoint and the duplicate-isolated test split. The
unified arm takes the largest of the 14 class probabilities. The hierarchical proxy first sums
class probabilities within the ISIC and clinical domains, chooses the larger domain posterior,
masks classes outside that domain, and then chooses the largest remaining class probability.

This is a deterministic routing prototype, not a separately trained clinical model. It isolates
whether an explicit domain boundary improves decisions while holding features and class scores
constant.

## Result

| Architecture | Test macro F1 |
|---|---:|
| Unified 14-class head | 0.830563 |
| Hierarchical routing proxy | 0.830563 |

The routing proxy changed no final test decisions and provided no macro-F1 improvement. The
unified head is therefore selected because it is simpler, avoids routing-error propagation, and
already makes only two cross-domain errors on 5,496 held-out images.

Reproduce the comparison with:

```powershell
skin-lesion compare-architecture
```

Raw outputs are written to `artifacts/architecture-comparison` and remain ignored by Git.

This is a research/educational comparison, not evidence of clinical readiness.
