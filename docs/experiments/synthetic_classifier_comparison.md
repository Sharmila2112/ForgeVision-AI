# Classifier comparison

Same manifest, split and seed (0); 2 epochs; no pretrained weights.

| Architecture | Test accuracy | Test macro-F1 | Test AUROC | Status |
|---|---|---|---|---|
| small_cnn | 0.333 | 0.167 | 0.924 | synthetic_smoke |
| resnet18 | 0.333 | 0.167 | 0.776 | synthetic_smoke |
| vit_small | 0.333 | 0.167 | 0.732 | synthetic_smoke |

Numbers are exactly those recorded in each run's metadata.json. A single seed and few epochs do not establish a ranking.
