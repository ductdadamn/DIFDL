# MEF V3 generalization gate — job 0021

Development-only results, not the common group test benchmark. Four runs, 25 epochs each; 3,498 original training images, 755 validation images. Seeds 42/43. Same S0 architecture. G1 adds whole-image photometric augmentation at probability 0.5.

## Results (mean across two seeds, Pixel-F1 %)

| Condition | G0 | G1 | G1 − G0 (pp) |
|---|---:|---:|---:|
| clean | 89.54 | 87.10 | -2.44 |
| jpeg70 | 80.47 | 77.09 | -3.38 |
| jpeg50 | 75.18 | 72.20 | -2.97 |
| doublejpeg | 70.59 | 68.44 | -2.15 |
| resize | 85.48 | 80.49 | -4.99 |
| blur | 87.81 | 83.66 | -4.15 |
| noise | 84.40 | 78.80 | -5.60 |
| illumination_ood | 64.43 | 70.15 | +5.71 |
| color_ood | 8.91 | 78.42 | +69.50 |
| contrast_ood | 83.13 | 83.65 | +0.52 |
| combined_ood | 7.29 | 67.66 | +60.37 |
| old_robust_f1 | 80.66 | 76.78 | -3.87 |
| new_photo_f1 | 40.94 | 74.97 | +34.03 |

## Interpretation
Photometric robustness improved markedly, particularly color and combined conditions, but standard and original degradation performance declined. These are synthetic validation shifts and do not establish generalization to unseen physical materials or generators. The four-positive CORD resolution diagnostic is exploratory and does not establish native tiling superiority. No test-based selection.

## Next experiment (planned, not results)
G2: color-only augmentation p=0.5; G3: existing full photometric augmentation p=0.25; G4: valid-region channel gain normalization in ResNet and high-resolution RGB paths, with unchanged observed RGB to forensic/peer/copy paths and original augmentation. No new trainable parameters for G4. Two seeds each, 25 epochs, same original train/validation dataset, no extra CORD data. G0/G1 frozen controls are verified by file hashes.

Selection uses the original clean validation procedure for comparability. The photo conditions are now development conditions, not independent holdouts. A candidate should recover photo robustness while retaining original localization and detection performance; use both seed results, paired source-cluster uncertainty and recall/FPR, not F1 alone. Do not claim originality or overall superiority before corrected common benchmark and literature comparison.

Source archive SHA-256: `efd6b06ee8549beac76f257aba9b283cd719c44a9ffc2ad3530c19f1ff64979c`.
