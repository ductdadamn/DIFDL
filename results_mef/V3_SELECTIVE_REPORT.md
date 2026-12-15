# MEF selective generalization — job 0022 and factorial follow-up

Development results only. Six completed runs, 25 epochs each; same original 3,498 train / 755 validation images. Two seeds. G0/G1 are frozen controls.

| Arm | Standard F1 (%) | Original robustness F1 (%) | Photometric F1 (%) |
|---|---:|---:|---:|
| G0 | 89.54 | 80.66 | 40.94 |
| G1 | 87.10 | 76.78 | 74.97 |
| G2 | 88.27 | 78.43 | 71.74 |
| G3 | 88.57 | 79.05 | 73.76 |
| G4 | 89.80 | 81.63 | 64.44 |

G4 uses valid-region channel-gain normalization only for the visual backbone and RGB skip; all other branches use observed pixels. Its standard F1 difference is inconclusive, while old-degradation and photometric means improve in development. G3 retains stronger combined photometric robustness. Tiny-region performance is still weak. Neither is a verified common-test winner.

## Paired validation contrasts vs G0 (percentage points)

| Arm | Category | Delta | 95% source-cluster interval |
|---|---|---:|---:|
| G2 | standard | -1.26 | -2.02 to -0.52 |
| G2 | old_robust | -2.23 | -2.92 to -1.59 |
| G2 | photo | +30.80 | +29.45 to +32.00 |
| G3 | standard | -0.97 | -1.74 to -0.20 |
| G3 | old_robust | -1.61 | -2.28 to -0.95 |
| G3 | photo | +32.82 | +31.45 to +34.08 |
| G4 | standard | +0.26 | -0.17 to +0.73 |
| G4 | old_robust | +0.97 | +0.44 to +1.53 |
| G4 | photo | +23.50 | +22.15 to +24.83 |

These intervals are from the completed runner and conditional on two seeds. Photometric shifts are reused development conditions. No claims about physical material or unseen generator generalization, novelty, or superiority over BG-SRM.

## G5 (planned, no results yet)

Exact G4 architecture + exact G3 p=0.25 full photometric augmentation, two seeds. No new data or parameters. Freeze prior outputs; factorial contrasts: G4−G0, G5−G3, G3−G0, G5−G4, interaction G5−G4−G3+G0. Evaluate per-seed consistency, localization and detection including descriptive matched operating points. Preserve G4 if G5 sacrifices original performance without sufficient gain. Select on development only before using corrected common test.

Source archive SHA-256: `3df7cbac31777963531db565cdc7bc82a221bd1b6450953e639075f8cd25551a`.
