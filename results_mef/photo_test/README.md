# MEFNet Held-Out Photometric Benchmark

## Protocol

- 198 held-out source receipts.
- 2,370 original records.
- Five photometric conditions.
- 11,850 benchmark records.
- Four frozen MEFNet checkpoints.
- 47,400 predictions.
- No additional training.

## Main localization results

| Condition | G0 F1 (%) | G5 F1 (%) |
|---|---:|---:|
| Original | 74.70 | 70.89 |
| Illumination | 51.24 | 54.78 |
| Color | 7.89 | 58.92 |
| Contrast | 68.71 | 70.09 |
| Combined | 4.80 | 51.15 |
| Stress mean | 33.16 | 58.73 |

G5 improves mean photometric stress localization by
25.57 percentage points over G0.

## Limitations

- Original-image localization performance decreases.
- False-positive rates increase under photometric stress.
- This benchmark extends existing held-out receipt sources.
- It is not an independently sourced external dataset.
- Comparison against team models remains pending.
- Confidence intervals are conditional on trained checkpoints.

Raw images, prediction maps and machine-specific image paths
are excluded from this GitHub handover.
