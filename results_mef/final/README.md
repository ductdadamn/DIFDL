# MEF-Net — final group benchmark handover (19 December 2026)

**Decision:** retain the team's fine-tuned ADCD-Net direction. MEF-Net is an independent comparator, not a replacement. G5 was selected before the common test; G0 is the baseline and retrospectively performs better. No further tuning on the official test is recommended.

## Method and protocol
MEF-Net combines visual, residual/frequency, peer-style and copy-matching evidence for receipt forgery localization. G5 adds whole-image photometric augmentation and valid-region channel-gain normalization restricted to the visual view; forensic inputs remain unchanged. Two seeds (42, 43), 3,498 training and 755 development images. See `V3_FACTORIAL_REPORT.md` for the pre-test selection and factorial evidence.

The common benchmark uses 1,014 validation and 6,618 test records per checkpoint, including 2,370 original and 2,124 records for each JPEG condition. Four MEF checkpoints yield 30,528 evaluated predictions. Eight team checkpoints are compared using their archived outputs. All model/sample keys are unique and sample metadata agree across archives. Evaluator SHA256 agrees; pixel threshold 0.5, image score top 0.1% mean. Localization averages only eligible positive images, not clean controls or commercial full-page positives without localization masks.

## Results
| Condition | G0 mean F1 | G5 mean F1 | Moc2c F1 |
|---|---:|---:|---:|
| Original | 74.70% | 70.89% | 87.64% |
| QF50 | 58.16% | 54.74% | 71.03% |
| QF70 | 64.33% | 60.28% | 78.64% |

On original images G0 exceeds TruFor by 17.12 pp (95% source-bootstrap CI 13.24–20.91), but trails Moc2c by 12.94 pp (CI −15.18 to −10.83). G5 trails G0 by 3.81 pp (CI −4.79 to −2.81). The new paired analysis uses 10,000 source-cluster resamples, seed 42, with equal weight for the two fixed MEF checkpoints per sample. Intervals are descriptive, unadjusted for multiple comparisons and conditional on trained checkpoints; they do not quantify training-seed uncertainty.

The separate photometric development experiment improves four-shift mean F1 from 40.94% to 75.95%. This is not an official test result or evidence of superiority over team models. The intervention has a measurable trade-off on original and JPEG test images. Unseen generators, particularly TextDiffuser and commercial tools, remain challenging.

## Detection calibration
The supplemental calibration table uses the smallest feasible threshold in [0,1] under score >= threshold, with a 5% empirical validation FPR target, separately for full-receipt and paired-crop controls deduplicated by source/control ID. Blank threshold means infeasible, not zero. Both seed43 MEF models have infeasible full-receipt calibration because of score saturation. Seed42 G0 full-receipt threshold yields 64.46% recall across all original positives and 10.38% FPR on original full-receipt controls; G5 yields 1.43% recall and 6.56% FPR. These supplemental recall denominators include all positives for each condition, not just the team's population-specific commercial subsets. A validation FPR target is not a test guarantee. This supplemental threshold search is explicitly distinct from Zam's published threshold selection.

## Evidence and limitations
Archive integrity, row counts, sample alignment and recorded clean-image hashes were checked. The runner records positive mask area/geometry checks, but independent reference hashes for forged images and full mask bytes are unavailable. Raw maps and checkpoints are not included in this handover. No claim of independent rerun of the eight team models, causal architectural superiority, or external photometric validation. The official test was already used by the team; it is not a globally untouched holdout. Training recipes differ. Preserve negative results and both seeds.

CSV tables contain fractions, not percentages. Source archive hashes are in `source_hashes.json`. The supplied runner is retained unchanged for provenance. The supplemental analysis script reads the three original result ZIPs; it does not train or infer. Original source archives remain outside Git to avoid publishing raw paths and per-image data. The pre-test report is preserved unchanged, including its historical pending status.
