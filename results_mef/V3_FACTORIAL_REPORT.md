# MEF V3 factorial completion and candidate freeze (2026-12-18)

**Status:** development experiment complete; candidate/configuration selection recorded; final group evaluation and checkpoint hash verification pending. No official group test metrics are used for this MEF selection. MEF is an exploratory receipt-localization comparator, not a replacement for the group's locked ADCD-Net/BG-SRM direction.

## Experimental evidence

Two seeds (42, 43), 25 epochs each, 3,498 training images, 755 validation images (555 manipulated and 200 clean crops); 11,314,374 parameters per G5 model. G5 combines G3 whole-image photometric augmentation (p=0.25, in addition to the original multi-augmentation recipe) with G4 valid-region channel-gain normalization on the visual view. Forensic paths retain their original inputs. Both G5 runs completed all 11 evaluation conditions; the result ZIP passed integrity checks. These are mean per-positive-image pixel F1 scores, averaged across seeds; old robustness averages JPEG70, JPEG50, double JPEG, resize, blur and noise; photo averages illumination, color, contrast and their combined shift.

| Arm | Clean F1 | Old robustness F1 | Photo F1 | Clean image AUC |
|---|---:|---:|---:|---:|
| G0 | 89.54% | 80.66% | 40.94% | 98.55% |
| G1 | 87.10% | 76.78% | 74.97% | 97.23% |
| G2 | 88.27% | 78.43% | 71.74% | 97.32% |
| G3 | 88.57% | 79.05% | 73.76% | 98.32% |
| G4 | 89.80% | 81.63% | 64.44% | 98.15% |
| G5 | 88.27% | 78.92% | 76.02% | 97.55% |

| Photo shift | G0 | G3 | G4 | G5 |
|---|---:|---:|---:|---:|
| Illumination | 64.43% | 70.12% | 66.31% | 69.66% |
| Color | 8.91% | 77.25% | 57.70% | 80.98% |
| Contrast | 83.13% | 85.52% | 84.59% | 85.18% |
| Combined | 7.29% | 62.16% | 49.14% | 68.26% |

G5 vs G0: +35.08 percentage points photo F1 (95% source-cluster bootstrap interval +33.83 to +36.19 pp); -1.27 pp clean (-2.00 to -0.57); -1.73 pp old robustness (-2.49 to -1.03). G5 vs G3, holding diverse training fixed: +2.26 pp photo (+1.52 to +3.08), -0.30 pp clean (-0.93 to +0.35), -0.12 pp old robustness (-0.69 to +0.45). Photo factorial interaction -21.23 pp (-22.77 to -19.58): the two interventions' benefits overlap substantially, rather than adding independently. Intervals cluster by source (168 positive source groups, 555 positive images); conditional on these two seeds and this development population; not training-seed population intervals.

Image-level detection is not identical to localization. Mean photo image AUC / FPR at historical clean-calibrated threshold / descriptive per-shift ROC recall at 5% FPR: G3 = 93.49% / 8.62% / 80.34%; G5 = 93.10% / 11.25% / 75.07%. The ROC operating points are diagnostic, not deployment thresholds. G4 remains strongest on conventional pixel localization.

## Candidate selection before common test

- Primary exploratory localization candidate: G5, chosen for photometric localization, not an assertion of universal superiority.
- Retain G0 as original-model control, G3 as augmentation-only/detection-oriented comparator, G4 as conventional-localization comparator. If compute is limited, primary G5 plus original G0, with G3/G4 evaluated when practical; record this decision before test scoring. No more model tuning before the 20 December freeze.
- Retain both seeds; if only one checkpoint can be compared, fix seed 42 before seeing MEF test performance, and disclose the compute limitation. Do not cherry-pick between seeds or variants using test results.
- Expected best checkpoint paths (server-relative; checkpoint files not present in uploaded summary ZIP):

| Arm | Seed 42 | Seed 43 |
|---|---|---|
| G0 | runs/mef_v3_gate/G0_seed42/best_epoch21.pt | runs/mef_v3_gate/G0_seed43/best_epoch25.pt |
| G3 | runs/mef_v3_selective/G3_seed42/best_epoch21.pt | runs/mef_v3_selective/G3_seed43/best_epoch19.pt |
| G4 | runs/mef_v3_selective/G4_seed42/best_epoch23.pt | runs/mef_v3_selective/G4_seed43/best_epoch25.pt |
| G5 | runs/mef_v3_factorial/G5_seed42/best_epoch18.pt | runs/mef_v3_factorial/G5_seed43/best_epoch22.pt |

Server owner must verify summary metadata, checkpoint existence, strict load and SHA-256 for every chosen checkpoint before scoring. Do not commit weights, original images, pilot registry, or per-image paths into this public repository.

## Shared benchmark handoff

1. Zang/Quag: build the common photometric *development* dataset once, using [PHOTO_DEV_PROTOCOL.md](PHOTO_DEV_PROTOCOL.md). The existing adapter materializes 3,775 PNGs (five conditions x 755 validation images). Verify disk and queue availability; check source-ID disjointness from every model's training/test lists and confirm permission to use the shared data. This does not use the separate restricted paired pilot.
2. Zam/Viết: coordinate integration of the current main benchmark pipeline into an agreed evaluation branch; `main` and `Zang` are diverged. Do not overwrite benchmark results or merge during GPU activity. Check team inference arguments, mask/geometry handling, DCT/OCR provenance, complete map coverage and the common evaluator's metrics using a development dry run. Use common photometric materialized inputs, reencode_qf100 for team DCT and independently derived fallback_morph OCR; no forgery-mask fallback. Historical native JPEG/cached OCR benchmarks are a separate protocol.
3. Run G5 and agreed controls alongside the team's locked ADCD-Net/BG-SRM/SatGuard variants and available baselines on identical inputs and canonical masks. Use common top-0.1% image aggregation. For official benchmarks, freeze validation-calibrated pixel and image thresholds before MEF test scoring (separate full-page/crop calibration as applicable, not transplant historical MEF maximum-score thresholds). Report fixed-threshold and calibrated results separately, matched operating points, source-cluster CIs, and per-generator/condition breakdowns. The original MEF 200 clean crops are unbound controls, not the official 183 pristine full pages or paired crop controls.
4. Official benchmark: reuse the team's frozen manifest, source partitions and evaluation contract. An official MEF inference adapter has not yet been validated; the existing photo adapter deliberately refuses test access. Add and validate an isolated official adapter after provenance/manifest approval, without changing model code or tuning on test. Use team inference provenance and same mask/geometry/score rules. Report official-set results as a new MEF comparison against the existing benchmark; do not describe the official test as untouched by the entire team (their earlier evaluations are already complete). Freeze MEF before its first official scoring.
5. Keep the research-only CORD/AIForge paired pilot separate. Do not redistribute or use it as official test/training evidence absent permission and group provenance/annotation checks. No claim of unseen-source, unseen-generator or real-material robustness from the synthetic development shifts alone.

## Provenance

- Result archive: `mef_v3_factorial_RESULTS_UPLOAD.zip` SHA-256 `9d1a42420ca790cfc0c43da1bba1c0c80276321c940ae96b3acbdceb69ff9c2f`. Keep complete archive on authorized internal storage.
- Runner SHA-256: `06c452b0cfeff009131449ebf55210a7078a4a7f4d2dd4110fb2bb8ff84862c7` (verified against Zang commit 95e77998eb2b56dcc51b50c676bb2a14b5f109de).
- Manifest SHA-256: `ba2ce30f79740642624caee6ec2eaf9749cd48df3f3439c05cda66b4879826a9`.
- Decoded train/val digest: `749dcaaa52df89a61d71585b78dbad94ad8dfd3f5cc4ebb9beb05a6721d52846`. Dataset audit reports zero invalid and exact decoded duplicate records; this is not a near-duplicate or semantic annotation audit.
- Runtime: PyTorch 2.8.0+cu128, torchvision 0.23.0+cu128, RTX 5060 Ti.
- Git change is documentation only; no live server run, checkpoint hash verification, new training, common inference, official MEF evaluation, or branch merge has been performed as part of this handoff.

