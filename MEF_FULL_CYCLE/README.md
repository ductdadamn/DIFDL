# MEF-Net FULL CYCLE — one command, one result bundle

Purpose: controlled development of the recovered MEF-Net V1. This is not a validated V2 or a published benchmark. Use the original server dataset and environment. Extract into a separate folder; preserve V1 and all original checkpoints. Do not run concurrently in the same output folder.

## Run (Linux server / activated original Python environment)

```bash
python full_cycle.py --manifest "/actual/path/difdl_manifest.csv" --out runs/full_cycle --epochs 25 --batch 8 --size 512 --high-size 640 --lr 0.0001 --seeds 42 43 44
```

Replace manifest path. Confirm original training configuration: defaults are proposed (25 epochs, batch 8, 512, LR 1e-4, pretrained ResNet-18, AMP on). Keep them matched to original V1 where possible. Add `--random-init` only if appropriate. No package installation is performed automatically. Python with compatible torch/torchvision, numpy, Pillow, scikit-learn required. Pretrained weights must be cached or accessible. GPU required by default. `python smoke_ablation.py` is an optional CPU technical test. Same Python command works in PowerShell. The dataset must exist on the machine running this command. The old test split is audited for file integrity and cross-split duplicates, but never scored by the model.

If interrupted, repeat exactly the same command with `--resume`. Completed experiments with summary and checkpoint are reused; an incomplete experiment restarts from epoch 1. Resume checks source, manifest, dataset decoded content, configuration and environment. Do not delete checkpoints before resume. If changing settings use a new output directory. For an intentionally smaller study, use `--seeds 42` or `--skip-logo` or `--skip-jpeg-eval` on a fresh run. Do not silently mix results from different settings. A failed run is recorded; other runs continue. A failed A0 or dataset audit stops selection. Review errors and data audit before interpreting results.

## Experiments

A0 original full adaptive; A1 visual only; A2 visual+forensic; A3 without matching; A4 without peer; A5 without forensic; A6 equal fusion; A7 concat+1x1 conv fusion. RGB high-resolution skip retained throughout. Disabled projections are frozen but not removed from checkpoint. Peer and matching share map computation, so partial ablation is not physical pruning.

B1 focal BCE replacement (gamma 2, alpha positive .75/negative .25) + original Dice/boundary; B2 inverse-square-root operation sampling; B3 cosine LR schedule; B4 training JPEG re-encoding probability 0.5, quality 50/70/90; B5 higher resolution cap (640), prediction mapped back to the original 512 evaluation grid; B6 inverse-square-root generator sampling. All B variants use A0 architecture; each changes one recipe factor. Baseline and candidates use identical evaluation metrics, original threshold procedure, and common evaluation grid. For B5, higher resolution cap does not upscale images smaller than cap. JPEG evaluation uses fixed thresholds from uncompressed validation. No changes to old test set.

C1 combines the top architecture and top B recipe from first-seed validation F1, unless the top architecture is A0 (duplicate recipe). Screen all variants with first seed, repeat A0 plus top two non-A0 variants on remaining seeds. Selection criterion: mean per-forged-image validation pixel F1, not independent test evidence. Single-seed held-out generator development: A0 and top non-A0 screen candidate, separately excluding SRNet and SD1.5 from both training and selection validation, scoring the excluded generator's validation images. No clean images in held-out subset; report F1 and recall, not AUC/FPR. This is a development proxy, not the AnyText test. If generator naming differs, specify `--fold-generators <actual_generator_names>`; default `srnet sd15`. Up to 25 complete training runs (14 initial + 1 combination + 6 extra seeds + 4 generator folds), fewer if duplicate combination or skipped options. All run sequentially on one GPU. Keep free disk space for ~25 checkpoints of about 45 MB plus reports, preferably several GB.

## Outputs

`runs/full_cycle_RESULTS_UPLOAD.zip` is printed at completion. Upload only that ZIP for analysis (review error text for private paths). It contains dataset audit, run lock, status, comparison.csv, seed_summary.csv, selection, each run's config, history, validation metrics, per-image metrics (hashed IDs), JPEG shifts, held-out results, gate means, errors, time and peak PyTorch CUDA memory. All checkpoints remain in `runs/full_cycle`. Gate weights are descriptive, not causal contributions. No raw images/masks/checkpoints in result ZIP. Timing includes data loading and validation; not a pure inference latency benchmark. Exact RGB hash audit does not establish near-duplicate freedom. Mask-area bins and cross generator/operation counts enable failure analysis; no prediction images exported for privacy. No ADCD-Net/BG-SRM benchmark, copy-move/splicing-specific benchmark or independent final holdout included because those implementations/data are not available. Need separate untouched test data for final claims.

## QC

CPU forward parity A0/A1/A2/A6 versus recovered original V1; all 8 forward/backward PASS. Synthetic end-to-end final code: 25/25 one-epoch runs completed with 3 seeds, random initialization, 64/96 resolution, 18 synthetic images, all stages and reports, no real dataset. Metric/threshold parity verified on synthetic records against original evaluator. Earlier runner version reused all 22 completed runs on resume; final version confirmed reuse of first 3 before tool timeout. No real DIFDL training, CUDA testing, or pretrained download performed for this package. No toy metrics are scientific results.
