# Shared photometric development diagnostic (MEF and group models)

This is not the final common test. Do not run on reserved test samples before model/metric freeze. The adapter uses only the original shared MEF 755 validation images (555 edited, 200 genuine), not CORD/AIForge. Confirm these source receipts are development-only for every team model before interpreting comparisons. No new data access permissions are needed. The source audit verifies the frozen original MEF development population, not team checkpoint training provenance.

## Build once through the GPU queue (CPU-only preparation)

From DIFDL root, with team coordination:

```bash
python3 scripts/gpu_queue.py submit --owner quag --name mef_photo_dev_build -- /home/pc/workspaces/difdl_ds/envs/difdl/bin/python -u scripts/mef_photo_dev.py build --manifest DIFDL_MEFNet_V1/MEFNet_V1/difdl_manifest.csv --out runs/mef_photo_dev_data
```

Produces 3,775 PNG inputs (five conditions × 755), canonical binary masks, manifest.csv, inventory.csv (hashes), protocol.json. Every transformation uses the original gate's deterministic per-row seed and whole-image transform. Labels and masks never determine transformation. Original decoded RGB is materialized as PNG too. Do not put generated pixels in Git. Uses new output only; if interrupted, preserve `.building` for inspection and choose a new directory. Check available disk space first.

## Team inference (example, replace checkpoint path with verified actual path)

Use corrected team inference after coordinated branch integration. Use the same DCT and OCR policy for all conditions: `--dct-mode reencode_qf100 --ocr-mode fallback_morph`. OCR must be independently derived from each observed image; no forged-mask fallback. This deliberately differs from native JPEG and cached OCR in the official benchmark; results are diagnostic, not direct replacements for those scores. Check actual OCR/DCT provenance in `infer_run.json`. Model type for each checkpoint must be verified against its training configuration.

```bash
python3 scripts/gpu_queue.py submit --owner quag --name photo_team_example -- /home/pc/workspaces/difdl_ds/envs/difdl/bin/python -u scripts/run_benchmark_infer.py --manifest runs/mef_photo_dev_data/manifest.csv --split val --model-type bgsrm --ckpt /VERIFIED/TEAM/CHECKPOINT.pt --out-dir runs/photo_team_example --max-size 512 --dct-mode reencode_qf100 --ocr-mode fallback_morph
```

Example MEF inference using chosen arm and exact best checkpoint path from summary.json; do not infer the epoch number from memory. Use selected arm directory under the actual run root.

```bash
python3 scripts/gpu_queue.py submit --owner quag --name photo_mef_example -- /home/pc/workspaces/difdl_ds/envs/difdl/bin/python -u scripts/mef_photo_dev.py infer-mef --data runs/mef_photo_dev_data --arm G4 --seed 42 --run runs/mef_v3_selective/G4_seed42 --ckpt /VERIFIED/MEF/BEST_CHECKPOINT.pt --out runs/photo_mef_example --stop-hour 17
```

Both produce probability maps on original image grids. MEF adapter uses original model preprocessing with validity mask, exact checkpoint architecture for G0–G5, and bilinear probability restoration. Team and MEF internal preprocessing may differ, as expected for their architectures. Use fresh output directories. Adapter does not support inference resume.

## Common scoring

Use the corrected evaluator. A fixed-threshold comparison is descriptive, not a calibrated deployment comparison. Use the same aggregation for all models; e.g. top 0.1%. Unbound original MEF clean crops are not verified paired controls or full-page FPR-183 controls. Use `--allow-unbound-controls` and describe them as a shared clean-crop reference. Report overall condition-wise scores, not purported paired-crop FPR or generator-specific matched clean FPR. Team canonical threshold >127 for masks with max>1 differs from historical MEF >0; inventory records affected pixels. Therefore rescoring both sets on the common masks is essential. For final test, separately freeze per-model thresholds on appropriate validation data; report recall at matched FPR, FPR at matched recall, and paired source-cluster intervals.

```bash
python3 scripts/gpu_queue.py submit --owner quag --name photo_eval_example -- /home/pc/workspaces/difdl_ds/envs/difdl/bin/python -u scripts/eval_metrics.py --manifest runs/mef_photo_dev_data/manifest.csv --split val --pred team=runs/photo_team_example --pred mef=runs/photo_mef_example --out runs/photo_eval_example --aggregation topk --top-percent 0.1 --pixel-threshold 0.5 --image-threshold 0.5 --allow-unbound-controls --bootstrap-ci 1000 --compare-pair mef:team
```

Before scoring, check every model has all 3,775 maps, complete provenance, and identical manifest hash. No use of official test to choose models. No claim of genuine material, unseen-generator, or commercial robustness from these synthetic development shifts.

## Limitations / integration status

Local verification covers deterministic transform parity, binary mask policy, and model/training/statistical QC; no real shared-server build or team checkpoint end-to-end inference has been executed. Team branch and Zang have diverged; coordinate integration before using the latest evaluator. Do not merge during GPU jobs. The team must approve GPU scheduling and validate its fallback OCR policy. If the default branch changes, recheck actual arguments and code. The adapter is a first shared development diagnostic, not an already validated official test extension.
