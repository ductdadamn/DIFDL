# Zam's Work Notes

Use this file as the running lab notebook for Zam's benchmark work. Add dated entries as work happens. Keep planned work, verified work and external handoffs separate.

## Historical recovery baseline — 6–7 December 2026

- Recovered tracked DIFDL from GitHub main `e499d20` into local branch `feat/eval-metrics`.
- Mốc 1 is marked complete by the tracker. Best epoch 23 validation score is 0.9241 receipt mean F1; this is not Zam's test result.
- Mốc 2 model code is in main. Training checkpoints are not in this recovered checkout.
- Private Kaggle dataset v1 was downloaded to the ignored local `downloads/` tree and verified against all 19,326 entries in `SHA256SUMS`; release hash and source are indexed in [ASSET_SOURCES.md](ASSET_SOURCES.md). Binaries are not part of Git.
- Tasks 12–14 deadlines have passed according to the tracker. Task 15 is due 13 December.
- **Completed locally on `feat/eval-metrics` (verified with `pytest -v DIFDL/tests/test_zam_benchmark.py`, 4/4 passed):**
  - Hardened `scripts/eval_metrics.py`: fixed `full_receipt` leakage into dataset groups (`tsroie` stays `n_pristine=0`), fixed `mask` validation for pristine/`localization=0` rows, aligned mask binarization (`>127` for 0..255 masks incl. T-SROIE anti-aliased masks), added `dataset_op`, `pool=lama+sd15`, `pool=seen_single_pass`, `pool=sd15_clean_qa`, and `pool=commercial_vs_full_receipt`.
  - Created `scripts/build_benchmark_manifest.py` (converts `difdl-synth-v2` + `data_synth_stress` + `findit2` clean receipts + `ocr_mask/` + optional `commercial.csv` into a validated manifest with zero-leakage and paired-control checks).
  - Created `scripts/run_benchmark_infer.py` (unified runner for `adcdnet`, `bgsrm` (`vanilla`/`bgsrm`), `trufor`, `dtd`, supporting `native_jpeg` vs `reencode_qf100` DCT modes, exact `(H, W)` grid restoration, and `--export-forensic-maps`).
  - Created `scripts/summarize_benchmark.py` (merges `eval_metrics.py` outputs into `comparison_table.{csv,md}` and `error_cases.csv`).
  - Created `tests/test_zam_benchmark.py` (CPU regression suite on synthetic fixtures).
- **Still awaiting team handoffs / runtime setup:**
  - Downloaded assets now available locally: private `mitepiccagole/difdl-synth-v2` v1 (all 19,326 checksums verified), 183 clean FindItAgain receipts, ADCD-Net and DocRes, TruFor, DTD checkpoint/support files. Exact paths and source/license notes: [ASSET_SOURCES.md](ASSET_SOURCES.md). The release ZIP and model archive are retained under ignored `downloads/`.
  - Still needed from Zang: aligned `ocr_mask/` and Mốc 1/2a/2b checkpoints with hashes/configs/selected epochs. From Mỹ: approved Commercial AI Test Set 4, if available. From Kiều: final evaluation protocol sign-off.
  - Local GPU runtime still needs checking before inference: previous Anaconda `torch` import hit `WinError 1114` on `c10.dll`, and `jpeg2dct` was missing. No model was run as part of downloading assets.

## Historical local asset search — 7 December 2026

- Initial local search on 7 December 2026 did not find the dataset or model checkpoints. Follow-up API/download work later succeeded using the configured Kaggle access token; see the verified asset inventory in [ASSET_SOURCES.md](ASSET_SOURCES.md). Credential contents were not opened.
- Built `manifests/zam_test.csv` from the verified release and downloaded clean test receipts: 6,555 rows / 198 source receipts; release checksums passed. One missing TextDiffuser test image was explicitly skipped and is listed in `manifests/zam_test.meta.json`.
- The four CPU regression tests pass. The base Anaconda Python has a PyTorch DLL failure, but the project Conda environment `C:\Src\.conda` loads PyTorch 2.3.0+cu121 and detects the RTX 4060 (8 GB).
- Built and installed `jpeg2dct==0.2.4` for Windows in the project Conda environment using conda-forge `libjpeg-turbo` headers plus a local Windows compatibility patch (ctypes helper module init and linking shared DCT code into the NumPy extension). Native JPEG DCT extraction now returns expected 64x64 coefficient blocks on a 512x512 JPEG.
- One-image CUDA smoke inference succeeded for TruFor, ADCD-Net, and DTD, all on T-SROIE test. Runner fixes include TruFor's official model class/config/forward API, DTD's old `timm`/PyTorch pickle compatibility, removal of an unused `jpegio` import from the local DocTamper checkout, and DTD's required quantization-table batch shape.
- Updated `scripts/run_zam_pipeline.sh` defaults to the downloaded release, clean receipts, and TruFor/DTD assets. It now stops if the target evaluation folder already exists rather than deleting prior metrics. Bash is not installed on this Windows shell, so the Linux pipeline script itself was not executed here.
- An older `Downloads\six_seven` tree contains TruFor source/test references, but no matching model checkpoint was found there; it is not the DIFDL dataset or checkpoint handoff.

## Decisions log

| Date | Decision | Owner/source | Evidence or follow-up |
| --- | --- | --- | --- |
| 6 Dec 2026 | Treat recovered evaluator as a draft until review and runtime verification. | Recovery note | Exact former local source was not available in Git. |
| 6 Dec 2026 | Keep full-receipt FPR population separate from paired crop-control metrics. | Master plan + team notes | Verify exactly 183 clean receipt IDs in the authorized release. |
| 6 Dec 2026 | Retain only actual `.jpg` for QF70/QF50 model input; masks remain PNG. | DATA_SYNTH.md | DCT/QF100 re-encoding policy needs Kiều's approval. |
| 7 Dec 2026 | Keep downloaded release, clean controls, and baseline weights local and ignored by Git; record hashes and upstream sources. | Zam asset collection | Inventory: [ASSET_SOURCES.md](ASSET_SOURCES.md). |

## Run log template

Copy one block per model/checkpoint/condition. Fill it only after the run completes.

```text
Date/time:
Model and variant:
Checkpoint path + SHA256:
Model repository/code revision:
Dataset release + RELEASE.json hash:
Manifest path + SHA256:
Split and condition (original/QF70/QF50):
Protocol version/hash:
Aggregation and thresholds:
Image resolution / preprocessing / precision:
OCR mask source (if ADCD-Net):
Input count / excluded count / unique source receipts:
Prediction map directory:
Per-image CSV / summary CSV:
Run metadata path:
Warnings and failures:
Status: planned / running / complete / failed
```

## Initial recovery checklist (historical)

- [ ] Kiều: approved aggregation, thresholds, mask boundary rule, JPEG/DCT policy and population definitions.
- [ ] Data owner: authorized access to the exact private release; checksum verification and manifest versions.
- [ ] Zang: Mốc 1/2a/2b checkpoint files, hashes, selection epoch and run config; OCR masks on aligned grids.
- [ ] Zam: prior results/maps searched for outside the deleted folder before deciding to rerun.
- [ ] Zam: reconstructed runner/converter reviewed against actual release schema.
- [ ] Zam: scorer outputs reconciled with per-image rows and source IDs.
- [ ] Zam: report table, representative maps and failure examples handed to Mỹ/Kiều/Viết.

## Historical recovery questions

1. Does any member already have Zam's former zero-shot result CSVs or probability maps on the server/shared storage?
2. Was Kaggle `Can view` access configured for the private release at the time of recovery?
3. Which Mốc 1/Mốc 2 checkpoints would be selected for the comparison?
4. Had Kiều finalized the evaluation protocol and DCT handling for JPEG stress?
5. Should the 12 SD QA-flagged samples be included in the main table, excluded, or reported both ways?

Do not treat an unanswered item as a blocker for reviewing the plan or evaluator source. Record actual handoff status when it becomes known.

## Local baseline benchmark — 10 December 2026

- Fetched GitHub and fast-forwarded local `feat/eval-metrics` to `origin/main` `bfd5662`. No push was made. The additional `origin/Zang` branch was reviewed but not merged because its newer files concern server/training/data-generation work outside Zam's assignment.
- Built the 6,585-row beta test manifest from the downloaded data, stress, OCR-mask and commercial folders. The official release metadata was absent from this beta folder, so the run is not labeled checksum-verified v1.
- Completed all 6,585 rows for zero-shot TruFor, DTD and original ADCD-Net on CUDA. ADCD initially exposed different OCR masks for byte-identical shared pristine aliases; the builder now canonicalizes one OCR mask per shared control and ADCD regenerated the 1,347 affected predictions.
- Evaluated all models against the same canonical manifest SHA. Maps passed shape/range checks and paired-control deduplication. Summary table, per-image CSVs, error cases and run metadata are stored under ignored `results_zam/`.
- Exact baseline metrics and caveats are in [ZAM_BENCHMARK_RUN_SUMMARY.md](ZAM_BENCHMARK_RUN_SUMMARY.md). At that point, thresholds were provisional and the Mốc 1/2 checkpoints had not yet been located.

## Mốc 1/2 benchmark — 12 December 2026

- Found the selected `best.pth` files in `../moc1_finetune_6040_20261202/` and `../moc2_srm_20261206/`. Mốc 1 is epoch 23 (validation F1 0.924148); Vanilla SRM and BG-SRM are epoch 25 (0.924900 and 0.925685). Full checkpoint hashes are in the run summary and `infer_run.json` files.
- Completed full inference for Mốc 1, Vanilla SRM and BG-SRM on all 6,585 test-manifest rows using the same Windows CUDA/FP16, max-size 512, native-JPEG DCT/auto OCR setup as the baselines.
- Verified all six model folders have exactly 6,585 maps, no missing/extra IDs, and the same manifest SHA-256. The combined evaluation has 39,510 per-image rows and 456 grouped metric rows across the six models.
- Main six-model comparison and error index: [comparison table](../results_zam/difdl_all4test_ocr_20261209_betatest/comparison_all6_moc1_moc2_20261212/comparison_table.md), [error cases](../results_zam/difdl_all4test_ocr_20261209_betatest/comparison_all6_moc1_moc2_20261212/error_cases.csv). Full metrics/provenance are in [eval_all6](../results_zam/difdl_all4test_ocr_20261209_betatest/eval_all6_moc1_moc2_20261212/).
- Overfitting/generalization caution: validation-selected checkpoints were not retuned using test results. Mốc 2 improvements over Mốc 1 are small and mixed across generators, and paired-crop FPR is high at the provisional 0.5 threshold. Training ID lists are unavailable in the handoff, so source-ID disjointness cannot be independently audited here.
- Results are local and unpushed. Remaining external decisions are official beta/release acceptance and Kiều's final protocol approval.

## Official-release rerun — 15 December 2026

- Used the latest `1e73038` worktree at revision `1e730385bf3ad69bae705c69b90173bcba0aee63`. The official v1 release checksum check passed for all 19,326 files. Test manifest SHA-256: `504c3e07805f19c997265d5f801228c4c5f9817bf443a2a9d59c16433ec5a280` (6,555 rows / 198 source IDs; one unavailable TextDiffuser sample is recorded as skipped in manifest metadata).
- Completed Test Sets 1–3 inference for all eight models: TruFor, DTD, original ADCD-Net, Mốc 1, Mốc 2a Vanilla SRM, Mốc 2b BG-SRM, Mốc 2c SatGuard and Mốc 2d SatGuard. Each model has 6,555 maps, the same manifest SHA, and `status=complete` in its `infer_run.json`.
- Scoring completed successfully to `../results_zam/final_rerun_1e73038/eval_topk0p1_thr0p5_provisional_20261215/` using top-0.1% aggregation, pixel/image thresholds 0.5, 1,000 clustered bootstrap replicates, and BG-SRM paired comparisons against Mốc 1 and Vanilla SRM. The 0.5 image threshold is provisional; do not present these thresholded results as final.
- The main result files are `summary.csv`, `per_image.csv`, `paired_diffs.csv` and `run.json` in that evaluation folder. `run.json` records the official manifest, evaluator hash, protocol settings, and model-map paths.
- Validation calibration is not complete. The manifest builder rejected the validation data because pristine-crop OCR masks are absent and only 65 of the 159 clean full-receipt OCR masks are present. Generating the missing masks with the available PaddleOCR runtime failed with a Paddle oneDNN/PIR `NotImplementedError`; no validation manifest, validation inference, or calibrated threshold was produced.
- Test Set 4 was not run: the `commercial-test-v2` bundle / `commercial_test_v2.csv` is not present in the available workspace. This remains a data handoff dependency, not a Zam inference result.
- The 12 December beta benchmark entries above remain historical and are superseded by this official-release inference for Test Sets 1–3. No files were pushed.

## Fresh end-to-end official rerun (Val + Test Sets 1–4) — 16 December 2026

- Resolved the PaddleOCR oneDNN/PIR `NotImplementedError` via `enable_mkldnn=False` (`FLAGS_use_mkldnn=0`, `FLAGS_enable_pir_api=0`) and generated all 459 clean Val OCR masks (`159` `findit2/val` + `200` `lama/val/pristine` + `100` `sd15/val/pristine`) plus all 63 per-image OCR masks for verified `commercial-test-v2` (`30` forged + `33` pristine, SHA-256 `2c64b3f129a8cef76aeb7eab73893bd424bb627151e2c002331b9d4aabe95ab9`).
- Re-ran all 8 models (`trufor`, `dtd`, `adcdnet`, `moc1`, `moc2a_vanilla`, `moc2b_bgsrm`, `moc2c_satguard_1_2545`, `moc2d_satguard_2_2530`) cleanly from scratch at `1e73038` across Val (`1,014` rows), Test Sets 1–3 (`6,555` rows), and Test Set 4 `commercial-test-v2` (`63` rows; combined All-4 `6,618` rows).
- Calibrated both joint and split (`tau_full`, `tau_crop`) `top-0.1%` thresholds at `FPR <= 5%` on clean Val (`val_thresholds_top01_fpr05.json`, `val_thresholds_split_top01_fpr05.json`; `moc2b_bgsrm`: `tau_full = 0.8480`, `tau_crop = 0.9517`).
- Scored Test Sets 1–3 (`test_eval_top01`), standalone Commercial v2 (`commercial_eval_top01` and `commercial_eval_top01_tau_val`), and Combined All-4 (`all4_eval_top01` and official `all4_eval_top01_tau_val` with `--image-threshold 0.9516622643960293 --bootstrap-ci 1000` + 4 paired comparisons) and exported `moc2b_bgsrm` forensic maps for Mỹ (`50` Test 1–3 + `63` Commercial `.npz` files).
- Moved heavy `.npy` map directories (`~115 GB`) to `D:\DIFDL_results_zam\fresh_rerun_1e73038_maps\` (with zero-byte NTFS hardlinks for `all4_maps`) and kept all lightweight manifests, CSVs, JSONs, `24` `infer_run.json` provenance copies, comparison tables, forensic `.npz` maps, and the full handoff summary cleanly in [fresh_rerun_1e73038/README.md](../results_zam/fresh_rerun_1e73038/README.md).
- Full integrity audit verified `24 / 24` `infer_run.json` complete, `100%` manifest OCR on all 6 OCR-using models, and `0` missing/NaN/Inf scores across all `52,944` All-4 rows. No files were pushed.
