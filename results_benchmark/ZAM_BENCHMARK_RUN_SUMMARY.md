# Zam Benchmark Run Summary — 12 December 2026

## Status

Zam's local evaluation branch is `feat/eval-metrics`, fast-forwarded to GitHub `origin/main` at `bfd5662`. I fetched and inspected `origin/main`, `origin/Zang`, `origin/feat/data`, `origin/feat/infra`, `origin/random/x27`, and `origin/random/x27-srm`; those branches do not track model-weight binaries. The selected checkpoint files were found in the local parent folder, outside the Git repository. No commit or push was made.

The requested local benchmark is complete for the three zero-shot baselines and the three selected adapted models: Mốc 1, Mốc 2a Vanilla SRM, and Mốc 2b BG-SRM. Each has 6,585 saved probability maps and one combined evaluation using the same test manifest. These results are still preliminary because the input folder is a beta snapshot without `RELEASE.json`, and Kiều's final evaluation protocol is pending.

This work covers Zam's inference, evaluator, tables, maps, provenance and error cases. It does not retrain models or change team-owned model/data code.

## Data and run setup

- Input snapshot: `difdl_all4test_ocr_20261209_betatest` (beta folder; no `RELEASE.json` was present to verify it as the official release).
- Test manifest: [difdl_all4test_ocr_20261209_betatest.csv](../manifests/difdl_all4test_ocr_20261209_betatest.csv), SHA-256 `3c2f592b0d1098a018af6672ba7d5f72a720d118fc690440104af79ac1b78c95`.
- 6,585 rows across 198 source receipts. In the original condition there are 726 seen edited rows, 499 unseen edited rows, 30 localized commercial edits, 183 full clean receipts and paired clean crops. QF70 and QF50 each contribute 2,124 stress rows.
- Runtime: Windows project Conda environment `C:\Src\.conda`, Python 3.12.14, PyTorch `2.3.0+cu121`, RTX 4060 8 GB, CUDA FP16, 512-pixel maximum input edge. Maps are restored to each input image's original grid.
- For the adapted ADCD models, native JPEG DCT was used for 4,574 rows and QF100 re-encoding for 2,011 rows. OCR input was manifest-provided for 6,555 rows and morphological fallback for 30 commercial rows.

## Checkpoints evaluated

The training artifacts and configs are in the parent `benchmark for sth` folder, not in Git. `best.pth` selection came from validation, not this test run.

| Model | Local checkpoint | Selected epoch | Validation receipt mean F1 | SHA-256 |
|---|---|---:|---:|---|
| Mốc 1 | `moc1_finetune_6040_20261202/exp_out/moc1_finetune_6040/ckpt/best.pth` | 23 | 0.924148 | `9d11fca7eb752a2600618b99d3064a7e8ec5dc0b98dd8e4972c1e9bf98d5a1ba` |
| Mốc 2a — Vanilla SRM | `moc2_srm_20261206/exp_out/moc2_vanilla_6040/ckpt/best.pth` | 25 | 0.924900 | `3f2e363a0692cf2fb94f54cf435796de1858da481bab4bc79395825e8459b250` |
| Mốc 2b — BG-SRM | `moc2_srm_20261206/exp_out/moc2_bgsrm_6040/ckpt/best.pth` | 25 | 0.925685 | `7c34d0de9286dd161ed3c7566e3ee25ab995bab8b461a4a4cfd6b1caaff18830` |

TruFor, DTD and original ADCD-Net remain zero-shot, as required. Their checkpoint hashes are recorded in their `infer_run.json` files.

## Paired-control correction

ADCD-Net scoring initially stopped because aliases of a shared pristine crop had identical image bytes but different OCR-mask bytes. Since ADCD-Net consumes the OCR mask, aliases could receive different predictions for the same physical clean crop. The manifest builder now verifies shared image bytes and assigns one OCR mask per paired control (LaMa for LaMa/SD-1.5 pairs; AnyText for AnyText/TextDiffuser pairs). It canonicalized 1,347 aliases across 1,347 groups.

The pre-canonical manifest and earlier ADCD maps remain in ignored local backup paths. The final six-model evaluation uses only the canonical manifest SHA above. A coverage check confirmed exactly 6,585 `.npy` maps per model, no missing or extra IDs, and the matching manifest SHA in every inference metadata file.

## Main comparison

Pixel F1/IoU are macro-averaged across localized edited images. `FPR 183` is measured on the 183 full clean receipts. Commercial AUC compares the 30 localized commercial edits against those 183 clean receipts. QF columns report Pixel F1 separately for the single-pass seen pool, unseen pool, and T-SROIE's second-pass JPEG rows.

| Model | T-SROIE F1 / IoU | LaMa + SD-1.5 F1 / IoU | AnyText F1 / IoU | TextDiffuser F1 / IoU | Commercial AUC / F1 | FPR on 183 clean | QF70 F1: seen / unseen / T-SROIE | QF50 F1: seen / unseen / T-SROIE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TruFor | 0.5170 / 0.4108 | 0.5021 / 0.4057 | 0.6840 / 0.5464 | 0.6929 / 0.5532 | 0.8545 / 0.0299 | 0.5847 | 0.0979 / 0.1880 / 0.3161 | 0.0862 / 0.1854 / 0.3137 |
| DTD | 0.4946 / 0.4103 | 0.3741 / 0.3058 | 0.8094 / 0.7065 | 0.7292 / 0.6285 | 0.0035 / 0.0013 | 1.0000 | 0.0177 / 0.2910 / 0.3519 | 0.0172 / 0.2505 / 0.2971 |
| Original ADCD-Net | 0.6196 / 0.5276 | 0.1596 / 0.1270 | 0.6383 / 0.5578 | 0.4891 / 0.4129 | 0.8548 / 0.0225 | 0.4044 | 0.0352 / 0.4188 / 0.5098 | 0.0269 / 0.3732 / 0.4938 |
| Mốc 1 | 0.8736 / 0.7957 | 0.9291 / 0.8832 | 0.8665 / 0.7788 | 0.8063 / 0.7240 | 0.9056 / 0.0411 | 0.5956 | 0.8277 / 0.6971 / 0.8467 | 0.7321 / 0.6142 / 0.8096 |
| Mốc 2a — Vanilla SRM | 0.8783 / 0.8010 | 0.9281 / 0.8820 | 0.8665 / 0.7794 | 0.8092 / 0.7282 | 0.9335 / 0.0464 | 0.6230 | 0.8253 / 0.6993 / 0.8442 | 0.7338 / 0.6174 / 0.8054 |
| Mốc 2b — BG-SRM | 0.8780 / 0.7999 | 0.9258 / 0.8796 | 0.8695 / 0.7854 | 0.8071 / 0.7266 | 0.9585 / 0.0471 | 0.3770 | 0.8257 / 0.7052 / 0.8504 | 0.7356 / 0.6229 / 0.8091 |

## Image-level AUC and clean-image FPR

The detailed `summary.csv` reports AUC/FPR for each subset, generator, operation, condition and control population. In the original condition, paired clean crops include 450 rows from 173 source receipts; the other FPR column uses 183 full receipts. These distinct populations help reveal calibration differences:

| Model | Seen AUC | Unseen AUC | Commercial AUC vs full clean | FPR, 183 full receipts | FPR, paired clean crops |
|---|---:|---:|---:|---:|---:|
| TruFor | 0.7055 | 0.8597 | 0.8545 | 0.5847 | 0.9644 |
| DTD | 0.7884 | 0.9768 | 0.0035 | 1.0000 | 0.3956 |
| Original ADCD-Net | 0.7257 | 0.8431 | 0.8548 | 0.4044 | 0.9244 |
| Mốc 1 | 0.9755 | 0.9656 | 0.9056 | 0.5956 | 0.9844 |
| Mốc 2a — Vanilla SRM | 0.9667 | 0.9548 | 0.9335 | 0.6230 | 0.9711 |
| Mốc 2b — BG-SRM | 0.9660 | 0.9547 | 0.9585 | 0.3770 | 0.9911 |

## Generalization and overfitting cautions

- The selected checkpoints were chosen by validation: Mốc 1 epoch 23, Vanilla SRM epoch 25, BG-SRM epoch 25. No test score was used to select checkpoints or tune the thresholds in this run.
- The adapted checkpoints substantially raise localization F1 over zero-shot ADCD-Net, but the Mốc 2 gains over Mốc 1 are small and not uniform across generators. BG-SRM has the lowest FPR on the 183 full receipts, while the paired-crop FPR at the fixed 0.5 threshold is extremely high for all three adapted models. The different clean populations must stay separate; this pattern is a warning about threshold/calibration and domain sensitivity, not proof of classic train overfitting by itself.
- Mốc 1 has slightly higher seen/unseen AUC than either Mốc 2 variant; BG-SRM has small F1 gains on some unseen/QF subsets and lower full-receipt FPR. The results do not support claiming that BG-SRM wins every metric.
- The training folder supplies run configs and validation curves but not the full training ID manifest. I therefore cannot independently verify train/test source-ID disjointness from these artifacts. Avoid claiming an independently audited zero-leakage training comparison until those IDs are available.
- Threshold and aggregation are still provisional: `max` map aggregation, pixel threshold `0.5`, image threshold `0.5`. Kiều must approve the final protocol. If a threshold is later calibrated, fit it on validation only, then rerun scoring from the saved maps without changing the validation-selected checkpoint.
- QF70/QF50 paired controls include 173 source receipts, distinct from the 183 full-receipt FPR population. ADCD DCT handling uses native JPEG when possible and QF100 re-encoding otherwise; record this when making robustness claims.
- The beta folder lacks release checksum metadata. These are reproducible local results for this snapshot, not yet official-release results. All 30 commercial cases have localization masks; no whole-page detection-only cases are represented.

## Output files

- Six-model report table: [comparison_table.md](../results_zam/difdl_all4test_ocr_20261209_betatest/comparison_all6_moc1_moc2_20261212/comparison_table.md) and [comparison_table.csv](../results_zam/difdl_all4test_ocr_20261209_betatest/comparison_all6_moc1_moc2_20261212/comparison_table.csv).
- Detailed metric rows and provenance: [eval_all6_moc1_moc2_20261212](../results_zam/difdl_all4test_ocr_20261209_betatest/eval_all6_moc1_moc2_20261212/) (`summary.csv`, `per_image.csv`, `run.json`).
- Ranked error cases: [error_cases.csv](../results_zam/difdl_all4test_ocr_20261209_betatest/comparison_all6_moc1_moc2_20261212/error_cases.csv).
- Probability maps (`.npy`) and per-run `infer_run.json`: `trufor_maps/`, `dtd_maps/`, `adcdnet_maps/`, `moc1_finetuned_maps/`, `moc2_vanilla_srm_maps/`, and `moc2_bgsrm_maps/` in the same results folder.
- Work plan and project concepts: [Zam work plan](ZAM_WORK_PLAN.md), [project guide](PROJECT_GUIDE_FOR_ZAM.md), and [benchmark notes](ZAM_BENCHMARK_NOTES.md).

## Remaining decisions

Zam's assigned local evaluation work is complete. Before presenting the numbers as final, the group still needs to accept the dataset version and Kiều needs to approve the metric protocol. No result, checkpoint, or code was pushed to GitHub.
