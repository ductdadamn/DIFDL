# Zam Final Benchmark Rerun (`1e73038` Official Release + `commercial-test-v2`)

**Status:** COMPLETE & VERIFIED (`2026-12-16`)  
**Code revision:** `1e730385bf3ad69bae705c69b90173bcba0aee63` (`origin/main`)  
**Scope:** Zam Tasks 12–15 (clean Val calibration + 8-model evaluation across Test Sets 1–4 + paired clustered bootstrap CIs + BG-SRM forensic map exports for Mỹ).

---

## 1. Storage & Deliverable Layout

Lightweight deliverables (`< 0.6 GB`) live in this folder on `C:`:
- `manifests/` — Verified Val (`1,014` rows), Test Set 1–2–3 (`6,555` rows), Commercial v2 (`63` rows), and Combined All-4 (`6,618` rows) manifests + `.meta.json` audit files.
- `val_eval_top01/`, `val_thresholds_top01_fpr05.json`, `val_thresholds_split_top01_fpr05.json` — Clean Val (`top-0.1%`) evaluation and calibrated $\tau_{\text{full}}$, $\tau_{\text{crop}}$, and $\tau_{\text{joint}}$ (`FPR <= 5%`).
- `test_eval_top01/` + `comparison/` — Test Set 1–2–3 (`6,555 × 8 = 52,440` rows, `top-0.1%`, `thr=0.5`, `bootstrap_ci=1000`).
- `commercial_eval_top01/` & `commercial_eval_top01_tau_val/` — Standalone Test Set 4 (`commercial-test-v2`, `63 × 8 = 504` rows, `bootstrap_ci=1000`, at both `thr=0.5` and `thr=0.951662`).
- `all4_eval_top01/` + `comparison_all4/` — Combined All-4 Test Sets (`6,618 × 8 = 52,944` rows, `top-0.1%`, `thr=0.5`).
- `all4_eval_top01_tau_val/` + `comparison_all4_tau_val/` — Official final Combined All-4 evaluation (`--aggregation topk --top-percent 0.1 --image-threshold 0.9516622643960293 --bootstrap-ci 1000` + 4 paired comparisons).
- `per_model_val_calibrated_metrics.csv` — Per-model Test Set 1–4 Recall & FPR evaluated at each model's own Val-calibrated $\tau_{\text{full}}$ and $\tau_{\text{crop}}$.
- `forensic_maps_moc2b/` (`50` `.npz` archives) & `forensic_maps_commercial_moc2b/` (`63` `.npz` archives) — BG-SRM (`moc2b_bgsrm`) forensic map exports (`PPE` vs `BG-SRM`) for Mỹ.
- `infer_meta/` — All `24` `infer_run.json` provenance files (`val`, `test`, `commercial` × 8 models) copied from `D:` so full checkpoint hashes and OCR/DCT audit logs travel with this folder.
- `docs/ZAM_WORK_NOTES.md` & `SHA256SUMS.txt` — Work log and SHA-256 verification manifest for this bundle.
- `run_zam_fresh.ps1` & `run_commercial_v2.ps1` — Exact reproducible runner scripts.

Heavy `.npy` probability maps (`~115 GB`) are stored on `D:\DIFDL_results_zam\fresh_rerun_1e73038_maps\`:
- `val_maps/<model>/` — `1,014` `.npy` + `infer_run.json` × 8 models
- `test_maps/<model>/` — `6,555` `.npy` + `infer_run.json` × 8 models
- `commercial_maps/<model>/` — `63` `.npy` + `infer_run.json` × 8 models
- `all4_maps/<model>/` — `6,618` NTFS hardlinks (`0` extra disk bytes) × 8 models

---

## 2. Provenance & Integrity Verification

- `difdl-synth-v2` release verified against `SHA256SUMS` (`19,326 / 19,326` files OK); `RELEASE.json` SHA-256: `25e3441fa3981f29866ab34ffd9e0f8180e1ede27a63184791daf04de634b4e7`.
- `commercial-test-v2.tar` verified against `TARS.sha256`: `2c64b3f129a8cef76aeb7eab73893bd424bb627151e2c002331b9d4aabe95ab9` (30 forged + 33 pristine = 63 images; 15 local pairs, 15 fullpage pairs, 3 AI-passthrough controls; zero forged->pristine OCR fallback).
- Manifest SHA-256s:
  - `difdl_val_1e73038_official.csv`: `ffb67cc6aac09718afcadb5b5c5b545040cfc2394516b90fb5ba0b5e46605750` (`1,014` rows, `169` sources)
  - `difdl_test_1e73038_official.csv`: `504c3e07805f19c997265d5f801228c4c5f9817bf443a2a9d59c16433ec5a280` (`6,555` rows, `198` sources, `1,347` canonicalized paired-control OCR groups)
  - `commercial_test_v2.csv`: `3d757195f24bb7ceb34ec7ecf8f8c55e72f43f3c21788ee4968d5285c1875db5` (`63` rows)
  - `difdl_all4_1e73038_official.csv`: `b9c68a426a3b0a2aacf7a9a6c5212af448661212b8925cd2c833745ab5734558` (`6,618` rows, `198` sources)
- Automated audit passed with **0 issues**: all `24 / 24` `infer_run.json` files have `status="complete"`, `code_revision=1e73038...`, consistent `ckpt_sha256` across splits, `100%` `"manifest"` OCR on all 6 OCR-using models, and `0` missing/NaN/Inf/out-of-range scores across all evaluated rows (`52,944` rows in `all4_eval_top01_tau_val`).

---

## 3. Main Comparison Table — All 4 Test Sets (`top-0.1%`)

### 3A. Default Threshold (`0.50`, from `comparison_all4/comparison_table.md`)

| Model | Seen: T-SROIE (F1 / IoU) | Seen: LaMa + SD-1.5 (F1 / IoU) | Unseen: AnyText (F1 / IoU) | Unseen: TextDiffuser (F1 / IoU) | Wild: Commercial (AUC / F1) | 183 Clean (FPR ↓) | QF70 Seen1P / Unseen / T-SROIE2P (F1) | QF50 Seen1P / Unseen / T-SROIE2P (F1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| trufor | 0.5170 / 0.4108 | 0.4840 / 0.3893 | 0.6841 / 0.5464 | 0.6936 / 0.5539 | 0.7089 / 0.5394 | 0.4481 (n=183) | 0.0972 / 0.1857 / 0.3161 | 0.0850 / 0.1835 / 0.3137 |
| dtd | 0.4946 / 0.4103 | 0.3704 / 0.3024 | 0.8136 / 0.7102 | 0.7228 / 0.6230 | 0.2590 / 0.4914 | 1.0000 (n=183) | 0.0170 / 0.2875 / 0.3519 | 0.0181 / 0.2535 / 0.2971 |
| adcdnet | 0.6196 / 0.5276 | 0.1582 / 0.1252 | 0.6374 / 0.5566 | 0.4872 / 0.4111 | 0.7158 / 0.5379 | 0.2896 (n=183) | 0.0350 / 0.4172 / 0.5098 | 0.0255 / 0.3804 / 0.4938 |
| moc1 | 0.8736 / 0.7957 | 0.9286 / 0.8826 | 0.8662 / 0.7782 | 0.8058 / 0.7237 | 0.6306 / 0.6363 | 0.4372 (n=183) | 0.8262 / 0.6979 / 0.8467 | 0.7324 / 0.6143 / 0.8096 |
| moc2a_vanilla | 0.8783 / 0.8010 | 0.9272 / 0.8809 | 0.8654 / 0.7781 | 0.8106 / 0.7300 | 0.7217 / 0.6518 | 0.3880 (n=183) | 0.8248 / 0.6991 / 0.8442 | 0.7340 / 0.6172 / 0.8054 |
| moc2b_bgsrm | 0.8780 / 0.7999 | 0.9249 / 0.8783 | 0.8683 / 0.7841 | 0.8074 / 0.7271 | 0.6670 / 0.6565 | 0.2842 (n=183) | 0.8253 / 0.7039 / 0.8504 | 0.7362 / 0.6213 / 0.8091 |
| moc2c_satguard_1_2545 | **0.8798 / 0.8034** | 0.9266 / 0.8803 | **0.8705 / 0.7855** | **0.8107 / 0.7308** | **0.7361 / 0.6573** | 0.3497 (n=183) | **0.8292 / 0.7118** / 0.8482 | 0.7353 / **0.6254** / **0.8096** |
| moc2d_satguard_2_2530 | 0.8735 / 0.7973 | 0.9257 / 0.8791 | 0.8649 / 0.7761 | 0.7984 / 0.7170 | 0.6776 / 0.6417 | **0.2404 (n=183)** | 0.8219 / 0.6985 / 0.8452 | **0.7400** / 0.6154 / 0.8090 |

### 3B. Val-Calibrated Thresholds (`top-0.1%`, `FPR <= 5%` on Clean Val)

Each model calibrated strictly on Val (`159` `findit2/val` full receipts for $\tau_{\text{full}}$; `200` deduplicated `lama+sd15` val paired controls for $\tau_{\text{crop}}$), then evaluated frozen on Original Test Sets 1–4 (`per_model_val_calibrated_metrics.csv`):

| Model | $\tau_{\text{full}}$ | Test All-4 Recall @ $\tau_{\text{full}}$ | Test 183 Clean FPR @ $\tau_{\text{full}}$ | Test Comm Full-Ctrl FPR @ $\tau_{\text{full}}$ | $\tau_{\text{crop}}$ | Test All-4 Recall @ $\tau_{\text{crop}}$ | Test Paired-Crop FPR @ $\tau_{\text{crop}}$ | Test Comm Local Recall @ $\tau_{\text{crop}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| trufor | 0.9380 | 0.7594 | 0.0383 | 0.0556 | 0.9992 | 0.0175 | 0.0151 | 0.0000 |
| dtd | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.8349 | 0.6996 | 0.0516 | 0.7333 |
| adcdnet | 0.7698 | 0.7187 | 0.0273 | 0.0556 | 0.9190 | 0.5044 | 0.0473 | 0.7333 |
| moc1 | 0.8483 | 0.9729 | 0.0219 | 0.0000 | 0.9525 | 0.9155 | 0.0430 | 0.7333 |
| moc2a_vanilla | 0.8695 | 0.9673 | 0.0219 | 0.0000 | 0.9485 | 0.9124 | 0.0430 | 0.8000 |
| moc2b_bgsrm | 0.8480 | 0.9689 | 0.0219 | 0.0000 | 0.9517 | 0.9044 | 0.0473 | 0.7333 |
| moc2c_satguard_1_2545 | 0.8571 | 0.9729 | **0.0164** | **0.0000** | 0.9534 | 0.8996 | 0.0366 | 0.7333 |
| moc2d_satguard_2_2530 | 0.8038 | **0.9753** | **0.0164** | **0.0000** | 0.9547 | 0.8781 | **0.0344** | 0.6667 |

At the shared `moc2b_bgsrm` joint Val threshold (`--image-threshold 0.9516622643960293`, `all4_eval_top01_tau_val`), all 5 adapted models achieve **`0.0000` (`0/183`)** FPR on `findit2_clean`, **`0.0000` (`0/18`)** FPR on Commercial full-page controls, and `3.66%–4.73%` FPR on `paired_crop` with `89.96%–91.95%` All-4 Recall.

---

## 4. Test Set 4 (`commercial-test-v2`, 63 Images) Breakdown

From `commercial_eval_top01/summary.csv` (`thr = 0.50`, `n_boot = 1000`):
- **Local Commercial Edits (15 pairs: 5 Canva, 5 ChatGPT, 5 Gemini, with pixel GT):**
  - `moc2c_satguard_1_2545`: Pixel F1 `0.6573` (IoU `0.5511`), AUC Canva `1.00`, ChatGPT `0.96`, Gemini `0.88`.
  - `moc2b_bgsrm`: Pixel F1 `0.6565` (IoU `0.5475`), AUC Canva `1.00`, ChatGPT `0.96`, Gemini `0.92`.
  - `moc2a_vanilla`: Pixel F1 `0.6518`; `moc2d_satguard_2_2530`: `0.6417`; `moc1`: `0.6363`.
  - Zero-shot baselines trail by 10–16.6 F1 points: `trufor` `0.5394`, `adcdnet` `0.5379`, `dtd` `0.4914`.
- **Full-page Controls (`n = 18`) & AI-Passthrough Controls (`n = 3`):**
  - At `thr = 0.50`, `moc2b_bgsrm` achieves the lowest false positive rate of all 8 models: **`0.1111` (`2/18`)** across all full-page controls and **`0.0000` (`0/3`)** on AI-passthrough controls (vs `moc1` `0.4444` / `0.3333`, `moc2a_vanilla` `0.3333` / `0.3333`, `trufor` `0.4444` / `0.3333`, `dtd` `1.0000` / `1.0000`).
  - At Val-calibrated $\tau_{\text{val}} = 0.9517$, all 5 adapted models reach **`0.0000` (`0/18`)** FPR on full-page controls.

---

## 5. Key Paired Clustered Bootstrap 95% CIs (`n_boot = 1,000`)

From `all4_eval_top01_tau_val/paired_diffs.csv` (and `test_eval_top01/paired_diffs.csv` for `thr = 0.50` FPR):
- **`moc2b_bgsrm` vs `moc1`:**
  - Original `183 Clean` FPR (`thr=0.50`): `-0.1530` (`95% CI [-0.2131, -0.0928]`) — statistically significant reduction.
  - `QF50 ALL` Pixel F1: `+0.0040` (`95% CI [+0.0007, +0.0075]`) — statistically significant gain.
- **`moc2b_bgsrm` vs `moc2a_vanilla`:**
  - Original `183 Clean` FPR (`thr=0.50`): `-0.1038` (`95% CI [-0.1530, -0.0492]`) — statistically significant reduction.
  - `QF70 ALL` Pixel F1: `+0.0037` (`95% CI [+0.0002, +0.0081]`); `QF50 ALL` Pixel F1: `+0.0034` (`95% CI [+0.0008, +0.0061]`) — both statistically significant gains.
- **`moc2c_satguard_1_2545` vs `moc2b_bgsrm`:**
  - `Original ALL` Pixel F1: `+0.0021` (`95% CI [+0.0001, +0.0043]`) — statistically significant gain.
  - `QF70 ALL` Pixel F1: `+0.0039` (`[+0.0004, +0.0071]`), Image AUC: `+0.0033` (`[+0.0002, +0.0069]`).
  - `QF50 ALL` Image AUC: `+0.0048` (`[+0.0012, +0.0084]`).
- **`moc2d_satguard_2_2530` vs `moc2b_bgsrm`:**
  - Trades localization slightly (`Original ALL` $\Delta\text{F1} = -0.0036$ `[-0.0074, -0.0003]`) for the lowest uncalibrated `183 Clean` FPR (`0.2404`) and lowest calibrated `paired_crop` FPR (`0.0344`).
