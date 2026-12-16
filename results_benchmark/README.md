# Kết quả Benchmark Chính thức 8 Mô hình (Commit `1e73038` — Test Sets 1–4 + Val Calibration + Bootstrap 95% CI)

Thư mục này lưu trữ bản tổng hợp nhẹ chính thức (`< 2.5 MB`, đã loại bỏ `per_image.csv` 63 MB, manifest CSV nặng và 115 GB `.npy`) từ đợt chạy tái lập chuẩn hóa trên **cả 4 tập Test** (`6.618` mẫu Test / `198` receipt nguồn + `1.014` mẫu Val / `169` receipt nguồn), dưới mã nguồn **`1e73038`**.

- **Toàn vẹn & Provenance:**
  - `69 / 69` checksum hiện có trong `SHA256SUMS_ZAM.txt` khớp `100%`; `difdl-synth-v2` khớp `19.326 / 19.326` file; `commercial-test-v2` khớp `2c64b3f1...`.
  - `24 / 24` `infer_meta/*_infer_run.json` (`val`, `test`, `commercial` × 8 mô hình) đều `status = complete`, `code_revision = 1e73038...`, **`100%` dùng `manifest` OCR** (`0` fallback morph), đúng cờ `sat_guard` (`2a/2b: False`, `2c: True [1.0, 254.5]`, `2d: True [2.0, 253.0]`).
  - `0` trùng lặp `source_id` giữa `Val` (`169`) và `Test All-4` (`198`); `2.712 / 2.712` `paired_crop` dùng đúng `pristine/` OCR (`0` dùng `images/` OCR).

---

## 1. Bảng Chính: Localization & Stress Test (`top-0.1%`, `thr = 0.50` — `comparison_table.md`)

| Mô hình | Seen: T-SROIE (F1 / IoU) | Seen: LaMa + SD-1.5 (F1 / IoU) | Unseen: AnyText (F1 / IoU) | Unseen: TD-2 (F1 / IoU) | Commercial v2 (AUC / F1) | 183 Clean (FPR ↓) | QF70 Seen1P / Unseen / TS-2P | QF50 Seen1P / Unseen / TS-2P |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `trufor` (ZS) | 0.5170 / 0.4108 | 0.4840 / 0.3893 | 0.6841 / 0.5464 | 0.6936 / 0.5539 | 0.7089 / 0.5394 | 0.4481 | 0.0972 / 0.1857 / 0.3161 | 0.0850 / 0.1835 / 0.3137 |
| `dtd` (ZS) | 0.4946 / 0.4103 | 0.3704 / 0.3024 | 0.8136 / 0.7102 | 0.7228 / 0.6230 | 0.2590 / 0.4914 | 1.0000 | 0.0170 / 0.2875 / 0.3519 | 0.0181 / 0.2535 / 0.2971 |
| `adcdnet` (ZS) | 0.6196 / 0.5276 | 0.1582 / 0.1252 | 0.6374 / 0.5566 | 0.4872 / 0.4111 | 0.7158 / 0.5379 | 0.2896 | 0.0350 / 0.4172 / 0.5098 | 0.0255 / 0.3804 / 0.4938 |
| `moc1` | 0.8736 / 0.7957 | **0.9286 / 0.8826** | 0.8662 / 0.7782 | 0.8058 / 0.7237 | 0.6306 / 0.6363 | 0.4372 | 0.8262 / 0.6979 / 0.8467 | 0.7324 / 0.6143 / **0.8096** |
| `moc2a_vanilla` | 0.8783 / 0.8010 | 0.9272 / 0.8809 | 0.8654 / 0.7781 | 0.8106 / 0.7300 | 0.7217 / 0.6518 | 0.3880 | 0.8248 / 0.6991 / 0.8442 | 0.7340 / 0.6172 / 0.8054 |
| `moc2b_bgsrm` | 0.8780 / 0.7999 | 0.9249 / 0.8783 | 0.8683 / 0.7841 | 0.8074 / 0.7271 | 0.6670 / 0.6565 | 0.2842 | 0.8253 / 0.7039 / **0.8504** | 0.7362 / 0.6213 / 0.8091 |
| **`moc2c_satguard_1_2545`** | **0.8798 / 0.8034** | 0.9266 / 0.8803 | **0.8705 / 0.7855** | **0.8107 / 0.7308** | **0.7361 / 0.6573** | 0.3497 | **0.8292 / 0.7118** / 0.8482 | 0.7353 / **0.6254** / **0.8096** |
| `moc2d_satguard_2_2530` | 0.8735 / 0.7973 | 0.9257 / 0.8791 | 0.8649 / 0.7761 | 0.7984 / 0.7170 | 0.6776 / 0.6417 | **0.2404** | 0.8219 / 0.6985 / 0.8452 | **0.7400** / 0.6154 / 0.8090 |

---

## 2. Detection Hiệu chỉnh trên Tập Val (`per_model_val_calibrated_metrics.csv`, `top-0.1%`, `FPR ≤ 5%` trên Val)

Mỗi mô hình dùng hai ngưỡng hiệu chỉnh riêng biệt trên tập Val (khớp độ phân giải): **$\tau_{\text{full}}$** trên `159` trang sạch `findit2/val` và **$\tau_{\text{crop}}$** trên `200` cặp crop sạch `lama+sd15` Val.

| Mô hình | $\tau_{\text{full}}$ | All-4 Recall @ $\tau_{\text{full}}$ | 183 Clean FPR @ $\tau_{\text{full}}$ | Comm Full-Ctrl FPR @ $\tau_{\text{full}}$ | $\tau_{\text{crop}}$ | All-4 Recall @ $\tau_{\text{crop}}$ | Paired-Crop FPR @ $\tau_{\text{crop}}$ | Comm Local Recall @ $\tau_{\text{crop}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `trufor` | 0.9380 | 0.7594 | 0.0383 | 0.0556 | 0.9992 | 0.0175 | 0.0151 | 0.0000 |
| `dtd` | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.8349 | 0.6996 | 0.0516 | 0.7333 |
| `adcdnet` | 0.7698 | 0.7187 | 0.0273 | 0.0556 | 0.9190 | 0.5044 | 0.0473 | 0.7333 |
| `moc1` | 0.8483 | 0.9729 | 0.0219 | 0.0000 | 0.9525 | **0.9155** | 0.0430 | 0.7333 |
| `moc2a_vanilla` | 0.8695 | 0.9673 | 0.0219 | 0.0000 | 0.9485 | 0.9124 | 0.0430 | **0.8000** |
| `moc2b_bgsrm` | 0.8480 | 0.9689 | 0.0219 | 0.0000 | 0.9517 | 0.9044 | 0.0473 | 0.7333 |
| **`moc2c_satguard_1_2545`** | 0.8571 | 0.9729 | **0.0164** | **0.0000** | 0.9534 | 0.8996 | 0.0366 | 0.7333 |
| `moc2d_satguard_2_2530` | 0.8038 | **0.9753** | **0.0164** | **0.0000** | 0.9547 | 0.8781 | **0.0344** | 0.6667 |

*(Tại ngưỡng chung $\tau_{\text{val}} = 0.9517$ của `moc2b_bgsrm`, cả 5 bản fine-tune đạt `0/183` FPR trên `findit2_clean` và `0/18` FPR trên đối chứng nguyên trang Commercial).*

---

## 3. Phân rã Commercial AI v2, Kích thước Vùng giả & Paired Bootstrap 95% CI (`n_boot = 1.000`)

1. **Test Set 4 (`commercial-test-v2`, `63` ảnh — `summary_commercial.csv`):**
   - **Local edits (`15` cặp `512×512`):** **`moc2c`** dẫn đầu `Pixel-F1 = 0.6573` (`Canva 0.755 / AUC 1.00`, `ChatGPT 0.570 / AUC 0.96`, `Gemini 0.648 / AUC 0.88`); **`moc2b`** đạt `0.6565` (`Gemini F1 0.662 / AUC 0.92`), vượt zero-shot `+12–16.6` điểm F1.
   - **Full-page edits (`15` cặp vẽ lại cả trang):** Toàn bộ 8 mô hình localization tụt xuống `AUC = 0.20–0.64` (cao nhất là `moc2c`: `ChatGPT 0.64`, `Gemini 0.56`) vì AI vẽ lại đồng đều cả tờ làm mất bất đồng nhất cục bộ (*lập luận trọng tâm Ch.4–5*).
   - **AI pass-through (`3` ca `operation=none`, `label=0`):** Tại `thr=0.5`, **`moc2b`** đạt **`0/3` (`0.0000`)** (các model khác `0.33–1.00`); tại $\tau_{\text{full}}$ và $\tau_{\text{val}}$ cả 5 bản fine-tune đều đạt `0/18` (`0.0000`).
2. **Theo kích thước vùng giả (`size_bin`, Original):**
   - `< 0.2%` (`n=34`): Zero-shot `0.2121–0.2406` → Fine-tune `0.5833–0.5943` (`+35%` F1).
   - `0.2%–1%` (`n=223`): Zero-shot `0.3701–0.4720` → Fine-tune `0.8247–0.8252`.
   - `≥ 1%` (`n=983`): Zero-shot `0.4713–0.6119` → **`moc2c` dẫn đầu `0.8981`**.
3. **Chênh lệch có ý nghĩa thống kê (`paired_diffs.csv` & `paired_diffs_thr05.csv`):**
   - `moc2b_bgsrm - moc1`: `183 Clean FPR @ 0.5` = **`-0.1530`** (`[-0.2131, -0.0928]`); `QF50 ALL F1` = **`+0.0040`** (`[+0.0007, +0.0075]`).
   - `moc2b_bgsrm - moc2a_vanilla`: `183 Clean FPR @ 0.5` = **`-0.1038`** (`[-0.1530, -0.0492]`); `QF70 ALL F1` = **`+0.0037`** (`[+0.0002, +0.0081]`); `QF50 ALL F1` = **`+0.0034`** (`[+0.0008, +0.0061]`).
   - `moc2c_satguard_1_2545 - moc2b_bgsrm`: `Original ALL F1` = **`+0.0021`** (`[+0.0001, +0.0043]`); `QF70 ALL F1` = **`+0.0039`** (`[+0.0004, +0.0071]`), `AUC` = **`+0.0033`** (`[+0.0002, +0.0069]`); `QF50 ALL AUC` = **`+0.0048`** (`[+0.0012, +0.0084]`).
   - `moc2d_satguard_2_2530 - moc2b_bgsrm`: đánh đổi localization (`Original ALL F1` = `-0.0036` `[-0.0074, -0.0003]`) lấy FPR thấp nhất (`0.2404` / `0.0344`).
