# AGENTS.md — Ngữ cảnh Dự án & Quy tắc Làm việc (DIFDL — Hướng B / Phương án 3A+)

## 1. Tổng quan Dự án & Mốc thời gian
- **Đề tài:** *Document Image Forgery Detection and Localization: Benchmarking and Adapting SOTA Methods* (Đồ án nhóm năm cuối ngành Khoa học Dữ liệu — 7 sinh viên, 8 tuần: `16/11/2026` – `12/01/2027`).
- **Ngôn ngữ giao tiếp:** Trả lời bằng **tiếng Việt** ngắn gọn, rõ ràng, giữ thuật ngữ chuyên ngành tiếng Anh phổ biến.
- **Triết lý:** **100% miền Tài liệu & Hóa đơn (Document/Receipt)**, lý giải xử lý tín hiệu chặt chẽ – thực nghiệm công bằng – dễ bảo vệ trong 15 phút; mọi ý tưởng mở rộng ngoài phạm vi đẩy vào Chương 5 (*Future Work*).
- **Các mốc cứng (Hard Deadlines):**
  - `29/11/2026`: Báo cáo tiến độ 1 — **ĐÃ XONG Mốc 0** (`Mean Val F1 = 0.6130` trên `RTX 5060 Ti 16GB`), EDA, dữ liệu đa Generator & bảng Zero-shot.
  - `06/12/2026`: Mốc 1 (Data Adaptation Baseline — Đa Generator 60/40 + vá `LovaszLoss`) — **ĐÃ XONG (`02/12`)** (`Receipt Mean Val F1 = 0.9241 @ Ep 23`: `T-SROIE 0.8832`, `LaMa 0.9362`, `SD-1.5 0.9531`, `DocTamper Retention 0.7694`, lưu tại `results_moc1/`).
  - `13/12/2026`: Mốc 2 (`ADCDNetWithBGSRM` + Ablation `Vanilla SRM` vs `BG-SRM` & `Saturation Guard` + đánh giá đủ 4 tập Test) — **ĐÃ HOÀN TẤT TOÀN BỘ (`16/12` — `1e73038`)**: Train 4 bản (`BG-SRM v1` Val `0.9257`, `Sat 1/254.5` `0.9252`) & Benchmark chính thức 8 mô hình trên đủ 4 tập Test + Val calibration (`top-0.1%`, `FPR ≤ 5%`) + `1.000` bootstrap CI tại `results_benchmark/`: **`Mốc 2c SatGuard [1.0, 254.5]`** đứng #1 toàn diện (`T-SROIE 0.8798`, `AnyText 0.8705`, `TD-2 0.8107`, `Commercial v2 0.6573`, `QF70 0.8292/0.7118`, `FPR-183 @ τ_full = 0.0164`, Recall `0.9729`), còn **`Mốc 2b BG-SRM v1`** cắt `FPR-183` có ý nghĩa thống kê (`-15.3%` vs Mốc 1, `-10.4%` vs Vanilla) và thắng `QF50` (`+0.0040/+0.0034`).
  - `20/12/2026`: **Code & Experiment Freeze (`v1.0-freeze`)** — **ĐÃ ĐẠT (`20/12`)**: đã tích hợp benchmark 8 model (`1e73038`, `results_benchmark/`), đối chứng độc lập `MEF-Net` (`75cb99b`, `results_mef/final/`), và đồng bộ toàn bộ docs (`README.md`, `MASTER_PLAN.md`, `TIEN_DO_CONG_VIEC.csv`, `docs/TEAM_NOTES.md`).
  - `12/01/2027`: Nộp báo cáo chính thức.

---

## 2. Quyết định Kỹ thuật Đã Khóa (Cập nhật `29/11/2026` — KHÔNG đề xuất lại hướng đã loại)
- **Vị thế SOTA chuẩn xác của `ADCD-Net` (ICCV 2025, Bảng 1 `ADCD-Net/fig/docpro.png`):**
  - Top 1 toàn cục 7 bộ Doc Protocol (`Avg. All = 0.588`), Top 1 liên miền (`Avg. C = 0.450`), và **Top 1 trên hóa đơn `T-SROIE` (`0.623` > `CAT-Net` `0.609` > `FFDN` `0.533` > `DTD` `0.525` > `TruFor` `0.213`)** *(chỉ kém `FFDN` ở In-Domain `DocTamper`: `0.771` vs. `0.813`)*.
  - Nhánh `FindItAgain!` (ICDAR'23) thiên về kiểm tra logic OCR/toán học; chưa có mô hình Visual Forensics pretrained riêng cho hóa đơn mạnh hơn `ADCD-Net`.
- **Cải tiến đề xuất (`BG-SRM` — Background-Guided Truncated SRM):**
  - Phân tách rõ 3 dải tần số: **Tần số thấp (`PPE` sẵn có)** đo màu nền/độ sáng vĩ mô; **Tần số khối `8×8` (`FPH` DCT)** bắt lệch lưới JPEG; **Tần số cao (`BG-SRM`)** bắt *over-smoothing* hoặc *VAE/upsampling artifacts* của hạt nhiễu giấy in nhiệt.
  - **Hạn chế mạnh đáp ứng biên chữ (`BG-SRM` ≠ *naive* Edge Detection) nhờ 2 cơ chế (+ `Saturation Guard`):** (1) **Truncation/Clamping `[-3, +3]`** cắt bão hòa mép chữ đen–trắng (`0 → 255`), và (2) **Đối chiếu độ phân tán cục bộ nền giấy thật (`ocr_mask == 0`)** $\tilde{v}_{\text{loc}} = \text{AvgPool}_{9\times 9}((r - \mu_{\text{loc}})^2)$ ở `float32` so với nền giấy chuẩn *(kèm `Saturation Guard [1.0, 254.5]` ở `Mốc 2c`; trung thực trong Limitations: cơ chế này hạn chế mạnh chứ không triệt tiêu tuyệt đối đáp ứng biên chữ)*.
  - Điều biến dư khởi tạo `0` vào `feat` trước `out_head`, bảo toàn `weights/ADCDNet.pth` và **toàn bộ 6 hàm loss gốc** trong `src/main.py` (kèm bản vá `LovaszLoss.movedim(1, -1)` cho cả Mốc 1 & Mốc 2).
- **Các hướng ĐÃ LOẠI BỎ (không đưa lại vào phạm vi chính):**
  - Tự build & train từ đầu (*from scratch*) một model riêng cho hóa đơn trên 483 hóa đơn sạch (loại vì chắc chắn overfit, yếu hơn hẳn SOTA pretrained 120k ảnh và gây vỡ tiến độ `20/12`).
  - Copy-Move (`get_cm_map`) trên `findit2` manual CPI (PoC Zero-shot Pixel-F1 = `0.0278` $\rightarrow$ Future Work).
  - `OSTF_test` (3.046 ảnh cảnh tự nhiên/poster làm nhiễu `PPE` $\rightarrow$ Future Work).
  - Web demo Streamlit (thay bằng hình trực quan hóa 300 DPI).
  - Fine-tune `TruFor` và `DTD` (chỉ đánh giá **Zero-shot**).

---

## 3. Dữ liệu Đa Generator & Quy tắc Chống Rò rỉ (Zero Data Leakage)
Toàn bộ dữ liệu hóa đơn chia tách tuyệt đối theo ID gốc của `findit2/{train,val,test}.txt`:
- **Dữ liệu đã xác minh trên đĩa:**
  - `T-SROIE_test/` (`1.579` ảnh `512×512` JPG): khớp 100% ID `findit2` (`998` train / `255` val / `326` test / `0` ảnh ngoài).
  - `findit2/` (`988` PNG, median `932×1697`): `train.txt` (`483` sạch — **bỏ qua dòng lỗi `X51008114260.png`**), `val.txt` (`159` sạch), `test.txt` (`183` sạch).
  - `doctamper_root/DocTamperV1 -> archive`: `TrainingSet` (`120.000`), `TestingSet` (`30.000`), `SCD` (`18.000`), `FCD` (`2.000`) + `exp_data/qt_table.pk` + `exp_data/pks/`.
- **Đa dạng Generator, Hành vi gian lận (Removal / Replacement / Insertion) & Miền huấn luyện gốc:**
  - **Train (~4.300 mẫu/epoch — 60% Hóa đơn AI / 40% `DocTamperV1`):** `998` `T-SROIE` (*SRNet GAN, Replacement*) + `~1.000` `LaMa` (*FFC CNN, `Places2`, Removal*) + `~500` `SD-1.5 Inpainting` (*Latent Diffusion, `LAION`, Removal*; dilate mask 2–3px + prompt nền giấy trống + ghép biên 3px; kèm 5–10 mẫu thử viết chữ minh họa hạn chế miền gốc) + `~1.800` `DocTamperV1-TrainingSet` replay buffer. Nén JPEG `min_qf = 65` ngay từ Epoch 1. *(Train dùng crop/mask khác nhau giữa LaMa & SD-1.5; Test dùng chung 200 mảnh/mask cho cặp LaMa vs SD-1.5).*
  - **Val (~555 mẫu):** `255` `T-SROIE` val + `~200` `LaMa` val + `~100` `SD-1.5` val (từ 159 hóa đơn sạch `findit2/val`).
  - **Test Set 1 (Seen AI — ~726 ảnh):** `326` `T-SROIE` test + `200` `LaMa` test + `200` `SD-1.5 Removal` test (paired cùng 200 mảnh/mask từ `findit2/test`).
  - **Test Set 2 (Unseen Open-Source AI — ~400–450 ảnh):** `~250` **`AnyText`** (*Diffusion+ControlNet — `AnyWord-3M`, Replacement & Insertion*) + `~150–200` **`TextDiffuser` / `TextDiffuser-2`** *(hoặc `MOSTEL` dự phòng; `MARIO-10M` OCR, Replacement)* trên mảnh `512×512` của `findit2/test`, **ghép biên mềm Gaussian 3px** ($I_{\text{out}} = M \odot I_{\text{AI}} + (1 - M) \odot I_{\text{orig}}$); **tuyệt đối không dùng lúc Train**.
  - **Test Set 3 (Pristine & Stress):** `183` ảnh sạch `findit2/test` (đo Image FPR $\downarrow$) + bản nén JPEG `QF=70, 50` của Test Set 1 & 2.
  - **Test Set 4 (Commercial AI Wild Case Study — ~25–30 ảnh):** Hóa đơn `findit2/test` sửa bằng `ChatGPT (gpt-image-1)` / `Gemini Image Editing` / `Canva`.

---

## 4. Ba Mốc Thực nghiệm & Thước đo
1. **Mốc 0 — Sanity-check Reproduction *(ĐÃ HOÀN TẤT `29/11` — `reproduce_adcd/`)*:** Chạy `src/main.py` nguyên bản repo tác giả từ `weights/docres.pkl` trên **20% `DocTamperV1` (`24.000` mẫu)** trong **20 epochs** (`RTX 5060 Ti 16GB`, `bs=8, accum=2`, `peak 6.66 GB`): `Mean Val F1: 0.2649 → 0.6130 (Ep 17) / 0.6109 (Ep 20)`, `TestingSet: 0.6586`, `FCD: 0.6208`, `SCD: 0.5877`.
2. **Mốc 1 — Data Adaptation Baseline *(ĐÃ HOÀN TẤT `02/12` — `results_moc1/`)*:** Fine-tune `ADCD-Net` nguyên bản (+ vá `LovaszLoss`) từ `weights/ADCDNet.pth` trên tập 60/40 đa Generator (`25 epochs`, `bs=8, accum=4`, `lr=1e-5 -> 1e-6`, `min_qf=65`, `seed=42`, `~6h23m` trên `RTX 5060 Ti 16GB`, `Peak 6.66 GB`): **Best Ep 23** đạt `Receipt Mean Val F1 = 0.9241` (`IoU = 0.8735`: `T-SROIE 0.8832`, `LaMa 0.9362`, `SD-1.5 0.9531`), giữ vững `DocTamper = 0.7694`, `loss_iou` giảm mượt `0.300 -> 0.191`.
3. **Mốc 2 — Proposed & Ablation (`ADCDNetWithBGSRM` — *(ĐÃ XONG TRAIN 4 BẢN `05–09/12` — `results_moc2/`)*):** Fine-tune trên **cùng dữ liệu, bản vá `LovaszLoss` & siêu tham số** với Mốc 1 (`lr=1e-5` backbone/`out_head`, `srm_lr=1e-4` riêng `srm_branch`, `seed=42`, `~6.5h`/run trên `RTX 5060 Ti 16GB`, `Peak 6.66–6.67 GB`): **`BG-SRM v1`** (`+1.425` params) đạt **Best Ep 25** `Receipt Mean Val F1 = 0.9257` (`IoU = 0.8748`: `T-SROIE 0.8846`, `LaMa 0.9405`, `SD-1.5 0.9520`, `DocTamper = 0.7738`); **`BG-SRM Sat 1/254.5`** đạt **Best Ep 21** `0.9252` (`T-SROIE 0.8868` peak, `LaMa 0.9397`, `DocTamper = 0.7690`); **`BG-SRM Sat 2/253.0`** đạt **Best Ep 25** `0.9228` (`LaMa 0.9343` bị cắt ngưỡng `253`, giữ **`DocTamper = 0.7762`** peak); **`Vanilla SRM`** (`+993` params) đạt `0.9249` (`DocTamper = 0.7692`).
- **Baselines đối chiếu & Kết quả Benchmark Chính thức (`1e73038`, `results_benchmark/`):** Đã đánh giá trọn bộ **8 mô hình** (`TruFor`, `DTD`, `ADCD-Net` ZS, `Mốc 1`, `Mốc 2a Vanilla`, `Mốc 2b BG-SRM v1`, `Mốc 2c SatGuard 1.0/254.5`, `Mốc 2d SatGuard 2.0/253.0`) trên đủ **4 tập Test** (`6.618` ảnh, `top-0.1%`, `100%` manifest OCR gồm `pristine/` OCR) kèm Val calibration ($\tau_{\text{full}}$ trên 159 `findit2/val`, $\tau_{\text{crop}}$ trên 200 cặp Val) & `1.000` source-clustered bootstrap CIs: **`Mốc 2c`** #1 tổng thể (`T-SROIE 0.8798`, `AnyText 0.8705`, `TD2 0.8107`, `Comm v2 Local 0.6573`, `FPR-183 @ τ_full = 0.0164`), **`Mốc 2b`** giảm `FPR-183` và thắng `QF50/QF70` so với `Mốc 1`/`Vanilla` có ý nghĩa thống kê (`95% CI`). Trên `Commercial Full-page` (`15+3` ca AI vẽ lại cả trang), cả 8 mô hình localization tụt về `AUC 0.20–0.64` (dẫn sang Future Work Ch.5).
- **Metrics:** Pixel-F1 & IoU (ảnh giả), Image-level ROC-AUC (toàn tập), Image-level FPR $\downarrow$ (183 ảnh sạch), Stress Test `QF=70, 50`.

---

## 5. Hạ tầng Phần cứng & Môi trường
- **Server Chính Thức Mới:** **`1 × NVIDIA RTX 5060 Ti (16GB VRAM, Blackwell sm_120) + 64GB RAM + 1TB Storage + Intel Core Ultra 7`**.
  - **Chiến lược chạy:** Chạy trực tiếp trọn gói cả `AnyText`/`TextDiffuser`/`SD-1.5`/`LaMa`/`PaddleOCR`/Eval lẫn train Mốc 0/1/2/Ablation trên cùng server (`fp16` AMP + `grad_ckpt`, `bs=8, accum=4` [`6.66 GB`] hoặc `bs=16, accum=2` [`~12–13 GB`] $\rightarrow$ `effective bs = 32`, `workers=6..8`, `pin_memory=True`, `TMPDIR=/dev/shm`). Tốc độ đo thật ~5.2 mẫu/s ($\approx 13–14$ phút/epoch cho tập 4.300 mẫu).
  - **Cảnh báo Blackwell (`sm_120`):** Server dùng **PyTorch CUDA 12.8 (`cu128`)** — KHÔNG cài đè `torch==2.3.0+cu121` của máy RTX 4060.
- **Máy cá nhân của nhóm:** 3 × RTX 4060 8GB (Viết [máy hiện tại], Quag, desktop Zam), 1 × RTX 3050 (Zang), laptop văn phòng (Kiều, Mỹ, Thiết).
- **Môi trường Python cục bộ (RTX 4060):** `/home/florian_viet/project/group_def/.venv` (Python `3.10.22`, `torch==2.3.0+cu121`, `albumentations==2.0.8`, `jpeg2dct==0.2.4` [cần `libjpeg-dev`], `lmdb`, `opencv-python-headless`, `efficientnet-pytorch`, `einops`).

---

## 6. Phân công 7 Thành viên
- **Squad 1 (Data/QA/Slide):** **Mỹ** (chủ trì sinh & phát hành `difdl-synth-v2` gồm `LaMa`/`SD-1.5`/`AnyText`/`TextDiffuser-2`/`T-SROIE`/JPEG stress, Visual QA, hình 300 DPI `PPE` vs `BG-SRM`, Slide Deck), **Thiết** (chủ trì **Test Set 4 `commercial-test-v2`** — 33 ca thật `ChatGPT/Gemini/Canva`, rà soát báo cáo).
- **Squad 2 (Model/Infra):** **Viết** *(người dùng — Leader/PM, tiếp quản `ds_hybrid.py` & `BG-SRM` + `SatGuard`, chủ biên Báo cáo)*, **Quag** (audit độc lập, thực nghiệm đối chứng `MEF-Net` [`75cb99b`], viết nháp Ch.3), **Zang** (quản trị Server `RTX 5060 Ti 16GB`, trích `ocr_mask/`, hoàn tất train Mốc 0/1/2 — 6 run).
- **Squad 3 (Eval/Học thuật):** **Zam** (benchmark chính thức 8 mô hình trên đủ 4 tập Test + Val calibration + `forensic_maps` [`1e73038`]), **Kiều** (Cố vấn học thuật, **tại Pháp CET = UTC+1, chậm VN 6h** $\rightarrow$ gửi review trước `15:00 VN`; họp sync Thứ 4 & CN `20:30 VN = 14:30 CET`; đã chốt Metrics Protocol `top-0.1%`, viết nháp Ch.2 & Error Analysis).

---

## 7. Cấu trúc Thư mục, Quy tắc Bất khả xâm phạm & Các Lỗi Kỹ thuật Đã Biết
- **TUYỆT ĐỐI KHÔNG chỉnh sửa các thư mục tham chiếu/dữ liệu gốc:** `ADCD-Net/`, `findit2/`, `doctamper_root/archive/`, `T-SROIE_test/`, `OSTF_test/`. Code phát triển chỉ đặt trong `src/` và `scripts/`.
- **KHÔNG commit/stage:** dữ liệu/weights nặng (đã có trong `.gitignore`).
- **Trạng thái code `src/`:** `src/cfg.py` đã trỏ đường dẫn đúng; `src/ds.py` đã vá `BGR -> RGB` (dòng 417) và `load_or_fallback_bboxes()`; `src/loss/lovasz_loss.py` đã vá `torch.movedim(probas, 1, -1)` (dòng 172).
- **4 bẫy kỹ thuật cần nhớ:**
  1. **Cấm `bs = 1` khi train:** `BatchNorm1d` trong `dct_align_head` crash (`ValueError`) $\rightarrow$ luôn dùng `bs >= 2`, `drop_last=True`.
  2. **Bật `enable_grad_checkpointing()` trên máy 8GB:** Tắt sẽ OOM ở `bs = 2`; bật giảm xuống `1.97 GB` (`bs=2`) và `3.49 GB` (`bs=4`).
  3. **Tối ưu DataLoader:** `dl_workers = 0` chậm $\rightarrow$ dùng `workers = 6..8` trên server (`64GB RAM`) + `pin_memory=True, persistent_workers=True`, `OMP_NUM_THREADS=1`, `cv2.setNumThreads(0)`.
  4. **I/O `/tmp` trong `multi_jpeg()` (`src/ds.py`):** Chạy server đặt `TMPDIR=/dev/shm` (hoặc tối ưu `BytesIO` + NumPy `reshape/transpose`).

---

## 8. File Tham chiếu Chính
- `MASTER_PLAN.md`: Kế hoạch 8 tuần chi tiết, Generator Zoo, lý thuyết tần số & cấu trúc báo cáo 5 chương.
- `TIEN_DO_CONG_VIEC.csv`: Bảng phân công 32 đầu việc của 7 thành viên.
- `reproduce_adcd/`: Kết quả Mốc 0 (`metrics_epoch.csv`, `run_config.json`, `subset_20pct_ids.json`, `moc0_curves_report.png`).
- `results_moc1/`: Kết quả Mốc 1 (`metrics_epoch.csv`, `run_config.json`, `moc1_curves.png`, `moc1_curves_report.png`).
- `results_moc2/`: Kết quả Mốc 2 (`bgsrm/`, `vanilla/`, `satguard/`, `sat253/`, `moc2_ablation_report.png`).
- `results_benchmark/`: Kết quả benchmark chính thức 8 mô hình dưới `1e73038` (`comparison_table*.{md,csv}`, `per_model_val_calibrated_metrics.csv`, `val_thresholds*.json`, `summary*.csv`, `paired_diffs*.csv`, `error_cases.csv`, `infer_meta/`, `eval_runs/`, `manifests_meta/`, `test_source_ids_198.txt`, `test_set_metadata_summary.csv`, `README.md`); kho `.npy` nặng lưu cục bộ tại `zam_benchmark_20261212/` và `zam_results_core_1e73038/` (đã ignore Git).
- `results_mef/final/` & `scripts/mef_{official_runner,final_analysis}.py`: Kết quả đối chứng độc lập `MEF-Net` (2-seed `G0/G5`, từ commit `75cb99b` của Quang) trên cùng bộ Test `1e73038` (`G0 = 74.70%` vs `Mốc 2c = 87.64%`, khẳng định hướng thích nghi `ADCD-Net + BG-SRM`).
- `scripts/{build_benchmark_manifest,run_benchmark_infer,eval_metrics,summarize_benchmark,prepare_commercial_csv}.py` & `tests/test_zam_benchmark.py`: Pipeline build manifest, chuẩn hóa Commercial v2, inference (hỗ trợ `sat_guard` & resume guard), đánh giá (`top-0.1%`, `PR-AUC`, `size_bin`, clustered bootstrap CI) & tổng hợp benchmark.
- `scripts/poc_option_b.py`, `scripts/plot_moc0_curves.py`, `scripts/plot_moc1_curves.py` & `scripts/plot_moc2_ablation.py`: Script PoC & vẽ đồ thị Mốc 0/1/2.
- `scripts/run_moc2_srm.py` & `scripts/verify_bgsrm.py`: Pipeline huấn luyện Mốc 2 (`bgsrm` / `vanilla` ablation) & bộ kiểm thử vật lý/gradient/AMP.
- `src/cfg.py`, `src/ds.py`, `src/ds_hybrid.py`, `src/main.py`, `src/model/model.py`, `src/model/srm.py`, `src/loss/lovasz_loss.py`: Pipeline huấn luyện `ADCD-Net` & `ADCDNetWithBGSRM`.
