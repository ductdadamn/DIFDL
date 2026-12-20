# Document Image Forgery Detection and Localization: Benchmarking and Adapting SOTA Methods

Đồ án nhóm 7 thành viên ngành Khoa học Dữ liệu (Data Science) — Khung thời gian: **16/11/2026 – 12/01/2027**.  
**Trạng thái hiện tại (`20/12/2026` — `v1.0-freeze`):** Đã **hoàn tất toàn bộ huấn luyện (`Mốc 0`, `Mốc 1`, 4 bản `Mốc 2`), dữ liệu đa Generator (`difdl-synth-v2` + `commercial-test-v2`), đánh giá chính thức 8 mô hình trên đủ 4 tập Test (`1e73038`)**, và **đối chứng độc lập `MEF-Net` (`75cb99b`)**. Sẵn sàng gắn tag `v1.0-freeze` và chuyển sang giai đoạn hoàn thiện Báo cáo 5 chương, Slide Deck & Mock Defense (`21/12/2026 – 12/01/2027`).

**Định hướng chính thức (Hướng B — Phương án 3A+):** *Benchmarking & Adapting SOTA `ADCD-Net` (ICCV 2025) trên **100% miền Tài liệu & Hóa đơn** với tập dữ liệu **Đa Generator** (Seen: `T-SROIE` GAN, `LaMa` CNN Removal, `SD-1.5 Inpainting` Diffusion Removal; Unseen Test: `AnyText`, `TextDiffuser-2` và Case Study Commercial AI `ChatGPT/Gemini/Canva`) cùng nhánh tần số cao đối chiếu nền giấy **`BG-SRM + Saturation Guard [1.0, 254.5]`**.*

Tài liệu tham chiếu chính:
- [MASTER_PLAN.md](./MASTER_PLAN.md) — Kế hoạch tổng thể 8 tuần, Generator Zoo, lý thuyết tần số `BG-SRM`, bảng kết quả đầy đủ & dàn ý Báo cáo 5 chương.
- [TIEN_DO_CONG_VIEC.csv](./TIEN_DO_CONG_VIEC.csv) — Bảng theo dõi tiến độ 32 đầu việc của 7 thành viên (nhập trực tiếp vào Google Sheets / Excel).
- [AGENTS.md](./AGENTS.md) — Ngữ cảnh dự án & quy tắc kỹ thuật cô đọng.
- [results_benchmark/README.md](./results_benchmark/README.md) — Báo cáo đầy đủ benchmark chính thức 8 mô hình (`1e73038`), Val calibration, `size_bin`, Commercial v2 & Paired Bootstrap 95% CI.
- [results_mef/final/README.md](./results_mef/final/README.md) — Báo cáo đối chứng độc lập `MEF-Net` (2-seed `G0/G5`, commit `75cb99b`).
- [docs/DATA_SYNTH.md](./docs/DATA_SYNTH.md) & [docs/DATASET_RELEASE.md](./docs/DATASET_RELEASE.md) — Quy trình sinh & phát hành bộ dữ liệu `difdl-synth-v2` (SHA-256 verified).

---

## 1. Cấu trúc Thư mục Dự án

```text
group_def/
├── .gitignore                 # Chặn dữ liệu lớn, weights, .npy, .venv/, thư mục tham chiếu gốc
├── AGENTS.md                  # Ngữ cảnh & quy tắc làm việc
├── README.md
├── MASTER_PLAN.md             # Kế hoạch tổng thể & bảng kết quả chính thức (v1.0-freeze)
├── TIEN_DO_CONG_VIEC.csv      # Sheet theo dõi tiến độ 32 đầu việc (7 thành viên)
├── docs/                      # Tài liệu dữ liệu, phát hành, nhật ký Kaggle & bàn giao
│   ├── DATA_SYNTH.md
│   ├── DATASET_RELEASE.md
│   ├── TEAM_NOTES.md
│   ├── GIAI_THICH_CHUYEN_HUONG_B.md
│   ├── ISSUES_2026-11-27.md
│   └── KAGGLE_RUN_LOG.md
├── reproduce_adcd/            # Kết quả Mốc 0 (metrics_epoch.csv, run_config.json, moc0_curves_report.png)
├── results_moc1/              # Kết quả Mốc 1 (Data Adaptation 60/40 + vá LovaszLoss, moc1_curves_report.png)
├── results_moc2/              # Kết quả Mốc 2 (vanilla/, bgsrm/, satguard/, sat253/, moc2_ablation_report.png)
├── results_benchmark/         # Benchmark chính thức 8 mô hình (1e73038, 1.4 MB — KHÔNG chứa .npy/per_image.csv)
│   ├── comparison_table*.{md,csv}, per_model_val_calibrated_metrics.csv
│   ├── summary*.csv, paired_diffs*.csv, error_cases.csv, val_thresholds*.json
│   ├── infer_meta/ (24 JSON), eval_runs/ (4 JSON), manifests_meta/, SHA256SUMS_ZAM.txt
│   └── test_source_ids_198.txt, test_set_metadata_summary.csv
├── results_mef/final/         # Đối chứng độc lập MEF-Net 2-seed G0/G5 (75cb99b, 100 KB)
├── scripts/                   # Train Mốc 0/1/2, verify BG-SRM, sinh dữ liệu, benchmark & MEF analysis
│   ├── run_moc0_repro.py, run_moc1_finetune.py, run_moc2_srm.py, verify_bgsrm.py
│   ├── plot_moc0_curves.py, plot_moc1_curves.py, plot_moc2_ablation.py, poc_option_b.py
│   ├── build_benchmark_manifest.py, prepare_commercial_csv.py, run_benchmark_infer.py
│   ├── eval_metrics.py, summarize_benchmark.py, run_zam_pipeline.sh
│   ├── gen_{lama,sd15,anytext,textdiffuser}_findit2.py, prepare_tsroie.py, make_jpeg_stress.py, qa_synth.py
│   └── mef_official_runner.py, mef_final_analysis.py
├── tests/
│   └── test_zam_benchmark.py  # Regression tests cho manifest, OCR isolation, SatGuard, resume guard, CI
├── src/                       # Mã nguồn làm việc (bản copy sạch từ ADCD-Net để phát triển)
│   ├── cfg.py                 # Trỏ đường dẫn về doctamper_root/ và weights/
│   ├── ds.py                  # Đã vá BGR->RGB và fallback ocr_mask
│   ├── ds_hybrid.py           # DataLoader đa Generator 60/40 + multi_jpeg (min_qf=65 từ Ep 1)
│   ├── loss/lovasz_loss.py    # Đã vá movedim(probas, 1, -1) sửa lỗi chiều Class của repo gốc
│   ├── model/{model,srm}.py   # ADCDNetWithBGSRM (Truncation [-3,3], background ref, Saturation Guard)
│   └── main.py, seg_char.py
│
└── [Ignored cục bộ] weights/, findit2/, T-SROIE_test/, doctamper_root/, ADCD-Net/,
    commercial-test-v2/, difdl_all4test_ocr_*/, zam_benchmark_*/, zam_results_*/
```

---

## 2. Tóm tắt Kết quả Chính thức (`v1.0-freeze`)

### 2.1. Tiến trình Huấn luyện (`RTX 5060 Ti 16GB`, `seed=42`, `fp16 AMP`)

| Mốc | Mô hình / Thiết lập | Best Epoch | Receipt Mean Val F1 | Ghi chú chính |
| :--- | :--- | :---: | :---: | :--- |
| **Mốc 0** | Reproduce gốc (20% `DocTamperV1`, 20 ep) | Ep 17 | `0.6130` *(DT Val)* | `TestingSet 0.6586`, `FCD 0.6208`, `SCD 0.5877`; phát hiện bug `LovaszLoss` |
| **Mốc 1** | `ADCD-Net` + 60/40 + vá `LovaszLoss` | Ep 23 | `0.9241` *(IoU `0.8735`)* | `T-SROIE 0.8832`, `LaMa 0.9362`, `SD-1.5 0.9531`, `DocTamper 0.7694` |
| **Mốc 2a** | `Vanilla SRM` (`+993` params) | Ep 25 | `0.9249` | `DocTamper 0.7692` (ablation không đối chiếu nền giấy) |
| **Mốc 2b** | `BG-SRM v1` (`+1.425` params) | Ep 25 | **`0.9257`** *(IoU `0.8748`)* | `LaMa 0.9405`, `DocTamper 0.7738` |
| **Mốc 2c** | `BG-SRM + SatGuard [1.0, 254.5]` | Ep 21 | `0.9252` | `T-SROIE 0.8868` peak, `LaMa 0.9397`, `DocTamper 0.7690` |
| **Mốc 2d** | `BG-SRM + SatGuard [2.0, 253.0]` | Ep 25 | `0.9228` | `LaMa 0.9343` (cắt ngưỡng 253 hơi gắt), `DocTamper 0.7762` peak |

### 2.2. Benchmark Chính thức 8 Mô hình trên 4 Tập Test (`1e73038`, `top-0.1%`, `6.618` mẫu / `198` receipt nguồn)

*Localization & Stress báo tại `pixel_thr = 0.50` (`results_benchmark/comparison_table.md`); Detection báo tại ngưỡng $\tau_{\text{full}}$ hiệu chỉnh trên `159` trang sạch `findit2/val` ở `FPR ≤ 5%` (`results_benchmark/per_model_val_calibrated_metrics.csv`). Đối chứng độc lập `MEF-Net` (`75cb99b`, **dữ liệu train riêng 3.498 ảnh**, 2-seed avg) tách rõ phía dưới.*

| Mô hình | T-SROIE (326) | LaMa+SD (400) | AnyText (250) | TD-2 (249) | Comm v2 Local (15) | QF70 (S1P / Unseen) | QF50 (S1P / Unseen) | FPR-183 @ $\tau_{\text{full}}$ ↓ | All-4 Recall @ $\tau_{\text{full}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TruFor` (ZS) | 0.5170 | 0.4840 | 0.6841 | 0.6936 | 0.5394 | 0.0972 / 0.1857 | 0.0850 / 0.1835 | 0.0383 | 0.7594 |
| `DTD` (ZS) | 0.4946 | 0.3704 | 0.8136 | 0.7228 | 0.4914 | 0.0170 / 0.2875 | 0.0181 / 0.2535 | 0.0000* | 0.0000* |
| `ADCD-Net` (ZS) | 0.6196 | 0.1582 | 0.6374 | 0.4872 | 0.5379 | 0.0350 / 0.4172 | 0.0255 / 0.3804 | 0.0273 | 0.7187 |
| `Mốc 1` (Data Adapt) | 0.8736 | **0.9286** | 0.8662 | 0.8058 | 0.6363 | 0.8262 / 0.6979 | 0.7324 / 0.6143 | 0.0219 | 0.9729 |
| `Mốc 2a` (`Vanilla SRM`) | 0.8783 | 0.9272 | 0.8654 | 0.8106 | 0.6518 | 0.8248 / 0.6991 | 0.7340 / 0.6172 | 0.0219 | 0.9673 |
| `Mốc 2b` (`BG-SRM v1`) | 0.8780 | 0.9249 | 0.8683 | 0.8074 | 0.6565 | 0.8253 / 0.7039 | 0.7362 / 0.6213 | 0.0219 | 0.9689 |
| **`Mốc 2c`** (`SatGuard 1/254.5`) | **0.8798** | 0.9266 | **0.8705** | **0.8107** | **0.6573** | **0.8292 / 0.7118** | 0.7353 / **0.6254** | **0.0164** | 0.9729 |
| `Mốc 2d` (`SatGuard 2/253.0`) | 0.8735 | 0.9257 | 0.8649 | 0.7984 | 0.6417 | 0.8219 / 0.6985 | **0.7400** / 0.6154 | **0.0164** | **0.9753** |
| *`MEF-Net G0` (from scratch, train riêng)* | *0.8476* | *0.8979* | *0.6828* | *0.4695* | *0.2128* | *(mean 0.6433)* | *(mean 0.5816)* | *—†* | *—†* |

*\*`DTD` đạt `p95 = 1.0000` trên ảnh nguyên trang Val nên $\tau_{\text{full}}$ khóa về `1.0` (khi chấm ở $\tau_{\text{crop}} = 0.8349$, `DTD` đạt `All-4 Recall = 0.6996`, `Paired-Crop FPR = 0.0516`).*  
*†`MEF-Net G0` là đối chứng độc lập (2-seed avg, `Original Mean F1 = 74.70%` vs `Mốc 2c = 87.64%`, `Δ = −12.94 pp`, `95% CI [−15.18, −10.83]`); xem thêm `results_mef/final/calibration.csv` (`seed43` bão hòa điểm trên ảnh nguyên trang).*

**4 kết luận trọng tâm (khóa cho Báo cáo Chương 4–5):**
1. **Thích nghi miền (`Mốc 1`)** xóa bỏ điểm mù *Removal* của `ADCD-Net` gốc (`LaMa+SD1.5` F1: `0.1582 → 0.9286`; `QF50` Seen1P: `0.0255 → 0.7324`) và nâng vùng siêu nhỏ `< 0.2%` từ `~0.24 → ~0.59`.
2. **`BG-SRM v1` (`Mốc 2b`)** giảm mạnh báo động giả ở `thr = 0.50` có ý nghĩa thống kê (`FPR-183`: **`-0.1530`** vs `Mốc 1`, **`-0.1038`** vs `Vanilla SRM`, `95% CI < 0`), đồng thời tăng `QF50 ALL F1` (`+0.0040` vs `Mốc 1`, `+0.0034` vs `Vanilla`).
3. **`Mốc 2c (BG-SRM + SatGuard [1.0, 254.5])`** đứng **#1 tổng thể** (`T-SROIE 0.8798`, `AnyText 0.8705`, `TD-2 0.8107`, `Commercial v2 Local 0.6573`, `QF70 0.8292/0.7118`, `FPR-183 @ τ_full = 0.0164`), vượt `Mốc 2b` có ý nghĩa thống kê trên `Original ALL F1` (`+0.0021`), `QF70 ALL F1` (`+0.0039`), và `QF50 ALL AUC` (`+0.0048`).
4. **Giới hạn thực tế (`Commercial Full-page` & `MEF-Net`):** Khi AI thương mại vẽ lại toàn trang (`15+3` ca), cả 8 mô hình localization đều suy giảm (`AUC 0.20–0.64`) — dẫn sang hướng *Future Work* kết hợp phát hiện AI toàn trang & kiểm tra logic OCR. Đối chứng `MEF-Net` xác nhận hướng thích nghi `ADCD-Net + BG-SRM` vượt trội rõ rệt so với train từ đầu trên hóa đơn.

---

## 3. Thiết lập Môi trường & Lệnh Tái lập Chính thức

### 3.1. Hạ tầng & Thư viện
- **Server Chính (`RTX 5060 Ti 16GB`, Blackwell `sm_120`, `64GB RAM`, `1TB SSD`):** dùng **PyTorch CUDA 12.8 (`cu128`)** — *không cài đè `torch==2.3.0+cu121` của máy RTX 4060*.
- **Máy dev cá nhân (`3 × RTX 4060 8GB`, `1 × RTX 3050`):** `.venv` dùng `torch==2.3.0+cu121` + `enable_grad_checkpointing()`.
- Gói hệ thống `libjpeg-dev` (bắt buộc trước khi build `jpeg2dct==0.2.4`); các gói chính: `albumentations==2.0.8`, `efficientnet_pytorch==0.7.1`, `einops==0.8.2`, `opencv-python-headless`, `scipy`, `lmdb`, `tensorboard`, `scikit-learn` (tùy chọn; `eval_metrics.py` có fallback NumPy).

### 3.2. Các lệnh kiểm chứng & tái lập chính
```bash
# 1. PoC & kiểm thử đơn vị nhánh BG-SRM (không sửa weights gốc)
.venv/bin/python scripts/poc_option_b.py
.venv/bin/python scripts/verify_bgsrm.py

# 2. Huấn luyện Mốc 1 & Mốc 2 (trên Server RTX 5060 Ti 16GB)
python3 scripts/run_moc1_finetune.py
python3 scripts/run_moc2_srm.py --srm-mode bgsrm --srm-sat-guard --srm-sat-low 1.0 --srm-sat-high 254.5

# 3. Chuẩn hóa Commercial AI v2 & dựng manifest chính thức (đã vá pristine OCR)
python3 scripts/prepare_commercial_csv.py --commercial-root commercial-test-v2 --out commercial-test-v2/commercial_test_v2.csv
python3 scripts/build_benchmark_manifest.py --release-root <DATA_ROOT> --findit2-root findit2 \
  --ocr-root <OCR_ROOT> --commercial-csv commercial-test-v2/commercial_test_v2.csv --splits test --out <MANIFEST_CSV>

# 4. Inference & đánh giá chính thức (top-0.1%, Val threshold, 1000 bootstrap CIs & paired diffs)
python3 scripts/run_benchmark_infer.py --manifest <MANIFEST_CSV> --model-type bgsrm --ckpt <BEST_PTH> --out-dir <OUT_DIR>
python3 scripts/eval_metrics.py --manifest <MANIFEST_CSV> --pred moc2c_satguard_1_2545=<DIR_2C> --pred moc2b_bgsrm=<DIR_2B> \
  --aggregation topk --top-percent 0.1 --image-threshold <TAU_VAL> --bootstrap-ci 1000 \
  --compare-pair moc2c_satguard_1_2545:moc2b_bgsrm --out <EVAL_OUT>
```

---

## 4. Phân công Thực tế (3 Squads) & Quy ước Git

| Squad | Thành viên | Đóng góp chính (đến `20/12/2026`) |
| :--- | :--- | :--- |
| **Squad 1 (Data, QA & Slide)** | **Mỹ**, **Thiết** | **Mỹ** chủ trì sinh & phát hành `difdl-synth-v2` (LaMa, SD-1.5, AnyText, TextDiffuser-2, T-SROIE, JPEG QF70/50), Visual QA, hình 300 DPI (`PPE` vs `BG-SRM`) & Slide Deck. **Thiết** chủ trì bộ Test Set 4 `commercial-test-v2` (33 ca thật ChatGPT/Gemini/Canva) & rà soát trình bày báo cáo. |
| **Squad 2 (Model & Infra)** | **Viết** *(PM & Report Lead)*, **Quag**, **Zang** | **Viết** điều phối chung, tiếp quản `src/ds_hybrid.py`, thiết kế `BG-SRM` + `Saturation Guard`, tích hợp pipeline benchmark & chủ biên Báo cáo chính. **Zang** quản trị Server `RTX 5060 Ti 16GB`, trích `ocr_mask/` & hoàn tất train Mốc 0/1/2 (6 run). **Quag** thực hiện audit độc lập, chạy đối chứng `MEF-Net` (`75cb99b`) & viết nháp Ch.3. |
| **Squad 3 (Benchmark & Academic)** | **Zam**, **Kiều** *(Pháp – Async)* | **Zam** xây dựng pipeline eval chuẩn hóa, hoàn tất benchmark chính thức 8 mô hình trên đủ 4 tập Test (`1e73038`) & xuất `forensic_maps` cho Mỹ. **Kiều** chốt Metrics Protocol (`top-0.1%` + $\tau_{\text{full}} / \tau_{\text{crop}}$ Val), viết nháp Ch.2 & Error Analysis. |

### Quy ước Git
1. Không chỉnh sửa thư mục tham chiếu gốc (`ADCD-Net/`, `findit2/`, `doctamper_root/archive/`, `T-SROIE_test/`, `OSTF_test/`).
2. Không commit dữ liệu/weights/`.npy` (`per_image.csv` nặng, các file `.pth`, `.pkl`, `.npy` đã nằm trong `.gitignore`).
3. Đồng bộ VN–Pháp: gửi tài liệu cho **Kiều** trước **15:00 VN (9:00 CET)**; họp Sync cố định **20:30 VN (14:30 CET) Thứ 4 & Chủ nhật**.
