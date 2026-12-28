# DIFDL — Tóm tắt Context & Công việc của Zang (Mobile Quick Reference)

*Cập nhật: `22/12/2026` | Nhánh Git: `Zang` | Vai trò: **Infra & Training Lead (Squad 2)***

---

## 1. Tổng quan Dự án & Mốc Thời gian
- **Đề tài:** *Document Image Forgery Detection and Localization: Benchmarking and Adapting SOTA Methods* (nhóm 7 sinh viên: **Viết** [Leader/PM], **Quag**, **Zang**, **Zam**, **Kiều** [Pháp, CET = VN-6h], **Mỹ**, **Thiết**).
- **Hướng đi đã chốt (Phương án 3A+):** 100% miền **Tài liệu & Hóa đơn**, thích nghi hóa `ADCD-Net` (ICCV 2025 SOTA trên `T-SROIE`: `0.623`) bằng tập **Đa Generator 60/40** + cải tiến nhánh tần số cao **`BG-SRM`** (*Background-Guided Truncated SRM* đối chiếu nền giấy `ocr_mask == 0`).
- **Hạn chót phía trước:**
  - `24/12/2026`: Nộp bản nháp kỹ thuật Chương 2 (Kiều), Chương 3 (Quag/Thiết/Zang) cho Viết.
  - `27/12/2026`: Viết ghép bản nháp 5 chương gửi GVHD duyệt.
  - `03/01/2027`: Mỹ hoàn tất Slide Deck (~18–22 slides).
  - `04–11/01/2027`: 2 buổi Mock Defense (`20:00 VN = 14:00 CET`).
  - `12/01/2027`: **Nộp Báo cáo & Mã nguồn chính thức (`v1.0-freeze`)**.

---

## 2. Bốn Đóng góp Chính của Zang (Đã Hoàn thành)

### A. Hạ tầng Server RTX 5060 Ti 16GB & MLOps (Mục `#3`, `#32`)
- Dựng môi trường Conda `difdl` cho GPU Blackwell `sm_120` (**`PyTorch 2.8.0+cu128`**, cấm tuyệt đối `pip`).
- Tối ưu huấn luyện: `AMP fp16` + `enable_grad_checkpointing()` + `bs=8 × accum=4` (`eff_bs=32`, `drop_last=True`) + `TMPDIR=/dev/shm` $\rightarrow$ giữ peak VRAM chỉ **`6.66–6.67 GB / 16 GB`**, tốc độ ~`6.3–6.5h / 25 epochs`.
- Xây dựng bộ vận hành chung với Quag: `docs/SERVER_RULES.md`, `scripts/server_guard.sh` (khóa thư mục, khung `00:00–18:00`, cấm `pip`), và hàng chờ GPU FIFO `scripts/gpu_queue.py` (chống chạy đè OOM).

### B. Sinh Dữ liệu Đa Generator, Stress JPEG & OCR Mask (Mục `#8`)
- **Phân công rõ ràng:** Thiết viết script sinh & nén; Mỹ làm Visual QA & bộ **Test Set 4 Commercial AI thật**; **Zang trực tiếp chạy toàn bộ batch nặng trên Server 5060 Ti**:
  - **Seen AI:** `LaMa` (`1000/200/200`), `SD-1.5 Removal` (`500/100/200`, ghép biên 3px).
  - **Unseen AI (Test Set 2 — cấm dùng lúc Train):** `AnyText` (`250`: 175 rep + 75 ins) & `TextDiffuser-2` (`249` paired).
  - **Stress Test (Test Set 3):** `4.248` ảnh `.jpg` nén thật `QF=70, 50` + `183` hóa đơn sạch `findit2/test`.
  - **OCR Masks:** `9.608` mask `.png` không nén (`PP-OCRv5_server_det`, `src/seg_char.py`) phục vụ nền giấy `ocr_mask == 0`.
  - **Test Set 4 Commercial AI:** Lúc gấp tiến độ đã dựng trước luồng dự phòng (`gen_commercial_test4.py`, `build_all_4_testsets.sh`) để không nghẽn benchmark của Zam; ngày `13/12` khi Mỹ xong bộ **`commercial-test-v2` thật (`63` ảnh: 15 local + 15 fullpage + 3 passthrough + đối chứng)**, đã thay sạch vào `data_synth/`, trích lại OCR mask và chạy đánh giá xong.
- **Chống rò rỉ tuyệt đối (Zero Data Leakage):** Chia tách 100% theo mã hóa đơn gốc `findit2` (`505 train / 168 val / 198 test`, giao nhau = `0`).

### C. Huấn luyện đủ 3 Mốc Thực nghiệm (6 đợt train chính — Mục `#17`, `#19`, `#20`)
- **Mốc 0 (Reproduction 20% `DocTamperV1`, 20 epochs):**
  - `Mean Val F1`: **`0.2649` (Ep 1) $\rightarrow$ `0.6130` (Ep 17)** (`TestingSet 0.6586`, `FCD 0.6208`, `SCD 0.5877`); `loss_rec -71.3%`, `loss_norm -95.1%`.
  - **Phát hiện bug ngầm repo gốc:** `loss_iou` (`LovaszLoss`) đứng im `~0.70` suốt 20 epoch do tác giả copy nhầm từ `pytorch-toolbelt`/`smp`: `torch.movedim(probas, 0, -1)` (đẩy nhầm chiều Batch `B` thành `[C, H, W, B]`). Sau khi vá thành `torch.movedim(probas, 1, -1)` (`[B, H, W, C]`), **`loss_iou` giảm mượt `0.300 → 0.190`** ở Mốc 1 & 2.
- **Mốc 1 & Mốc 2 (5 biến thể cùng 100% dữ liệu 60/40, `seed=42`, `25 epochs`, `min_qf=65`, Ep 0 khớp từng bit `0.3327`):**

| Phiên bản | Params thêm | Best Ep | T-SROIE F1 | LaMa F1 | SD-1.5 F1 | **Receipt Mean F1 (IoU)** | **DocTamper Retention** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ADCD-Net` Zero-shot (Ep 0) | `0` | `0` | `0.6572` | `0.1903` | `0.1504` | `0.3327` (`0.2784`) | `0.7800` |
| **Mốc 1** (60/40 + vá Lovasz) | `0` | `23` | `0.8832` | `0.9362` | **`0.9531`** | `0.9241` (`0.8735`) | `0.7694` |
| **Mốc 2a** (`+ Vanilla SRM`) | `+993` | `25` | `0.8858` | `0.9383` | `0.9507` | `0.9249` (`0.8735`) | `0.7692` |
| **Mốc 2b (`+ BG-SRM v1`)** | `+1.425` | `25` | `0.8846` | **`0.9405`** | `0.9520` | **`0.9257`** (**`0.8748`**) | `0.7738` |
| **Mốc 2c** (`SatGuard 1.0/254.5`) | `+1.425` | `21` | **`0.8868`** | `0.9397` | `0.9492` | `0.9252` (`0.8744`) | `0.7690` |
| **Mốc 2d** (`SatGuard 2.0/253.0`) | `+1.425` | `25` | `0.8856` | `0.9343` | `0.9484` | `0.9228` (`0.8715`) | **`0.7762`** |

- **Kết quả Test Set 1–2–3 nổi bật (`results_benchmark/`):**

| Mô hình | Seen: `LaMa+SD` (F1) | Unseen: `AnyText` (F1) | **183 Ảnh sạch (`FPR ↓`)** | Stress `QF50` Seen / Unseen (F1) |
| :--- | :---: | :---: | :---: | :---: |
| `ADCD-Net` gốc (Zero-shot) | `0.1596` | `0.6383` | `0.4044` | `0.0269` / `0.3732` |
| **Mốc 1** (60/40) | **`0.9291`** | `0.8665` | `0.5956` | `0.7321` / `0.6142` |
| **Mốc 2a** (`+ Vanilla SRM`) | `0.9281` | `0.8665` | `0.6230` *(tăng xấu hơn)* | `0.7338` / `0.6174` |
| **Mốc 2b (`+ BG-SRM v1`)** | `0.9258` | **`0.8695`** | **`0.3770`** *(`0.2842` @ top-0.1%)* | **`0.7356` / `0.6229`** |

### D. Pipeline Chốt `Code Freeze` (`14/12`, job `0018` `exit=0`)
- Viết & chạy trọn gói `scripts/run_server_zang_freeze.sh` (kèm `calibrate_val_thresholds.py`, `export_forensic_bundle.py`, vá tách riêng `commercial_local` / `commercial_fullpage` / `commercial_passthrough` không trộn `FPR-183` trong `eval_metrics.py` & `summarize_benchmark.py`, pass 4/4 `tests/test_freeze_pipeline.py`).
- Đã hoàn thành & đóng gói sẵn 3 gói trong `results_freeze_zang/handoff/` trên server:
  1. `handoff_to_my_forensic_300dpi.zip` (hình 300 DPI `PPE vs BG-SRM` gửi **Mỹ**).
  2. `handoff_to_zam_moc2cd_test4_val.tar.gz` (kho `.npy` Mốc 2c/2d + Test Set 4 + Val gửi **Zam**).
  3. `handoff_light_reports/` (bảng CSV/MD/JSON nhẹ gửi **Viết & Kiều**).

---

## 3. Năm Câu hỏi Phản biện "Tủ" (Học thuộc trước khi Bảo vệ)
1. **Tại sao không train from scratch mà phải fine-tune `ADCD-Net` kèm 40% `DocTamperV1`?**
   $\rightarrow$ Tập hóa đơn sạch train chỉ có `483` tờ (train từ đầu chắc chắn overfit). Fine-tune kèm 40% Replay Buffer giúp tận dụng tri thức từ 120k tài liệu và giữ `DocTamper Retention = 0.7738` (gần bằng `0.7800` gốc) trong khi tăng Receipt Val F1 `0.3327 → 0.9257`.
2. **Chứng minh `BG-SRM` không phải Edge Detection?**
   $\rightarrow$ Nhờ 2 lớp chặn: (1) *Truncation* `[-3, +3]` cắt bão hòa mép chữ đen-trắng (`0 → 255`); (2) chuẩn hóa *log-ratio* độ lệch phương sai cục bộ theo nền giấy thật `ocr_mask == 0` (trừ viền chữ 2px). Thực nghiệm chứng minh: `Vanilla SRM` làm `FPR-183` tăng xấu lên `62.3%`, còn `BG-SRM` kéo mạnh xuống **`37.7%`** (`-24.6%`).
3. **Val F1 giữa Mốc 1 (`92.4%`) và `BG-SRM` (`92.6%`) gần nhau — cải tiến có ý nghĩa gì?**
   $\rightarrow$ Val F1 chỉ đo trên ảnh giả, chưa đo ảnh sạch và ngoài miền. Trên tập Test độc lập, `BG-SRM` giảm báo giả 183 ảnh sạch tới `-21.9%` so với Mốc 1 và dẫn đầu Unseen `AnyText` + `QF70/50 Unseen`.
4. **Vì sao ép `min_qf = 65` ngay từ Epoch 1?**
   $\rightarrow$ Ngăn mô hình học "đường tắt định dạng" (PNG = LaMa/SD-1.5 vs JPG = T-SROIE) và rèn độ bền nén từ đầu (`QF50 Seen1P` đạt `73.6%` vs `2.7%` bản gốc).
5. **Vì sao lỗi `LovaszLoss` trong repo gốc không gây crash?**
   $\rightarrow$ Lỗi copy từ `pytorch-toolbelt`/`smp` (`movedim(0, -1)` thay vì `movedim(1, -1)`). Tổng phần tử vẫn chia hết cho `C` nên `.view(-1, C)` không báo lỗi, và 5 hàm loss còn lại vẫn kéo mô hình hội tụ nên chỉ phát hiện được khi soi riêng từng đường loss ở Mốc 0.

---

## 4. Việc Còn lại của Zang Trước `12/01/2027`
1. **Bàn giao 3 gói từ job `0018`** (tải từ server về máy local $\rightarrow$ gửi Mỹ, Zam, và push `handoff_light_reports/` lên Git cho Viết/Kiều).
2. **Đóng mục `#32`:** Backup toàn bộ checkpoint `best.pth` (`Mốc 0 Ep17`, `Mốc 1 Ep23`, `Mốc 2a/2b/2c/2d`) + `tb_log` ra Google Drive; xuất `conda env export > env_server_5060ti_cu128.yml`.
3. **Viết Báo cáo (hạn `24–27/12`):** Soạn phần *Thiết lập Thực nghiệm, Tối ưu Hạ tầng & Quy trình 3 Mốc* cho Chương 3–4 + mục `Reproducibility` trong `README.md`.
4. **Review & Bảo vệ (`27/12 – 12/01`):** Soát khớp số liệu Báo cáo/Slide của Viết & Mỹ; nhận thuyết trình phần *Thực nghiệm 3 Mốc & Tối ưu Hạ tầng* trong 2 buổi Mock Defense.

---

## 5. Cheat Sheet Lệnh Nhanh

```bash
# Kiểm tra hàng chờ & GPU trên server (~/workspaces/difdl_ds/DIFDL)
python3 scripts/gpu_queue.py status
python3 scripts/gpu_queue.py logs <JOB_ID> --tail 40

# Tải 3 gói bàn giao job 0018 về máy cá nhân (chạy trên máy local)
mkdir -p ~/Downloads/freeze_handoff_20261214
rsync -avzP pc@100.71.157.80:~/workspaces/difdl_ds/DIFDL/results_freeze_zang/handoff/ \
  ~/Downloads/freeze_handoff_20261214/

# Rescore thuần CPU sau khi Kiều chốt ngưỡng Val (chạy trên server)
AGG=topk TOP_PERCENT=0.1 IMAGE_THR_JSON=results_freeze_zang/val/calibration/val_thresholds_topk_0p1.json \
  THR_CRITERION=fpr_05 bash scripts/run_server_zang_freeze.sh --step rescore
```
