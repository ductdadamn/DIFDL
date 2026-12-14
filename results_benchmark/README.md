# Kết quả Benchmark 6 Mô hình (Test Set 1, 2, 3 — Đợt chạy `2026-12-12` của Zam)

Thư mục này lưu trữ bản tổng hợp nhẹ (loại bỏ 39.510 file `.npy` và `per_image.csv` nặng) từ đợt đánh giá thống nhất 6 mô hình trên bộ `difdl_all4test_ocr_20261209_betatest` (`6.585` dòng test / `198` receipt nguồn; kiểm tra toàn vẹn `13/13` checksum OK).

> [!WARNING]
> **KHÔNG trích dẫn số liệu `Commercial` trong `comparison_table.md` / `summary.csv` đợt này vào Báo cáo!**
> Trong `difdl_all4test_ocr_20261209_betatest`, 30 mẫu `commercial` hiện trỏ tới `data_synth/commercial/test/inputs/` là **30 crop sạch `512×512` chưa qua chỉnh sửa** (thư mục `raw/` bị rỗng), nhưng vẫn mang nhãn `label=1`. Do đó `Commercial F1 ≈ 0.001–0.047` và `Commercial AUC` bị nhiễu kích thước (`30 crop 512×512` vs `183 hóa đơn nguyên tờ`). Cần chờ Mỹ bổ sung 25–30 ảnh GPT/Gemini/Canva thật để chấm lại Test Set 4.

---

## 1. Bảng Kết quả Chính (Test Set 1: Seen AI, Test Set 2: Unseen AI, Test Set 3: Pristine & JPEG Stress)

*Nguồn: `comparison_table.md` & `summary.csv` (`pixel_threshold = 0.5`, `max_size = 512`, `native_jpeg` cho ảnh JPG / `reencode_qf100` cho PNG, OCR mask chuẩn từ manifest).*

| Mô hình | Seen: T-SROIE (326, F1) | Seen: LaMa / SD-1.5 (200/200, F1) | Unseen: AnyText (250, F1) | Unseen: TD-2 (249, F1) | **183 Ảnh Sạch (FPR ↓)** | **QF70 Seen1P / Unseen / TS-2P (F1)** | **QF50 Seen1P / Unseen / TS-2P (F1)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TruFor` (Zero-shot) | 0.5170 | 0.4434 / 0.5609 | 0.6840 | 0.6929 | 0.5847 | 0.0979 / 0.1880 / 0.3161 | 0.0862 / 0.1854 / 0.3137 |
| `DTD` (Zero-shot) | 0.4946 | 0.3813 / 0.3669 | 0.8094 | 0.7292 | 1.0000 | 0.0177 / 0.2910 / 0.3519 | 0.0172 / 0.2505 / 0.2971 |
| `ADCD-Net` (Zero-shot) | 0.6196 | 0.1628 / 0.1564 | 0.6383 | 0.4891 | 0.4044 | 0.0352 / 0.4188 / 0.5098 | 0.0269 / 0.3732 / 0.4938 |
| `Mốc 1` (Data Adapt 60/40) | 0.8736 | **0.9241 / 0.9341** | 0.8665 | 0.8063 | 0.5956 | **0.8277** / 0.6971 / 0.8467 | 0.7321 / 0.6142 / **0.8096** |
| `Mốc 2a` (Vanilla SRM) | **0.8783** | 0.9222 / **0.9341** | 0.8665 | **0.8092** | 0.6230 | 0.8253 / 0.6993 / 0.8442 | 0.7338 / 0.6174 / 0.8054 |
| **`Mốc 2b` (BG-SRM v1)** | 0.8780 | 0.9197 / 0.9320 | **0.8695** | 0.8071 | **0.3770** | 0.8257 / **0.7052 / 0.8504** | **0.7356 / 0.6229** / 0.8091 |

### Luận điểm nổi bật từ Ablation
1. **Thích nghi miền dữ liệu (`Mốc 1`):** Khắc phục hoàn toàn điểm mù *Removal* của `ADCD-Net` gốc (`LaMa+SD1.5` F1: `0.1596 → 0.9291`; QF50: `0.0269 → 0.7321`) và vượt trội mọi Zero-shot baseline trên Unseen AI.
2. **Tách biệt rõ giá trị của `BG-SRM` so với `Vanilla SRM`:**
   - Gắn bộ lọc cao tần không đối chiếu nền (`Vanilla SRM`) làm **tăng `FPR-183` lên `0.6230`** (`+2.74%` so với `Mốc 1` `0.5956`) vì phản ứng nhầm với hạt nhiễu giấy in nhiệt thật.
   - Cơ chế đối chiếu nền `ocr_mask == 0` (`BG-SRM v1`) **cắt giảm `FPR-183` xuống `0.3770`** (**`-21.86%`** so với `Mốc 1`, **`-24.60%`** so với `Vanilla SRM`, thấp hơn cả Zero-shot `ADCD-Net`), đồng thời giữ hạng **#1** trên Unseen `AnyText` (`0.8695`), `QF70 Unseen` (`0.7052`), `QF70 T-SROIE` (`0.8504`), `QF50 Seen1P` (`0.7356`), và `QF50 Unseen` (`0.6229`).

---

## 2. Thử nghiệm Rescoring `image_score` (`max` vs `top-k%` @ `thr=0.5`, chia sẻ cho Kiều chốt giao thức)

Ở lần chấm nháp trong `eval_run.json`, Zam dùng `aggregation=max`, `image_threshold=0.5`, khiến 1–2 pixel nhiễu trên crop sạch `512×512` làm `FPR` trên `paired_crop` lên tới `0.97–0.99` dù phân phối điểm tách biệt rất mạnh (`AUC = 0.96–0.98`). Chạy lại `eval_metrics.py` trên chính 39.510 file `.npy` đã lưu (không cần chạy lại GPU) cho kết quả:

| Mô hình | `agg=max`: FPR-183 / Crop(S/U) / AUC(S/U) | **`agg=top-0.1%`**: FPR-183 / Crop(S/U) / AUC(S/U) | `agg=top-0.5%`: FPR-183 / Crop(S/U) / AUC(S/U) | `agg=top-1.0%`: FPR-183 / AUC(S/U) |
| :--- | :---: | :---: | :---: | :---: |
| `TruFor` | 0.5847 / 0.965–0.964 / 0.7132–0.8597 | 0.4481 / 0.920–0.896 / 0.7256–0.8532 | 0.2459 / 0.815–0.748 / 0.7213–0.8480 | 0.1038 / 0.7201–0.8242 |
| `DTD` | 1.0000 / 0.410–0.384 / 0.7778–0.9768 | 1.0000 / 0.320–0.276 / 0.7780–0.9779 | 0.9945 / 0.135–0.144 / 0.7689–0.9743 | 0.9945 / 0.7597–0.9694 |
| `ADCD-Net` | 0.4044 / 0.935–0.916 / 0.6079–0.8431 | 0.2896 / 0.865–0.840 / 0.6101–0.8577 | 0.1639 / 0.665–0.644 / 0.6247–0.8662 | 0.0929 / 0.6176–0.8580 |
| `Mốc 1` | 0.5956 / 0.995–0.976 / 0.9801–0.9656 | 0.4372 / 0.975–0.936 / **0.9849–0.9754** | 0.3169 / 0.925–0.864 / 0.9569–0.9576 | 0.2623 / 0.9008–0.9206 |
| `Mốc 2a` (Vanilla) | 0.6230 / 0.980–0.964 / 0.9740–0.9548 | 0.3880 / 0.960–0.900 / 0.9819–0.9736 | 0.2623 / 0.910–0.828 / 0.9540–0.9561 | 0.2077 / 0.8968–0.9184 |
| **`Mốc 2b` (BG-SRM)** | **0.3770** / 1.000–0.984 / 0.9758–0.9547 | **0.2842** / 0.995–0.944 / 0.9832–0.9712 | **0.1967** / 0.935–0.868 / 0.9584–0.9555 | **0.1311** / 0.8997–0.9164 |

> [!TIP]
> `top-0.1%` (~262 pixel cao nhất trên ảnh `512×512`) vừa tăng **AUC cả Seen & Unseen lên đỉnh (`0.9832 / 0.9712`)**, vừa giữ được dấu vết chữ sửa diện tích nhỏ (khác `top-1.0%` làm loãng chữ nhỏ khiến AUC tụt xuống `~0.90`), đồng thời `BG-SRM` giảm `FPR-183` còn **`0.2842`** (`@ thr=0.5`) — cần hiệu chỉnh thêm `image_threshold` trên **tập Val** (không hiệu chỉnh trên Test) sau khi Kiều chốt giao thức.

---

## 3. Việc còn lại trước `Code Freeze 20/12`
1. **Zang / Zam:** Chạy bổ sung inference cho **`Mốc 2c (SatGuard 1.0/254.5)`** và **`Mốc 2d (SatGuard 2.0/253.0)`** bằng `scripts/run_benchmark_infer.py` (đã vá đọc cờ `srm_sat_guard/srm_sat_low/srm_sat_high` từ checkpoint) + xuất `forensic_maps` (`--export-forensic-maps`) cho Mỹ.
2. **Mỹ:** Hoàn tất 25–30 ảnh **Commercial AI thật** (GPT/Gemini/Canva) cho Test Set 4 + vẽ bộ hình 300 DPI `PPE` vs `BG-SRM`. *(Đã hoàn tất tại `commercial-test-v2/` với `33` ca thật; đã có `scripts/prepare_commercial_csv.py`)*.
3. **Kiều:** Chốt giao thức `aggregation` (`top-0.1%` vs `max`) + ngưỡng chọn trên tập Val để chạy lại `eval_metrics.py` trên kho `.npy` đã lưu (báo `image_recall` kèm `image_fpr`).

---

## 4. Bản vá Benchmark & Gói Metadata Chống Leakage (`14/12/2026`, sau kiểm tra góp ý của Quang)
1. **Lỗi OCR mask trên `paired_crop` đã vá trong `scripts/build_benchmark_manifest.py`:**
   - Trong đợt chạy `12/12`, `_resolve_ocr()` chỉ trỏ vào `ocr_mask/.../images/`, làm `2.697` dòng `ctrl_*` (`paired_crop`) nhận nhầm OCR mask của ảnh giả thay vì `ocr_mask/.../pristine/` (đã có sẵn trên đĩa và lệch `1.6%–2.9%` so với ảnh giả).
   - **Phạm vi ảnh hưởng:** Chỉ ảnh hưởng **`paired_crop` FPR & Image-level AUC** của `ADCD-Net / Mốc 1 / Mốc 2a / Mốc 2b` (chữ thật trên ảnh LaMa/SD-1.5 sạch bị đánh dấu là nền giấy `ocr_mask==0`). **KHÔNG ảnh hưởng** Pixel-F1 / IoU trên ảnh giả, **`FPR-183`**, hay `TruFor / DTD`.
   - **Khắc phục:** Đã sửa `build_benchmark_manifest.py` để resolve đúng `pristine/` OCR, thêm `image_recall` + `--bootstrap-ci` (clustered theo `source_id`) vào `scripts/eval_metrics.py`, và thêm `--resume` metadata guard vào `scripts/run_benchmark_infer.py`. Zang/Zam chỉ cần chạy lại inference cho `1.347` `paired_crop` sạch vào thư mục mới (~2–3 phút/model).
2. **Metadata tập Test dùng chung (cung cấp cho Quang / `MEF-Net` để đảm bảo Zero Leakage & công bằng):**
   - `results_benchmark/test_source_ids_198.txt`: Danh sách toàn bộ `198` `source_id` tập Test (`183` sạch `findit2/test` + `15` hóa đơn giả thuộc `findit2/test` trong `T-SROIE test`) — **bắt buộc loại trừ 100%** khỏi mọi tập Train/Val tự dựng.
   - `results_benchmark/test_set_metadata_summary.csv`: Tọa độ `crop_xyxy`, kích thước hóa đơn gốc (`orig_width × orig_height`), số pixel và tỉ lệ diện tích vùng giả (`mask_pixels`, `mask_area_pct`) của toàn bộ `1.255` mẫu giả gốc thuộc Test Set 1, 2 và 4.
