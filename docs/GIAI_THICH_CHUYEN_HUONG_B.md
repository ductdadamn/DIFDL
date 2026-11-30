# GIẢI THÍCH NHANH VỀ HƯỚNG ĐI CHÍNH THỨC CỦA NHÓM (HƯỚNG B — PHƯƠNG ÁN 3A+)

> **Tài liệu nội bộ cho cả 7 thành viên:** Viết, Quag, Zang, Kiều, Mỹ, Zam, Thiết  
> **Cập nhật:** 29/11/2026 *(Mốc 0 đã đạt `Val F1 = 0.6130`, đổi sang Server **`RTX 5060 Ti 16GB + 64GB RAM`** & vá lỗi `LovaszLoss`)*

---

## 1. Tóm tắt trong 1 phút (TL;DR)

* **Tên đề tài giữ nguyên 100%:** *"Document Image Forgery Detection and Localization: Benchmarking and Adapting SOTA Methods"*.
* **Thống nhất 100% miền Hóa đơn & Tài liệu (`Invoice / Receipt`):**
  * Tập trung duy nhất vào miền hóa đơn (đúng trọng tâm thầy dặn). Giữ nguyên quyết định loại bỏ `OSTF_test` khỏi tập Train/Test chính (ảnh cảnh tự nhiên/poster làm lệch nhánh nền giấy `PPE`).
* **Tin vui tiến độ (`29/11`):**
  * **Mốc 0 đã hoàn tất (`reproduce_adcd/`):** Zang train 20% `DocTamperV1` (`24.000` mẫu × `20` epochs) trên Server mới **`RTX 5060 Ti 16GB`**, `Mean Val Pixel-F1` tăng đều từ **`0.2649` $\rightarrow$ `0.6130`** (`TestingSet: 0.6586`, `FCD: 0.6208`, `SCD: 0.5877`)!
  * **Phát hiện 1 bug ngầm cực lớn của repo gốc `ADCD-Net`:** Hàm `LovaszLoss` trong code tác giả gọi nhầm `movedim(probas, 0, -1)` (đảo chiều Batch thay vì chiều Class), làm `loss_iou` kẹt ở `~0.70` suốt 20 epochs. Đã vá đúng thành `movedim(probas, 1, -1)` trong `src/loss/lovasz_loss.py` cho Mốc 1 & Mốc 2!
* **Câu chuyện chính (Phương án 3A+):**
  * **Tại sao dùng `ADCD-Net` làm trục chính?** Theo Bảng 1 **ICCV 2025**, `ADCD-Net` đang là **SOTA số 1 toàn cục (`0.588`)** và **SOTA số 1 trên hóa đơn `T-SROIE` (`0.623` > `CAT-Net` `0.609` > `FFDN` `0.533` > `DTD` `0.525` > `TruFor` `0.213`)**. Nhóm **không tự build model mới từ đầu** (tránh overfit trên 483 hóa đơn sạch).
  * **Mở rộng thành 5 Open-source Generators + Case Study Commercial AI (`GPT/Gemini`):** Tách bạch hành vi **Xóa (*Removal*) vs. Sửa (*Replacement*) vs. Chèn (*Insertion*)** và khảo sát **Miền dữ liệu huấn luyện gốc của Generator**.
  * **Cải tiến kỹ thuật (`BG-SRM`):** Tách rõ **Tần số thấp (`PPE`)** vs. **Tần số khối (`DCT`)** vs. **Tần số cao (`BG-SRM`)**, chứng minh **KHÔNG phải Edge Detection**!

---

## 2. Tại sao mở rộng Đa Generator & Phân chia 4 Tập Test như vậy?

Trước đây, `LaMa` (CNN) chỉ làm **Xóa chữ**, còn `AnyText` (Diffusion) chỉ làm **Sửa chữ**. Nếu mô hình bắt `LaMa` tốt hơn `AnyText`, thầy sẽ hỏi ngay: *"Do bắt CNN dễ hơn Diffusion, hay chỉ vì vết xóa trắng dễ nhìn hơn vết viết đè chữ?"*

1. **Giữ nguyên quy tắc chống rò rỉ dữ liệu theo ID của `findit2`:**
   * `T-SROIE_test` (`1.579` ảnh) khớp 100% ID `findit2`: **`998` Train / `255` Val / `326` Test**.
   * Ảnh sạch `findit2` (`483` Train / `159` Val / `183` Test) làm phôi sinh AI. Một tờ hóa đơn đã vào Train thì tuyệt đối không xuất hiện ở Val hay Test.
2. **Đủ bộ 5 Open-source Generators + 1 Commercial Case Study:**
   * **Nhóm Seen AI (Train 60% + Val + Test Set 1):**
     * **`T-SROIE` (`SRNet` GAN — chữ tài liệu/tổng hợp):** *Replacement* (`998` Train / `255` Val / `326` Test).
     * **`LaMa` (`FFC` CNN — `Places2` ảnh tự nhiên):** *Removal* (`~1.000` Train / `~200` Val / `200` Test).
     * **`SD-1.5 Inpainting` (Latent Diffusion — `LAION` ảnh tự nhiên):** *Removal* (`~500` Train / `~100` Val / `200` Test) $\rightarrow$ **ở tập Test chạy cùng đúng 200 mảnh & mask với `LaMa`** để so sánh công bằng 1-1 CNN vs. Diffusion; bắt buộc dilate mask 2–3px, prompt nền giấy trống và ghép biên mềm 3px với ảnh gốc! *(Kèm `5–10` mẫu thử dùng `SD-1.5` viết chữ mới để minh họa lời thầy: model train trên ảnh tự nhiên viết chữ hóa đơn sẽ méo!)*.
     * **Replay buffer `DocTamperV1` (40% Train):** giữ `~1.800` mẫu/epoch chống quên kiến thức tài liệu gốc.
   * **Nhóm Unseen Open-Source AI (Test Set 2 — 100% từ `findit2/test`, KHÔNG thấy khi Train):**
     * **`AnyText` (`AnyWord-3M`):** *Replacement & Insertion* (`~250` ảnh).
     * **`TextDiffuser` *(hoặc `TextDiffuser-2` / dự phòng `MOSTEL`)* (`MARIO-10M` OCR):** *Replacement* (`~150–200` ảnh).
     * Ghép biên mềm Gaussian 3px: $I_{\text{out}} = M \odot I_{\text{AI}} + (1 - M) \odot I_{\text{orig}}$.
   * **Nhóm Pristine & Stress (Test Set 3):** `183` ảnh sạch `findit2/test` (đo `Image FPR`) + bản nén **JPEG `QF = 70, 50`**.
   * **Nhóm Wild Case Study (Test Set 4 — góp ý tiền bối):** `~25–30` hóa đơn `findit2/test` sửa bằng **`ChatGPT (gpt-image-1)` / `Gemini` / `Canva`**.

---

## 3. Hai điểm kỹ thuật cốt lõi (Ai trong 7 người cũng phải trả lời được)

### 3.1. Giải thích Tần số Cao vs. Tần số Thấp & Tại sao `BG-SRM` KHÔNG PHẢI Edge Detection?
Khi thầy hỏi *"Lọc tần số cao vậy có phải Edge Detection không?"*, câu trả lời chuẩn gồm đúng 3 ý:
1. **Tần số thấp (`PPE` sẵn có):** Gom đặc trưng nền không chữ (`ocr_mask == 0`) ở tầng thu nhỏ để đo **màu giấy, độ sáng, bóng đổ vĩ mô**. Bắt tốt ghép ảnh thủ công, nhưng **bó tay trước AI**.
2. **Tần số cao (`BG-SRM` của nhóm):** Soi **hạt nhiễu vi mô của giấy in nhiệt & cảm biến**. Vùng AI vẽ/xóa bị rơi vào 2 lỗi: **quá mượt (*over-smoothing*)** hoặc **nhiễu lưới giải mã (*VAE/upsampling artifacts*)**.
3. **Vì sao KHÔNG bị biến thành Edge Detection (dò mép chữ `0 → 255`)?**
   * **Cơ chế 1 (`Truncation [-3, +3]`):** Cắt bão hòa biên độ lớn ở cạnh chữ, chỉ giữ dao động rất nhỏ của hạt giấy.
   * **Cơ chế 2 (`Background-Guided Normalization` qua `ocr_mask == 0`):** Đo độ lệch năng lượng nhiễu tần số cao của từng vùng **so với nền giấy không chữ thật của chính tờ hóa đơn đó**!

### 3.2. Cập nhật Hạ tầng Chạy Thực tế (`Server RTX 5060 Ti 16GB + 64GB RAM`)
* Nhóm đã chuyển sang Server riêng **`1 × RTX 5060 Ti (16GB VRAM, Blackwell sm_120) + 64GB RAM + 1TB SSD + Intel Core Ultra 7`**.
* **Cực kỳ thuận lợi:** Chạy trọn gói tất cả mọi thứ trên 1 server (kể cả **`AnyText` & `TextDiffuser`**, không cần Kaggle/Colab hay chia 2 GPU DDP). Với tốc độ đo thật từ Mốc 0 (`~5.2 mẫu/s`), mỗi lượt train Mốc 1 & Mốc 2 (`~4.300` mẫu/epoch) chỉ tốn **~4.5–5.5 tiếng**, dư sức chạy thêm **Ablation `Vanilla SRM` vs. `BG-SRM`**.
* **Lưu ý duy nhất:** Server `RTX 5060 Ti` chạy PyTorch **CUDA 12.8 (`cu128`)** — không cài đè `torch==2.3.0+cu121` của máy laptop RTX 4060.

---

## 4. Việc cần làm ngay của từng thành viên

* **Viết *(Leader / PM & Report Lead)*:** Đem biểu đồ `moc0_curves_report.png` báo cáo tiến độ GVHD `29/11` (kèm phát hiện bug `LovaszLoss`); điều phối 3 Squads; duy trì họp **20:30 VN (14:30 CET) Thứ 4 & CN**; chuẩn bị khung Báo cáo.
* **Thiết *(Squad 1 — Data Eng)*:**
  1. Chạy `split_tsroie_by_findit2.py` (`998 / 255 / 326`).
  2. Viết `gen_ai_findit2.py` sinh **`LaMa`** (`~1.400`) và **`SD-1.5 Inpainting`** (`~800` Removal + `5–10` mẫu thử viết chữ; lưu ý ở tập Test dùng đúng cùng 200 mảnh & mask với `LaMa`, dilate 2–3px + prompt nền giấy trống + ghép biên 3px); chuẩn bị mảnh `512×512` cho `AnyText` & `TextDiffuser`; tạo Stress Test `QF 70, 50`.
* **Mỹ *(Squad 1 — EDA, Visual QA & Slide Lead)*:**
  1. Vẽ biểu đồ EDA vào `docs/eda_figs/`.
  2. Sửa `~25–30` hóa đơn `findit2/test` bằng **`ChatGPT` / `Gemini` / `Canva`** làm Test Set 4; kiểm tra Visual QA đa Generator; cuối kỳ xuất hình 300 DPI (`PPE` vs `BG-SRM`, lỗi `SD-1.5`) & làm Slide Deck.
* **Quag *(Squad 2 — Architecture & DataLoader)*:**
  1. Viết `src/ds_hybrid.py` nạp 60% (`T-SROIE + LaMa + SD-1.5`) + 40% `DocTamperV1`, đặt `min_qf=65` từ Epoch 1.
  2. Nâng cấp **`BG-SRM`** (`Truncation [-3, +3]` + đối chiếu phương sai `ocr_mask == 0`) & `enable_grad_checkpointing` vào `src/model/model.py` *(không tự build model from scratch)*.
* **Zang *(Squad 2 — Server & Infra Lead)*:**
  1. *(Đã hoàn tất Mốc 0 `0.2649 → 0.6130`, nhớ backup checkpoint Epoch 17!)*
  2. Chạy `AnyText` (~250) + `TextDiffuser` (~150–200) & `src/seg_char.py` ngay trên Server `RTX 5060 Ti 16GB`; sau đó train **Mốc 1**, **Mốc 2a (`Vanilla SRM`)** và **Mốc 2b (`BG-SRM`)** (`workers=6..8`, `TMPDIR=/dev/shm`).
* **Zam *(Squad 3 — Benchmark & Eval Lead)*:**
  1. Hoàn thiện `scripts/eval_metrics.py` (Pixel-F1/IoU, Image AUC, Image FPR).
  2. Chạy Zero-shot (**TruFor, DTD, ADCD-Net gốc**) và chấm điểm Mốc 1, Mốc 2, Ablation trên đủ **4 tập Test** + Stress Test `QF 70/50`.
* **Kiều *(Squad 3 — Academic Advisor tại Pháp, Async)*:**
  1. Soạn note (<5 trang) giải thích rõ **Tần số cao vs. Tần số thấp (SRM ≠ Edge Detection)**, **Miền dữ liệu gốc của 5 Generator**, và chốt công thức Metrics Protocol cho Zam.
  2. Cuối kỳ viết **Error Analysis** (bao gồm case Commercial AI) và nháp Chương 2.

---

> **Chi tiết kỹ thuật & lộ trình 8 tuần:** [MASTER_PLAN.md](../MASTER_PLAN.md) | **Bảng theo dõi 32 đầu việc:** [TIEN_DO_CONG_VIEC.csv](../TIEN_DO_CONG_VIEC.csv)
