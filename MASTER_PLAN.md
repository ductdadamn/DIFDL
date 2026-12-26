# KẾ HOẠCH TỔNG THỂ — ĐỒ ÁN NHÓM DATA SCIENCE (HƯỚNG B: AI-ASSISTED DOCUMENT FORENSICS)

**Đề tài:** *Document Image Forgery Detection and Localization: Benchmarking and Adapting SOTA Methods*  
**Đối tượng thực hiện:** Nhóm 7 sinh viên năm cuối ngành Khoa học Dữ liệu (Data Science)  
**Thời gian thực hiện:** 8 tuần (`16/11/2026` – `12/01/2027`)  
**Trạng thái hiện tại (`20/12/2026` — `v1.0-freeze`):** Đã **hoàn tất toàn bộ giai đoạn thực nghiệm** gồm: **Mốc 0** (`Mean Val F1 = 0.6130`), **Mốc 1** (`0.9241`), **4 run Mốc 2** (`BG-SRM v1 = 0.9257`, `SatGuard [1.0, 254.5] = 0.9252`), **Benchmark chính thức 8 mô hình trên đủ 4 tập Test (`1e73038`, `results_benchmark/`)** và **đối chứng độc lập `MEF-Net` (`75cb99b`, `results_mef/final/`)**. Đang chuyển sang giai đoạn hoàn thiện Báo cáo 5 chương, Slide Deck & Mock Defense (`21/12/2026 – 12/01/2027`).  
**Triết lý thực hiện:** **100% miền Tài liệu & Hóa đơn (Document/Receipt) – Chống rò rỉ dữ liệu tuyệt đối – Lý giải xử lý tín hiệu chặt chẽ – Tránh ôm đồm mô hình từ đầu.** Giữ loại bỏ `OSTF_test` (ảnh cảnh tự nhiên/poster) khỏi Train & Test chính để bảo vệ nhánh nền giấy `PPE`.

---

## I. Câu chuyện Bảo vệ 15 Phút & Định vị Học thuật

Toàn bộ đồ án xoay quanh mạch kể chuyện nhất quán trên **đúng 1 miền Tài liệu & Hóa đơn**, làm rõ 3 đóng góp chính:

1. **Bước 1 — Bắt bệnh SOTA trên Hóa đơn Đa nguồn AI (Benchmark & Empirical Diagnosis):**
   - **Định vị SOTA chuẩn xác:** Theo Bảng 1 bài báo gốc **ICCV 2025** ([ADCD-Net/fig/docpro.png](./ADCD-Net/fig/docpro.png)), `ADCD-Net` đang giữ **Top 1 toàn cục (`Avg. All = 0.588`)**, **Top 1 liên miền (`Avg. C = 0.450`)**, và **Top 1 trên bộ hóa đơn `T-SROIE` (`0.623` > `CAT-Net` `0.609` > `FFDN` `0.533` > `DTD` `0.525` > `TruFor` `0.213`)** *(chỉ đứng sau `FFDN` ở In-Domain `DocTamper`: `0.771` vs. `0.813`)*. Khác với nhánh kiểm tra logic OCR/toán học trên `FindItAgain!` (dễ bị qua mặt nếu kẻ gian sửa khớp cả đơn giá lẫn tổng tiền), hướng **Visual/Frequency Forensics** của nhóm phát hiện gian lận trực tiếp ở mức pixel.
   - **Khoảng trống thực tế:** Bản thân `ADCD-Net` gốc mới chỉ được train trên tài liệu tổng quát (`DocTamperV1`) rồi đem sang hóa đơn chạy Zero-shot, chưa được thích nghi hóa cho **kết cấu giấy in nhiệt & phông chữ nhỏ của hóa đơn** và **các thế hệ Diffusion / Inpainting hiện đại** (`SD-1.5 Inpainting`, `AnyText`, `TextDiffuser`, công cụ thương mại `ChatGPT/Gemini`), cũng như suy giảm khi ảnh qua nén mạng xã hội (`QF 70, 50`).
2. **Bước 2 — Thích nghi hóa Dữ liệu Đa Generator, Tách Biến Nhiễu & Vá 4 Lỗi Gốc (Mốc An Toàn 1 — Data Adaptation):**
   - **Zero Data Leakage tuyệt đối:** Mọi hóa đơn chia rạch ròi theo ID gốc của `findit2/{train,val,test}.txt` (1 hóa đơn không bao giờ nằm ở cả Train và Test).
   - **Loại bỏ biến nhiễu Xóa vs. Sửa & Khảo sát Miền huấn luyện của Generator (theo góp ý GVHD `25/11`):**
     - Không để tình trạng CNN chỉ làm *Xóa* (`LaMa`) còn Diffusion chỉ làm *Sửa* (`AnyText`). Nhóm bổ sung **`SD-1.5 Inpainting`** làm nhiệm vụ *Removal* tương đương `LaMa` ngay lúc Train/Test, và bổ sung **`TextDiffuser`** (miền tài liệu/OCR `MARIO-10M`) song hành với **`AnyText`** (đa miền `AnyWord-3M`) ở tập *Unseen Test*.
     - Chuẩn hóa đủ **3 hành vi gian lận hóa đơn**: *Removal* (xóa dòng/chiết khấu), *Replacement* (sửa số tiền/ngày tháng), *Insertion* (chèn dòng khống vào vùng trống).
     - Bổ sung **Test Set 4 — Commercial AI Wild Case Study (`~25–30` ảnh)** từ `ChatGPT (gpt-image-1)` / `Gemini Image Editing` / `Canva` để kiểm chứng tính thực chiến và giới hạn của mô hình open-source trước công cụ thương mại.
   - **Vá 4 lỗi ngầm của repo gốc `ADCD-Net`:**
     1. `BGR → RGB` trong `GeneralValDs` ([src/ds.py](./src/ds.py)).
     2. Fallback `ocr_mask` khi thiếu `.pkl` của `DocTamperOCR` ([src/ds.py](./src/ds.py)).
     3. Bỏ `init_S = 0` để nén JPEG `min_qf = 65` ngay từ Epoch 1 khi Fine-tune + bật `enable_grad_checkpointing`.
     4. **Bug `torch.movedim(probas, 0, -1)` trong `LovaszLoss`** ([src/loss/lovasz_loss.py](./src/loss/lovasz_loss.py#L172)): code gốc chuyển sai chiều Batch (`0`) thay vì chiều Class (`1`), khiến `loss_iou` bị kẹt quanh `~0.70–0.73` suốt 20 epochs Mốc 0 kể cả khi dự đoán đúng 100%; đã vá thành `movedim(probas, 1, -1)` để áp dụng đồng nhất cho Mốc 1 & Mốc 2.
3. **Bước 3 — Thích nghi hóa Kiến trúc Nhẹ `BG-SRM` & Lý giải Tần số Cao vs. Tần số Thấp (Mốc Nâng Cao 2 — Điểm nhấn):**
   - **Quyết định trọng tâm:** **KHÔNG tự build/train model mới từ con số 0** trên 483 hóa đơn sạch (sẽ overfit nặng và kém xa SOTA pretrained 120k ảnh). Thay vào đó, nhóm nâng cấp `ADCD-Net` bằng nhánh **Background-Guided Truncated SRM (`BG-SRM`)** song song với nhánh tần số thấp `PPE`.
   - **Giải đáp dứt điểm câu hỏi "Edge Detection?" của GVHD:** Nhánh `BG-SRM` dùng 3 bộ lọc thông cao `SRM 5×5` cố định kết hợp **(i) cắt ngưỡng biên độ `[-3, +3]`** để triệt tiêu mép chữ đen–trắng (`0 → 255`), và **(ii) đối chiếu phương sai nhiễu tần số cao với nền giấy chuẩn (`ocr_mask == 0`)** để bắt vùng *quá mượt (over-smoothing)* hoặc *nhiễu lưới giải mã (VAE/upsampling artifacts)*, giữ nguyên `ADCDNet.pth` và 6 hàm loss gốc.

### Các mốc thời gian cứng (Hard Deadlines)
| Mốc thời gian | Sự kiện | Tiêu chí hoàn thành |
| :--- | :--- | :--- |
| **29/11/2026** | **Báo cáo tiến độ 1 *(ĐÃ HOÀN TẤT)*** | **Mốc 0 hoàn tất** (`Mean Val F1: 0.2649 → 0.6130`), xong biểu đồ [moc0_curves_report.png](./reproduce_adcd/moc0_curves_report.png), nhận Server **`RTX 5060 Ti 16GB`**, phát hành `difdl-synth-v2` (`30/11`). |
| **06/12/2026** | **Mốc An Toàn 1 *(ĐÃ HOÀN TẤT `02/12`)*** | Xong Fine-tune `ADCD-Net` nguyên bản (+ vá `LovaszLoss`) trên tập 60/40 (`Ep 23: Receipt Mean Val F1 = 0.9241`, lưu tại [results_moc1/](./results_moc1/)). |
| **13/12/2026** | **Mốc Nâng Cao 2 & Ablation *(ĐÃ HOÀN TẤT `16/12`)*** | Xong train 4 bản `Mốc 2` ([results_moc2/](./results_moc2/)) & benchmark chính thức **8 mô hình đủ 4 tập Test** (`1e73038`, [results_benchmark/](./results_benchmark/)). |
| **20/12/2026** | **Code & Experiment Freeze *(ĐÃ ĐẠT `v1.0-freeze`)*** | Đã tích hợp đối chứng `MEF-Net` (`75cb99b`, [results_mef/final/](./results_mef/final/)), đồng bộ toàn bộ docs, sẵn sàng gắn tag `v1.0-freeze`. |
| **21/12/2026 – 11/01/2027** | **Báo cáo, Slide & Mock Defense** | Hoàn tất Báo cáo 5 chương, duyệt GVHD, hoàn tất Slide Deck và 2 buổi bảo vệ thử cả 7 người. |
| **12/01/2027** | **Nộp báo cáo chính thức** | Nộp bản PDF/in hoàn chỉnh và repository GitHub tag `v1.0-freeze`. |

---

## II. Phân bổ Nguồn lực (7 Thành viên – 3 Squads) & Hạ tầng

Hạ tầng hiện có (cập nhật `29/11/2026`):
- **Server Chính Thức Mới:** **`1 × NVIDIA RTX 5060 Ti (16GB VRAM, Blackwell sm_120) + 64GB RAM + 1TB Storage + Intel Core Ultra 7`**.
  - **Lợi thế vượt trội:** Không cần xin ghép 2 máy lab hay chạy lên Kaggle/Colab — toàn bộ tác vụ nặng (`AnyText` `~10–12 GB`, `TextDiffuser`, `SD-1.5`, `LaMa`, `PaddleOCR`, `TruFor`, `DTD` và train Mốc 0/1/2/Ablation) đều chạy trọn gói trực tiếp trên cùng một server!
  - **Cấu hình train chuẩn:** `fp16` AMP + `grad_ckpt`, `train_bs = 8, accum_step = 4` (tốn `6.66 GB` thực đo ở Mốc 0) hoặc `train_bs = 16, accum_step = 2` (`~12–13 GB`) $\Rightarrow$ `effective batch size = 32`; `workers = 6..8`, `pin_memory = True`, `TMPDIR=/dev/shm`. Tốc độ đo thực tế: `~5.2 mẫu/giây` $\rightarrow$ Mốc 1 & Mốc 2 (`~4.300` mẫu/epoch) chỉ mất **`~13–14 phút/epoch`** (`~4.5–5.5` tiếng/mốc).
  - **Lưu ý môi trường Blackwell (`sm_120`):** Server dùng **PyTorch + CUDA 12.8 (`cu128`)** — tuyệt đối không cài đè `torch==2.3.0+cu121` (chỉ dùng cho máy dev RTX 4060).
- **Máy cá nhân của nhóm:** **3 × RTX 4060 8GB** (Viết, Quag, desktop Zam), **1 × RTX 3050** (Zang), và **laptop văn phòng** (Kiều, Mỹ, Thiết).

*(Theo dõi tiến độ chi tiết từng đầu việc tại [TIEN_DO_CONG_VIEC.csv](./TIEN_DO_CONG_VIEC.csv)).*

| Tiểu nhóm | Thành viên & Vai trò | Hạ tầng sử dụng | Trách nhiệm chính |
| :--- | :--- | :--- | :--- |
| **Squad 1: Data & AI Synthesis** | - **Thiết** (Data Eng)<br>- **Mỹ** (EDA, Visual QA & Slide Lead) | Laptop VP + RTX 4060 / Server `RTX 5060 Ti 16GB` | - **Thiết:** Split `T-SROIE_test` theo ID `findit2` (`998/255/326`); viết `gen_ai_findit2.py` sinh **`LaMa`** (`~1.400` mảnh) và **`SD-1.5 Inpainting`** (`~800` mảnh Removal + 5–10 mẫu thử viết chữ minh họa *Generator Domain*); chuẩn bị mảnh `512×512` + mask 3px cho `AnyText` & `TextDiffuser` (đủ Removal/Replacement/Insertion); tạo Stress Test `QF 70, 50`.<br>- **Mỹ:** EDA `T-SROIE`, `findit2`, `DocTamperV1`; tạo **Test Set 4 Commercial AI (~25–30 hóa đơn bằng `ChatGPT/Gemini/Canva`)**; Visual QA 50+ mẫu đa nguồn; xuất hình 300 DPI (`PPE` vs `BG-SRM`, lỗi `SD-1.5`) & chủ trì **Slide Deck**. |
| **Squad 2: Model & Infra** | - **Viết** (Leader / PM & **Report Lead**)<br>- **Quag** (Architecture & DataLoader Lead)<br>- **Zang** (Server & Training Lead) | 2 × RTX 4060 (Viết, Quag) + **Server `RTX 5060 Ti 16GB` (64GB RAM)** | - **Viết:** Điều phối chung (PM), review/merge PR, giữ Code Freeze, **chủ biên Báo cáo chính** (Ch.1, Ch.4, Ch.5 & biên tập toàn cuốn), tổ chức Mock Defense.<br>- **Quag:** Viết `src/ds_hybrid.py` (60% `T-SROIE + LaMa + SD-1.5` / 40% `DocTamperV1`, `min_qf=65` từ Epoch 1); nâng cấp **`BG-SRM`** (`Truncation [-3, +3]` + đối chiếu phương sai nền giấy `ocr_mask == 0`) & `enable_grad_checkpointing` vào `src/model/model.py` (không tự build model from scratch); viết nháp Ch.3.<br>- **Zang:** Quản trị Server `RTX 5060 Ti 16GB` (`cu128`, `workers=6..8`, `TMPDIR=/dev/shm`), chạy batch **`AnyText` + `TextDiffuser`**, chạy `seg_char.py` xuất `ocr_mask`; đã hoàn tất **Mốc 0** (`reproduce_adcd/`), chạy tiếp **Mốc 1**, **Mốc 2** & Ablation `Vanilla SRM` vs `BG-SRM` + backup checkpoint. |
| **Squad 3: Benchmark, Eval & Academic** | - **Zam** (Benchmark & Eval Lead)<br>- **Kiều** (Academic Advisor — *đang trao đổi tại Pháp, chậm VN 6h*) | Desktop RTX 4060 / Server `RTX 5060 Ti 16GB` + Laptop VP (Kiều) | - **Zam:** Cài & chạy Zero-shot **TruFor, DTD, ADCD-Net gốc**; viết `scripts/eval_metrics.py`; chấm điểm Mốc 1, Mốc 2 & Ablation trên đủ **4 tập Test** (Seen 3 nguồn, Unseen `AnyText` + `TextDiffuser`, Pristine/Stress `QF 70/50`, Commercial AI `GPT/Gemini`).<br>- **Kiều (Async VN–Pháp):** Soạn note lý thuyết **Tần số cao vs. Tần số thấp (SRM ≠ Edge Detection)** và **Generator Training Domain**; chốt Metrics Protocol; làm **Error Analysis** (Commercial AI, font nhỏ, `QF=50`); viết nháp Ch.2 & review chéo cho Viết. |

> **Quy ước phối hợp lệch múi giờ với Kiều (Pháp CET = UTC+1, chậm hơn VN 6 tiếng):** Gửi tài liệu cần Kiều review trước **15:00 VN (9:00 sáng Pháp)**; họp Sync ngắn Thứ 4 & Chủ nhật cố định vào **20:30 VN (14:30 chiều Pháp)**.

---

## III. Thiết kế Dữ liệu Chuẩn (100% Hóa đơn — Đa Generator & Zero Data Leakage)

### 1. Nguồn dữ liệu gốc đã xác minh trong Workspace
- **`T-SROIE_test/` (`1.579` ảnh `512×512` JPG):** Khớp 100% ID hóa đơn `findit2`: **`998` ảnh thuộc `train.txt`**, **`255` thuộc `val.txt`**, **`326` thuộc `test.txt`** (`0` ảnh ngoài).
- **`findit2/` (`988` ảnh PNG hóa đơn thật):** `train.txt` (`483` sạch, bỏ qua dòng lỗi `X51008114260.png`), `val.txt` (`159` sạch), `test.txt` (`183` sạch).
- **`doctamper_root/` (`DocTamperV1 -> archive`):** `TrainingSet` (`120.000`), `TestingSet` (`30.000`), `FCD` (`2.000`), `SCD` (`18.000`) + `qt_table.pk` + `pks/`.
- *(Giữ loại bỏ `OSTF_test/` khỏi Train & Test chính, chuyển sang Chương 5 Future Work.)*

### 2. Bảng Generator Zoo & Phân tích Miền Huấn luyện Gốc

| Generator | Kiến trúc | Miền dữ liệu huấn luyện gốc | Hành vi gian lận đảm nhận | Vai trò trong Đồ án | Hạ tầng chạy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`T-SROIE` (`SRNet`)** | Style-aware GAN | Chữ tổng hợp & tài liệu | *Replacement* (sửa chữ) | **Seen AI** (Train / Val / Test 1) | Có sẵn (`1.579` ảnh) |
| **`LaMa`** | Fourier CNN (`FFC`) | Ảnh cảnh tự nhiên (`Places2`) | *Removal* (xóa dòng/số) | **Seen AI** (Train / Val / Test 1) | RTX 4060 / `RTX 5060 Ti` (`~2 GB`) |
| **`SD-1.5 Inpainting`** | Latent Diffusion | Ảnh cảnh tự nhiên (`LAION`) | *Removal* (xóa dòng/số) + *5–10 mẫu thử viết chữ* | **Seen AI** (Train / Val / Test 1 — *khử biến nhiễu CNN vs. Diffusion*) | RTX 4060 / `RTX 5060 Ti` (`~4 GB`) |
| **`AnyText`** | Diffusion + ControlNet | Ảnh chữ đa miền (`AnyWord-3M`) | *Replacement* & *Insertion* | **Unseen AI** (Test Set 2) | Server `RTX 5060 Ti 16GB` (~15p) |
| **`TextDiffuser` *(hoặc `TextDiffuser-2` / `MOSTEL`)*** | Diffusion *(hoặc GAN dự phòng)* | Poster & Tài liệu OCR (`MARIO-10M`) | *Replacement* (sửa số tiền/ngày) | **Unseen AI** (Test Set 2 — *đối chứng Generator chuyên chữ tài liệu*) | Server `RTX 5060 Ti 16GB` (~15p) |
| **`ChatGPT / Gemini / Canva`** *(Commercial)* | Proprietary Multimodal / Diffusion | Đa phương thức quy mô lớn | Sửa tự do bằng prompt (cục bộ & nguyên trang) | **Test Set 4 — Wild Case Study** *(đo giới hạn thực chiến)* | Web/App miễn phí (`~25–30` ảnh) |

> **Phân tích học thuật từ bảng trên (đưa vào Ch.3 & Ch.4):** Các model train trên *ảnh tự nhiên* (`LaMa`, `SD-1.5 Inpainting`) phục hồi nền giấy trơn khá tự nhiên khi **Removal**, nhưng khi ép viết chữ mới (`SD-1.5`) chữ sẽ méo/sai ngữ nghĩa (*bằng chứng trực quan khẳng định nhận định của GVHD*). Ngược lại, `AnyText` và `TextDiffuser` được huấn luyện trên dữ liệu chữ/OCR (`AnyWord-3M`, `MARIO-10M`) nên viết được số tiền sắc nét, đặt ra thách thức thực sự cho hệ thống phát hiện.

### 3. Phân chia Train / Val / Test (Phương án 3A+ — Tuyệt đối tách theo ID `findit2`)
1. **Tập Train (`~4.300` mẫu/epoch — 60% Hóa đơn AI / 40% `DocTamperV1`):**
   - **60% Receipt AI (`~2.500` mẫu — Seen AI từ ID `findit2/train.txt`):**
     - `998` ảnh **`T-SROIE`** (GAN *Replacement*).
     - `~1.000` mảnh `512×512` **`LaMa-FindIt2`** (CNN *Removal* trên 483 hóa đơn sạch).
     - `~500` mảnh `512×512` **`SD15-Inpaint-FindIt2`** (Diffusion *Removal* trên 483 hóa đơn sạch; dilate mask 2–3px + prompt nền giấy trống + ghép biên mềm 3px với ảnh gốc).
     - Tất cả áp dụng Resize ngẫu nhiên + nén **JPEG `QF ∈ [65, 100]` ngay từ Epoch 1** (bỏ `init_S = 0`).
   - **40% `DocTamperV1-TrainingSet` (`~1.800` mẫu/epoch):** Replay buffer giữ vững kiến thức tài liệu tổng quát và lưới DCT.
2. **Tập Validation (`~555` mẫu — Theo ID `findit2/val.txt`):**
   - `255` **`T-SROIE`** + `~200` **`LaMa-FindIt2`** + `~100` **`SD15-Inpaint-FindIt2`** (từ 159 hóa đơn sạch).
3. **Bộ 4 Tập Test Chuẩn (`198` `source_id` thuộc `findit2/test` — không phát hiện trùng lặp với Train/Val):**
   - **Test Set 1 — Seen AI (`726` ảnh):** `326` `T-SROIE` + **`200` `LaMa` và `200` `SD-1.5 Removal` trên cùng 200 mảnh & mask** (`strength=0.55`, feather vào trong GT; báo kèm `qa/sd15_ink.jsonl`).
   - **Test Set 2 — Unseen Open-Source AI (`499` ảnh):** `250` **`AnyText-FindIt2`** (`175` Replacement + `75` Insertion) + `249` **`TextDiffuser-2`** (ghép cặp 1-1 với `AnyText`, `174` Replacement + `75` Insertion), **ghép biên mềm Gaussian 3px ra ngoài GT**. *(Ghi nhận `ocr` tỷ lệ viết đúng: TD-2 `69%` vs AnyText `41%` trong phân tích lỗi Ch.4).*
   - **Test Set 3 — Pristine Control & JPEG Stress Test:** `183` ảnh sạch nguyên trang `findit2/test` (`FPR-183`, tách biệt hoàn toàn khỏi `paired_crop`) + bản sao nén **JPEG `QF = 70` và `QF = 50`** của Test Set 1 & 2 (`6.555` dòng Test 1–2–3 chính thức).
   - **Test Set 4 — Commercial AI Wild Case Study (`commercial-test-v2`, `33` ca thật / `63` dòng đánh giá):** Hóa đơn `findit2/test` sửa qua `ChatGPT` / `Gemini` / `Canva` — tách rõ **`15` ca `local` (`5+5+5`, có mask + pristine)**, **`15` ca `fullpage` (`5+5+5`, `image_only`)**, và **`3` ca đối chứng `fullpage_passthrough` (`operation=none, label=0`)**.

---

## IV. Thiết kế Mô hình, Lý thuyết Tần số & Thực nghiệm (Giữ Nguyên 6 Loss Gốc + Vá `LovaszLoss`)

### 1. Giải thích Khoa học: Tần số Thấp vs. Tần số Cao (`BG-SRM` ≠ Edge Detection)

```mermaid
flowchart LR
    IMG["Anh Hoa Don (RGB + DCT + QT)"] --> ENC["ADCD-Net Backbone (DocRes + FPH + HCD)"]
    OCR["ocr_mask (Tu PP-OCR)"] --> PPE["Tan so thap: PPE (Mau nen & do sang)"]
    OCR --> BGSRM["Tan so cao: BG-SRM (Do lech hat nhieu nen giay)"]
    IMG -->|"RGB"| BGSRM
    ENC --> PPE
    PPE --> MOD["PP Scale & Bias"]
    ENC --> MOD
    MOD --> FUSE["feat * (1 + srm_scale) + srm_bias (Zero-init)"]
    BGSRM --> FUSE
    FUSE --> OUT["out_head -> Mask Du Doan"]
```

1. **Dải Tần số Thấp (`PPE` `get_pp_map` sẵn có):** Gom đặc trưng vùng nền không chữ (`ocr_mask == 0`) ở các tầng thu nhỏ $\rightarrow$ đo độ đồng nhất **màu giấy, độ sáng, bóng đổ vĩ mô**. Bắt tốt cắt-dán thủ công nhưng **bị AI đánh lừa** vì Diffusion/GAN hòa trộn màu nền mượt tuyệt đối.
2. **Dải Tần số Khối `8×8` (`FPH` DCT sẵn có):** Bắt **lệch lưới lượng tử JPEG kép**, nhưng suy yếu khi ảnh hóa đơn gốc (PNG) được AI sửa rồi mới nén 1 lần qua mạng xã hội.
3. **Dải Tần số Cao (`BG-SRM` đề xuất — Tại sao KHÔNG PHẢI Edge Detection?):**
   - Nhắm vào **hạt nhiễu vi mô của giấy in nhiệt & cảm biến**. Vùng AI tạo thường bị **mượt bất thường (*over-smoothing*)** hoặc xuất hiện **nhiễu lưới giải mã (*VAE/upsampling artifacts*)**.
   - Để **hạn chế mạnh** việc biến thành bộ dò biên chữ (*Edge Detection* bắt bước nhảy `0 → 255` của nét chữ), nhánh `BG-SRM` áp dụng **2 chốt chặn kỹ thuật** (kèm tùy chọn **Saturation Guard `[1.0, 254.5]`**):
     1. **Truncation / Clamping (`[-3, +3]`):** Cắt bão hòa các đáp ứng biên độ cực lớn tại cạnh chữ đen–trắng, chỉ giữ dao động biên độ nhỏ của nền giấy.
     2. **Background-Guided Dispersion Normalization (`ocr_mask == 0`):** Dùng `ocr_mask` cô lập vùng nền giấy không chữ của chính tờ hóa đơn đó, đo mức chênh lệch độ phân tán cục bộ $\tilde{v}_{\text{loc}} = \text{AvgPool}_{9\times 9}\big((r - \mu_{\text{loc}})^2\big)$ *(tính ở `float32`, luôn ≥ 0)* so với nền giấy chuẩn bằng `log-ratio` kẹp `[-3, +3]`.
   - Toàn nhánh chỉ tăng rất nhẹ tham số (`+993` params `vanilla` / `+1.425` params `bgsrm`), điều biến dư khởi tạo `0` trước `out_head`, bảo toàn 100% `weights/ADCDNet.pth` và **6 hàm loss gốc** (kèm bản vá `movedim(1, -1)` trong [src/loss/lovasz_loss.py](./src/loss/lovasz_loss.py) cho cả Mốc 1 và Mốc 2). *(Lưu ý trung thực cho Limitations: cơ chế này hạn chế chứ không triệt tiêu tuyệt đối đáp ứng biên chữ, và chênh lệch `+432 params` so với `Vanilla SRM`).*

### 2. Ba Mốc Thực nghiệm & Ablation Công bằng *(ĐÃ HOÀN TẤT TOÀN BỘ)*
1. **Mốc 0 — Sanity-check Reproduction *(ĐÃ HOÀN TẤT `29/11` — [reproduce_adcd/](./reproduce_adcd/))***: Train `src/main.py` nguyên bản từ `weights/docres.pkl` trên **20% `DocTamperV1-TrainingSet` (`24.000` mẫu)** trong **20 epochs** (`RTX 5060 Ti 16GB`, `bs=8, accum=2`, `peak 6.66 GB`): `Mean Val Pixel-F1: 0.2649 → 0.6130 (Ep 17) / 0.6109 (Ep 20)` (`TestingSet: 0.6586`, `FCD: 0.6208`, `SCD: 0.5877`).
2. **Mốc 1 (Data Adaptation Baseline) *(ĐÃ HOÀN TẤT `02/12` — [results_moc1/](./results_moc1/))***: Fine-tune `ADCD-Net` nguyên bản (+ vá `LovaszLoss.movedim`) trên Tập Train 60/40 (`25 epochs`, `seed=42`, `~6h23m`): **Best Ep 23** đạt `Receipt Mean Val F1 = 0.9241` (`IoU = 0.8735`: `T-SROIE 0.8832`, `LaMa 0.9362`, `SD-1.5 0.9531`), giữ vững `DocTamper = 0.7694`.
3. **Mốc 2 (Proposed & Ablation) — `ADCDNetWithBGSRM` *(ĐÃ HOÀN TẤT 4 RUN `05–09/12` — [results_moc2/](./results_moc2/))***: Cùng dữ liệu/siêu tham số với Mốc 1 (`srm_lr=1e-4`, `seed=42`, `~6.5h`/run):
   - **`Mốc 2a Vanilla SRM`:** `0.9249` (`DT 0.7692`).
   - **`Mốc 2b BG-SRM v1`:** **`0.9257`** (`IoU 0.8748`: `T-SROIE 0.8846`, `LaMa 0.9405`, `SD-1.5 0.9520`, `DT 0.7738`).
   - **`Mốc 2c BG-SRM + SatGuard [1.0, 254.5]`:** `0.9252` (Best Ep 21, `T-SROIE 0.8868` peak, `LaMa 0.9397`, `DT 0.7690`) — **#1 trên toàn bộ Benchmark Test**.
   - **`Mốc 2d BG-SRM + SatGuard [2.0, 253.0]`:** `0.9228` (`LaMa 0.9343` bị cắt ngưỡng `253`, giữ `DT 0.7762` peak).

---

## V. Thước đo, Bảng Kết quả & Trực quan hóa

### 1. Thước đo Đánh giá (Protocol đã khóa tại `1e73038`)
1. **Localization (trên ảnh giả có mask):** **Pixel-level F1**, **IoU**, và breakdown theo kích thước vùng giả (**`size_bin`**: `< 0.2%`, `0.2%–1%`, `≥ 1%`).
2. **Detection (tách riêng `full_receipt` vs `paired_crop`):** Điểm ảnh **`top-0.1%`**, báo **ROC-AUC**, **PR-AUC**, **Image Recall (TPR)** kèm **FPR (↓)** tại **2 ngưỡng Val khớp kích thước** (`FPR ≤ 5%`: τ<sub>full</sub> trên `159` trang sạch `findit2/val`, τ<sub>crop</sub> trên `200` cặp crop sạch Val).
3. **Độ bền & Độ tin cậy thống kê:** Stress Test **JPEG `QF = 70, 50`**, **`1.000` source-clustered paired bootstrap 95% CIs** theo `198` `source_id` (`results_benchmark/paired_diffs*.csv`). *(Ghi chú: vì benchmark đã dùng để kiểm lỗi trong quá trình phát triển, không gọi là "untouched holdout").*

### 2. Bảng Kết quả Chính thức cho Báo cáo & Slide (`1e73038` + Đối chứng `MEF-Net` `75cb99b`)

| Mô hình / Phiên bản | Seen: `T-SROIE` (326, F1/IoU) | Seen: `LaMa+SD` (400, F1/IoU) | **Unseen**: `AnyText` (250, F1/IoU) | **Unseen**: `TD-2` (249, F1/IoU) | **Wild**: `Comm v2 Local` (15, F1) | `FPR-183` @ τ<sub>full</sub> ↓ (Recall) | `QF70` S1P / Unseen (F1) | `QF50` S1P / Unseen (F1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. `TruFor`** *(ZS)* | 0.5170 / 0.4108 | 0.4840 / 0.3893 | 0.6841 / 0.5464 | 0.6936 / 0.5539 | 0.5394 | 0.0383 (0.7594) | 0.0972 / 0.1857 | 0.0850 / 0.1835 |
| **2. `DTD`** *(ZS)* | 0.4946 / 0.4103 | 0.3704 / 0.3024 | 0.8136 / 0.7102 | 0.7228 / 0.6230 | 0.4914 | 0.0000* (0.0000*) | 0.0170 / 0.2875 | 0.0181 / 0.2535 |
| **3. `ADCD-Net`** *(ZS)* | 0.6196 / 0.5276 | 0.1582 / 0.1252 | 0.6374 / 0.5566 | 0.4872 / 0.4111 | 0.5379 | 0.0273 (0.7187) | 0.0350 / 0.4172 | 0.0255 / 0.3804 |
| **4. `Mốc 1`** *(Data Adapt 60/40)* | 0.8736 / 0.7957 | **0.9286 / 0.8826** | 0.8662 / 0.7782 | 0.8058 / 0.7237 | 0.6363 | 0.0219 (0.9729) | 0.8262 / 0.6979 | 0.7324 / 0.6143 |
| **5a. `Mốc 2a`** *(`Vanilla SRM`)* | 0.8783 / 0.8010 | 0.9272 / 0.8809 | 0.8654 / 0.7781 | 0.8106 / 0.7300 | 0.6518 | 0.0219 (0.9673) | 0.8248 / 0.6991 | 0.7340 / 0.6172 |
| **5b. `Mốc 2b`** *(`BG-SRM v1`)* | 0.8780 / 0.7999 | 0.9249 / 0.8783 | 0.8683 / 0.7841 | 0.8074 / 0.7271 | 0.6565 | 0.0219 (0.9689) | 0.8253 / 0.7039 | 0.7362 / 0.6213 |
| **5c. `Mốc 2c` (Ours Best)** *(`SatGuard 1/254.5`)* | **0.8798 / 0.8034** | 0.9266 / 0.8803 | **0.8705 / 0.7855** | **0.8107 / 0.7308** | **0.6573** | **0.0164** (0.9729) | **0.8292 / 0.7118** | 0.7353 / **0.6254** |
| **5d. `Mốc 2d`** *(`SatGuard 2/253.0`)* | 0.8735 / 0.7973 | 0.9257 / 0.8791 | 0.8649 / 0.7761 | 0.7984 / 0.7170 | 0.6417 | **0.0164** (**0.9753**) | 0.8219 / 0.6985 | **0.7400** / 0.6154 |
| *Đối chứng `MEF-Net G0` (from scratch, train riêng)* | *0.8476* | *0.8979* | *0.6828* | *0.4695* | *0.2128* | *—* | *(avg 0.6433)* | *(avg 0.5816)* |

*(Xem đầy đủ `Commercial Full-page (15+3)`, `size_bin`, `PR-AUC` và `paired_diffs` 95% CI tại [results_benchmark/README.md](./results_benchmark/README.md) và [results_mef/final/README.md](./results_mef/final/README.md). Lưu ý ở `thr=0.50`, `Mốc 2b` cắt `FPR-183` từ `0.4372` [`Mốc 1`] / `0.3880` [`Vanilla`] xuống `0.2842` có ý nghĩa thống kê, `Mốc 2d` xuống `0.2404`.)*

### 3. Trực quan hóa (Thay cho Web Demo)
Xuất 6–8 bộ hình (300 DPI) theo mẫu [poc_out/vis_comparison.png](./poc_out/vis_comparison.png) và [moc0_curves_report.png](./reproduce_adcd/moc0_curves_report.png):
- Grid so sánh các mô hình trên cả **Removal (`LaMa` vs. `SD-1.5`)**, **Replacement/Insertion (`AnyText`, `TextDiffuser`)** và **Commercial AI (`GPT/Gemini`)**.
- Hình đối chiếu **Bản đồ Tần số thấp `PPE` vs. Bản đồ Tần số cao `BG-SRM`** (chứng minh không bắt nhầm nét chữ).
- Hình minh họa **Ảnh hưởng của Generator Training Domain** (VD: `SD-1.5` viết chữ biến dạng vs. `AnyText` sắc nét).

---

## VI. Lộ trình 8 Tuần (`16/11/2026` – `12/01/2027`)

- **Tuần 1 (`16/11 – 22/11/2026`) — Chốt Phương án, Env & Script Dữ liệu *(ĐÃ XONG)*.**
- **Tuần 2 (`23/11 – 29/11/2026`) — Reproduction (`Mốc 0`) & Phát hành Dữ liệu *(ĐÃ XONG)*:** `Mốc 0` (`Mean Val F1 = 0.6130`), phát hành `difdl-synth-v2` (`30/11`, `19.326` file verified).
- **Tuần 3 (`30/11 – 06/12/2026`) — Mốc An Toàn 1 *(ĐÃ XONG `02/12`)*:** `src/ds_hybrid.py` + `Mốc 1` (`Receipt Mean Val F1 = 0.9241 @ Ep 23`, `results_moc1/`).
- **Tuần 4 (`07/12 – 13/12/2026`) — Mốc Nâng Cao 2 & Test Set 4 *(ĐÃ XONG `05–13/12`)*:** Train 4 bản `Mốc 2` (`results_moc2/`), `commercial-test-v2` (`33` ca thật), tích hợp pipeline benchmark & kiểm chứng bản beta 6 model.
- **Tuần 5 (`14/12 – 20/12/2026`) — Benchmark Chính thức, `MEF-Net` & `Code Freeze` *(ĐÃ XONG `20/12`)*:** Vá `pristine/` OCR + `SatGuard` + `PR-AUC`/`size_bin`/`paired_diffs`, hoàn tất benchmark chính thức 8 mô hình (`1e73038`, `results_benchmark/`), kéo đối chứng `MEF-Net` (`75cb99b`, `results_mef/final/`), đồng bộ docs & khóa **`v1.0-freeze`**.
- **Tuần 6 – Tuần 8 (`21/12/2026 – 12/01/2027`) — Viết Báo cáo Chính, Hình 300 DPI, Slide & Mock Defense:**
  - *Tuần 6 (`21/12 – 27/12`):* Mỹ xuất bộ hình 300 DPI từ `forensic_maps`; Kiều giao Ch.2 + Error Analysis; Quag/Thiết giao Ch.3; **Viết** viết Ch.1, Ch.4, Ch.5 và biên tập toàn cuốn gửi GVHD `27/12`.
  - *Tuần 7 (`28/12 – 03/01`):* Mỹ hoàn tất Slide Deck (`03/01`); Viết chỉnh sửa theo góp ý GVHD.
  - *Tuần 8 (`04/01 – 11/01`):* **2 buổi Mock Defense** (`20:00 VN = 14:00 CET`), chốt PDF/in và **nộp ngày 12/01/2027**.

---

## VII. Cấu trúc Báo cáo 5 Chương & Future Work

- **Chương 1 — Giới thiệu:** Gian lận hóa đơn bằng AI đa thế hệ, khoảng trống giữa tài liệu tổng quát với hóa đơn/AI thương mại & đóng góp 3 bước.
- **Chương 2 — Cơ sở Lý thuyết:** Tần số thấp vs. DCT khối `8×8` vs. tần số cao, dấu vết Generator (GAN `SRNet`, CNN `LaMa`, Diffusion `SD-1.5`/`AnyText`/`TextDiffuser`, Commercial AI), đối chiếu **TruFor, DTD, ADCD-Net** (kèm phân tích tách biệt với nhánh OCR-logic `FindItAgain!`).
- **Chương 3 — Phương pháp Đề xuất:** Chiến lược dữ liệu 100% Hóa đơn chống rò rỉ theo ID `findit2`, phân tích **Miền huấn luyện gốc của Generator**, vá 4 lỗi ngầm repo gốc (gồm `BGR->RGB`, `ocr_mask`, `min_qf=65`, và **`LovaszLoss.movedim`**), kiến trúc **`BG-SRM`** (chứng minh không phải Edge Detection nhờ *Truncation* & *Background Variance Normalization*).
- **Chương 4 — Thực nghiệm & Phân tích:** Reproduction (`Mốc 0`), Bảng Benchmark 4 tập Test, Ablation (`Mốc 1` vs `Vanilla SRM` vs `BG-SRM`), Stress Test `QF 70/50`, Case Study `ChatGPT/Gemini`, trực quan hóa `PPE` vs `BG-SRM` & Error Analysis.
- **Chương 5 — Kết luận & Future Work:**
  1. **Mở rộng Cross-domain sang Ảnh Cảnh tự nhiên:** Thử nghiệm thích nghi trên `OSTF` (9 bộ sinh AI ngoài trời/poster).
  2. **Kiến trúc chuyên biệt & Đa phương thức chống Commercial AI:** Kết hợp nhánh Visual/Frequency Forensics với **OCR Logical/Arithmetic Consistency** (và dữ liệu huấn luyện quy mô lớn để chống full-image regeneration từ `GPT/Gemini`).
  3. **Bổ sung nhánh Copy-Move (`get_cm_map`) & Fine-tune toàn bộ đối trọng:** Thử nghiệm thêm `Flux Fill`, `SDXL`, và fine-tune cả `TruFor`, `DTD`, `FFDN` trên cùng tập hóa đơn AI.

---

## VIII. Quy tắc Quản trị Rủi ro

1. **Giữ nguyên thư mục tham chiếu gốc:** Không sửa `ADCD-Net/`, `findit2/`, `doctamper_root/archive/`, `T-SROIE_test/`. Code phát triển đặt trong `src/` và `scripts/`.
2. **Môi trường & VRAM trên Server `RTX 5060 Ti 16GB` vs. Laptop `RTX 4060 8GB`:** Luôn giữ `enable_grad_checkpointing()`, `bs >= 2` (`BatchNorm1d`), `drop_last=True`; trên server Blackwell (`sm_120`) giữ nguyên PyTorch `cu128` (`bs=8..16`, `accum=4..2`, `workers=6..8`, `TMPDIR=/dev/shm`), không ghi đè `cu121`.
3. **Backup Checkpoint & Cố định Seed:** Đồng bộ checkpoint mỗi epoch ra ngoài server và lưu seed/ID split vào `.json`.
4. **Sync 2 buổi/tuần (`20:30 VN = 14:30 CET` Thứ 4 & Chủ nhật):** Đảm bảo Kiều tại Pháp và cả nhóm đồng bộ liên tục.


Đố ae ở nhà biết tại sao t quyết định học ở Pháp tiếp