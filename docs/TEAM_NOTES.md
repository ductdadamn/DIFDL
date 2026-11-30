# Lưu ý bàn giao từ phần Dữ liệu tổng hợp (Mỹ) cho từng người

Cập nhật mỗi khi có phát hiện mới. Nguồn chi tiết: [DATA_SYNTH.md](DATA_SYNTH.md) (version Kaggle được dùng, quy ước) và [KAGGLE_RUN_LOG.md](KAGGLE_RUN_LOG.md) (lỗi và cách sửa, đánh số #).
Trạng thái: `[ ]` chưa báo, `[x]` đã báo (ghi ngày).

## Viết (Leader, chủ biên báo cáo)
- [ ] **Blend khác đề xuất ban đầu.** Bộ dùng để train (LaMa, SD-1.5) được **feather vào trong** GT: ngoài GT giữ bit-exact, GT khớp mask. Bộ chỉ dùng để test (AnyText, TextDiffuser) blend 3px **ra ngoài** đúng như kế hoạch. Lý do: blend ra ngoài làm nhãn ở mép bị sai, không chấp nhận được với dữ liệu train.
- [ ] **SD-1.5 xóa chữ:** ở `strength=1.0`, SD viết lại chữ lấy từ ngữ cảnh thay vì xóa (7/10 mẫu). Cách khắc phục: tô vùng GT bằng màu và hạt giấy trước, rồi chạy `strength=0.55` (chốt bằng sweep). Kết quả: 1.5% mẫu bị flag (#14). Cần ghi vào Ch.3 và Limitations.
- [ ] **Cập nhật CSV:**
  - tên script thật (`gen_lama_findit2.py`, `gen_sd15_findit2.py`, `make_jpeg_stress.py`, `prepare_tsroie.py`);
  - toàn bộ dữ liệu tổng hợp (#7 LaMa/SD-1.5, #8 AnyText/TextDiffuser, #10 JPEG, split T-SROIE) giờ do **Mỹ** làm; CSV và `AGENTS.md` mục 6 vẫn ghi Thiết;
  - #10 đã xong (nb05-jpeg v5, có cả TextDiffuser).
- [ ] **PR `feat/data` → main** chờ Viết review.
- [ ] Dữ liệu đã phát hành (30/11): **Dataset private** `mitepiccagole/difdl-synth-v2` **v1**, gồm 2 tar kèm `SHA256SUMS`; mã `RELEASE.json` = `25e3441f…` ([DATASET_RELEASE.md](DATASET_RELEASE.md)). Đây là nguồn dữ liệu duy nhất cho train và eval. Chỉ share dataset này (Can view), không public notebook hay dataset.

## Quag (`src/ds_hybrid.py`, BG-SRM)
- [ ] **Dữ liệu train:**
  - được dùng: `lama/{train,val}`, `sd15/{train,val}`, `tsroie/{train,val}` (chỉ `images` + `masks`);
  - **không** dùng: `pristine/`, `raw/`, `sd15_textdemo/`, `anytext/`, `textdiffuser/`.
- [ ] **Lối tắt JPEG:** toàn bộ T-SROIE là ảnh giả JPEG QF95, còn LaMa/SD là PNG. Augment JPEG (`min_qf=65`) phải áp dụng cho **mọi** nguồn, kể cả DocTamper và ảnh sạch, nếu không mô hình sẽ học "lưới JPEG95 = giả".
- [ ] Mask T-SROIE: 17/1579 ảnh có giá trị trung gian, phải nhị phân ở ngưỡng 127. Mask của LaMa/SD/AnyText đã nhị phân sẵn.
- [ ] Mask GT của LaMa/SD là hộp nguyên dòng OCR nới thêm 3px, không ôm sát nét chữ. BG-SRM so với nền `ocr_mask == 0` nên cần tính `ocr_mask` riêng (`seg_char.py`), không lấy GT thay thế.

## Zam (`eval_metrics.py`, Zero-shot)
- [ ] **Test Set 1:** báo riêng từng nguồn `tsroie/test` (326), `lama/test` (200), `sd15/test` (200).
  - `lama/test` và `sd15/test` là **cặp**: cùng crop và mask, nối theo `pair_id`, dùng chung `pristine/`. Khi tính AUC/FPR gộp, mỗi pristine chỉ tính **một lần**.
- [ ] **FPR** đo trên 183 ảnh sạch `findit2/test`. T-SROIE không có pristine.
- [ ] **AnyText:** báo tách theo `op` (replacement / insertion) cùng với số tổng.
- [ ] **Stress (nb05-jpeg v5):**
  - đưa thẳng file `.jpg` vào model, không chuyển sang PNG;
  - `GeneralValDs` (`jpeg_record=[100]`) nén lại ở QF100 trước khi lấy DCT, nên nó **không** đọc được bảng lượng tử QF70/50 của file. Cần quyết định trong Metrics Protocol và áp dụng như nhau cho mọi model;
  - T-SROIE là **nén lần 2** (QF95 → 70/50), báo riêng.
- [ ] **Test Set 2:** `textdiffuser/test` (nb07 v1, **249** mẫu, thiếu cặp của `anytext_rep_test_X51008099088_03`) ghép cặp 1–1 với `anytext/test` qua `pair_id` (cùng crop, hộp, chữ). Báo F1 riêng từng generator và tách theo `op`. Mask TD-2 rộng hơn mask AnyText tối đa 4px (lưới tọa độ của TD-2). Có tỷ lệ OCR viết đúng của cả hai (`qa/*_ocr_summary.json`), dùng để phân tích lỗi khi mô hình bỏ sót.
- [ ] 12 mẫu SD-1.5 bị flag mực (`qa/sd15_ink.jsonl`, 3 mẫu ở test). Có thể báo F1 cả khi có và khi bỏ các mẫu này.

## Mỹ (chính mình: Visual QA, hình, slide — việc tự làm, không phải báo)
- [ ] **Hình có sẵn:**
  - `sd15_textdemo/textdemo_sheet.png` (gốc | SD-1.5 | AnyText): SD không viết được chữ (CSV #21);
  - contact sheet SD ở strength 1.0, cho thấy SD bịa ra số (hình Ch.4);
  - `qa/*_contact_sheet.png` của từng generator, dùng cho Visual QA #9;
  - hình nén PNG | QF70 | QF50 của nb05.

## Kiều (học thuật, Error Analysis)
- [ ] **Bằng chứng Generator Training Domain:**
  - SD-1.5 (LAION) ở strength 1.0 tái tạo chữ từ ngữ cảnh thay vì xóa;
  - khi được yêu cầu viết, SD-1.5 ra chữ nhòe hoặc sai, còn AnyText viết đúng phần lớn (#14).

- [ ] **Test Set 2:** TD-2 viết đúng chữ ở 69% mẫu, AnyText chỉ 41% (OCR, cùng vùng). Khác biệt về *chất lượng sinh ảnh* là một biến cần tính đến khi so độ khó phát hiện giữa hai generator. Chữ TD-2 đậm và sắc hơn chữ in nhiệt; AnyText hay mờ, sai font, có màu.

## Zang (server, train DDP)
- [ ] AnyText/TextDiffuser trên Kaggle giờ do Mỹ chạy. **Không** tải từng notebook bằng `kaggle kernels output` (lệnh này luôn lấy version mới nhất). Tải Dataset private `mitepiccagole/difdl-synth-v2`. Dataset gồm **2 file tar**: kiểm `TARS.sha256`, giải nén, kiểm mã `RELEASE.json` = `25e3441f…`, rồi chạy `scripts/data_checksums.py verify` theo [DATASET_RELEASE.md](DATASET_RELEASE.md) mục B (áp dụng cho cả Quag và Zam).
