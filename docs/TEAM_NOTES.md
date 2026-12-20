# Lưu ý bàn giao từ phần Dữ liệu tổng hợp (Mỹ) cho từng người

Cập nhật mỗi khi có phát hiện mới. Nguồn chi tiết: [DATA_SYNTH.md](DATA_SYNTH.md) (version Kaggle được dùng, quy ước) và [KAGGLE_RUN_LOG.md](KAGGLE_RUN_LOG.md) (lỗi và cách sửa, đánh số #).
Trạng thái: `[ ]` chưa báo, `[x]` đã báo (ghi ngày).

## Viết (Leader, chủ biên báo cáo)
- [x] (`20/12`) **Blend khác đề xuất ban đầu.** Bộ dùng để train (LaMa, SD-1.5) được **feather vào trong** GT: ngoài GT giữ bit-exact, GT khớp mask. Bộ chỉ dùng để test (AnyText, TextDiffuser) blend 3px **ra ngoài** đúng như kế hoạch. Lý do: blend ra ngoài làm nhãn ở mép bị sai, không chấp nhận được với dữ liệu train. *(Đã cập nhật vào `MASTER_PLAN.md`.)*
- [x] (`20/12`) **SD-1.5 xóa chữ:** ở `strength=1.0`, SD viết lại chữ lấy từ ngữ cảnh thay vì xóa (7/10 mẫu). Cách khắc phục: tô vùng GT bằng màu và hạt giấy trước, rồi chạy `strength=0.55` (chốt bằng sweep). Kết quả: 1.5% mẫu bị flag (#14). *(Đã cập nhật vào `MASTER_PLAN.md`, cần đưa vào Ch.3 và Limitations.)*
- [x] (`20/12`) **Cập nhật CSV:**
  - tên script thật (`gen_lama_findit2.py`, `gen_sd15_findit2.py`, `make_jpeg_stress.py`, `prepare_tsroie.py`);
  - toàn bộ dữ liệu tổng hợp (#7 LaMa/SD-1.5, #8 AnyText/TextDiffuser, #10 JPEG, split T-SROIE) giờ do **Mỹ** làm (Thiết phụ trách Test Set 4 `commercial-test-v2`);
  - #10 đã xong (nb05-jpeg v5, có cả TextDiffuser).
- [x] (`20/12`) **PR `feat/data` → main** đã review và merge.
- [x] (`20/12`) Dữ liệu đã phát hành (30/11): **Dataset private** `mitepiccagole/difdl-synth-v2` **v1**, gồm 2 tar kèm `SHA256SUMS`; mã `RELEASE.json` = `25e3441f…` ([DATASET_RELEASE.md](DATASET_RELEASE.md)). *(Đã kiểm chứng `19.326/19.326` file khớp khi chạy benchmark `1e73038`.)*

## Quag (`src/ds_hybrid.py`, BG-SRM)
- [x] (`01/12`) **Dữ liệu train:**
  - được dùng: `lama/{train,val}`, `sd15/{train,val}`, `tsroie/{train,val}` (chỉ `images` + `masks`);
  - **không** dùng: `pristine/`, `raw/`, `sd15_textdemo/`, `anytext/`, `textdiffuser/`.
- [x] (`01/12`) **Lối tắt JPEG:** toàn bộ T-SROIE là ảnh giả JPEG QF95, còn LaMa/SD là PNG. Augment JPEG (`min_qf=65`) đã áp dụng cho **mọi** nguồn trong `src/ds_hybrid.py`.
- [x] (`01/12`) Mask T-SROIE: 17/1579 ảnh có giá trị trung gian, đã nhị phân ở ngưỡng 127. Mask của LaMa/SD/AnyText đã nhị phân sẵn.
- [x] (`04/12`) Mask GT của LaMa/SD là hộp nguyên dòng OCR nới thêm 3px, không ôm sát nét chữ. `BG-SRM` so với nền `ocr_mask == 0` đã dùng `ocr_mask` riêng (`seg_char.py`), không lấy GT thay thế.

## Zam (`eval_metrics.py`, Zero-shot)
- [x] (`16/12`) **Test Set 1:** đã báo riêng từng nguồn `tsroie/test` (326), `lama/test` (200), `sd15/test` (200), deduplicate pristine theo `pair_id`.
- [x] (`16/12`) **FPR** đã đo tách biệt trên 183 ảnh sạch `findit2/test`.
- [x] (`16/12`) **AnyText:** đã báo tách theo `op` (replacement / insertion) cùng với số tổng (`results_benchmark/summary.csv`).
- [x] (`16/12`) **Stress (nb05-jpeg v5):** đã đọc thẳng `.jpg` với `--dct-mode native_jpeg`, tách riêng `seen_single_pass` và `T-SROIE` nén lần 2.
- [x] (`16/12`) **Test Set 2:** `textdiffuser/test` (249 mẫu) đã ghép cặp 1–1 với `anytext/test` và báo riêng từng generator/op.
- [x] (`16/12`) 12 mẫu SD-1.5 bị flag mực (`qa/sd15_ink.jsonl`, 3 mẫu ở test): đã có dòng `pool:sd15_clean_qa` trong `results_benchmark/summary.csv`.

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
- [x] (`16/12`) AnyText/TextDiffuser trên Kaggle đã do Mỹ chạy. Server và benchmark `1e73038` đã kiểm `difdl-synth-v2` khớp `19.326/19.326` file (`RELEASE.json = 25e3441f…`) và `commercial-test-v2` khớp `2c64b3f1…`.
