# Báo cáo công việc nhánh `random/x27`: script chấm điểm `scripts/eval_metrics.py`

*Ngày 06/12/2026. Liên quan CSV #11, #12, #13, #14, #15.*

## 1. Tóm tắt

- `scripts/eval_metrics.py` là script chấm điểm chung cho **4 tập Test hóa đơn**. Trước đây repo chưa có script này, nên Mốc 1 mới có số trên tập val và Mốc 2 chưa chấm được.
- Script chấm được 2 loại mô hình:
  - **Checkpoint họ ADCD-Net** (`--ckpt`): ADCD-Net gốc (zero-shot), Mốc 1, Mốc 2a (`Vanilla SRM`), Mốc 2b (`BG-SRM`). Script tự nhận ra checkpoint có nhánh SRM hay không và dùng chế độ nào.
  - **Mô hình khác (TruFor, DTD)** (`--pred-dir`): chấm các bản đồ xác suất `.npy` mà mô hình đó đã lưu ra.
- **Trạng thái:**
  - Phần tính metric đã qua self-test với các đáp án tính tay.
  - Phần chạy model **chưa chạy thật lần nào**, vì máy phát triển không có dữ liệu, weights, `albumentations` và `jpeg2dct`. Lần đầu trên server phải chạy smoke test (mục 4).
  - Có 6 quyết định về cách chấm cần nhóm xác nhận (mục 6).

## 2. Script chấm những gì

| Tập | Nhóm ảnh (tên dùng trong kết quả) | Số ảnh | Dùng để đo |
|---|---|---|---|
| **TS1 – Seen AI** | `ts1/tsroie`, `ts1/lama`, `ts1/sd15` | 326 / 200 / 200 | Pixel F1/IoU |
| | `ts1/lama_pristine`, `ts1/sd15_pristine` (crop sạch cùng vị trí) | 200 / 200 (trùng nhau) | AUC, FPR |
| | `ts1/lama+sd15` (dòng gộp) | 400 giả / 200 sạch | Cột "LaMa + SD-1.5" trong bảng MASTER_PLAN |
| **TS2 – Unseen AI** | `ts2/anytext`, `ts2/textdiffuser`, mỗi bộ thêm dòng tách `[replacement]` / `[insertion]` | 250 / 249 | Pixel F1/IoU, AUC |
| | `ts2/anytext+textdiffuser` (dòng gộp) | 499 | |
| **TS3 – Ảnh sạch & Stress** | `ts3/findit2_clean` | 183 hóa đơn nguyên trang | **FPR chính** |
| | `ts3/qf70/<gen>`, `ts3/qf50/<gen>` (kèm ảnh sạch nén cùng QF) | như TS1 + TS2 | Độ bền khi bị nén |
| | `ts3/qf70/synth_all`, `ts3/qf50/synth_all` (gộp 4 generator) | | |
| **TS4 – Commercial AI** | `ts4/wild` (thư mục truyền bằng `--wild-root`) | khoảng 25–30 | Bỏ qua cho đến khi có dữ liệu |

Một số quy ước:
- **Stress T-SROIE báo riêng, không gộp vào `synth_all`.** T-SROIE đã là JPEG QF95, nên bản QF70/50 là nén lần 2. Bộ này cũng không có ảnh sạch tương ứng (theo `DATA_SYNTH.md`).
- **Không dùng tập Test nào khi train.** Danh sách ảnh lấy đúng từ bản phát hành dữ liệu `difdl-synth-v2`: các thư mục `<gen>/test/` và `data_synth_stress/`.

## 3. Định nghĩa các thước đo

Ký hiệu: `prob` là xác suất "giả" của từng pixel, `GT` là mask nhãn thật.

| Thước đo | Cách tính |
|---|---|
| **Pixel P / R / F1 / IoU** | Pixel bị coi là giả khi `prob > 0.5` (`--pix-thr`). Với mỗi ảnh giả có mask: `P = TP/pred`, `R = TP/GT`, `F1 = 2PR/(P+R)`, `IoU = TP/(pred + GT − TP)`. Lấy **trung bình theo ảnh**. Công thức này giống hệt `compute_f1_iou` lúc validation Mốc 1/2, nên số test và số val so được với nhau. |
| **Điểm ảnh** | Tính 2 kiểu: `max` là xác suất pixel lớn nhất; `topk` là trung bình 1% pixel có xác suất cao nhất (`--topk-frac`). |
| **AUC** | `auc_*`: ảnh giả so với crop sạch cùng vị trí (cùng kích thước, cùng định dạng). Crop sạch dùng chung cho LaMa và SD-1.5 (hoặc AnyText và TextDiffuser) chỉ tính một lần, so trùng theo nội dung pixel. `auc_*_vs_clean183`: ảnh giả so với 183 hóa đơn sạch. |
| **TPR / FPR** | Tỉ lệ ảnh có điểm `> 0.5` (`--img-thr`): trên ảnh giả là TPR, trên ảnh sạch là FPR. Khi dùng điểm `max`, ảnh bị tính là "giả" đúng khi mask dự đoán có ít nhất 1 pixel. |

## 4. Cách chạy

**Trên server (cho Zang và Zam):**

```bash
# 0. Kiểm tra code tính metric (không cần GPU hay dữ liệu)
python scripts/eval_metrics.py --self-test

# 1. Kiểm tra đủ file: ảnh, mask, OCR mask. Ghi inventory.json, không chạy model
python scripts/eval_metrics.py --ckpt weights/ADCDNet.pth --check-only

# 2. Smoke test: 5 ảnh mỗi nhóm
TMPDIR=/dev/shm python scripts/eval_metrics.py --ckpt weights/ADCDNet.pth --limit 5 --tag smoke

# 3. Chạy thật
TMPDIR=/dev/shm python scripts/eval_metrics.py --ckpt weights/ADCDNet.pth --tag adcdnet_zeroshot
TMPDIR=/dev/shm python scripts/eval_metrics.py --ckpt exp_out/moc1_finetune_6040/ckpt/best.pth
TMPDIR=/dev/shm python scripts/eval_metrics.py --ckpt exp_out/moc2_vanilla_6040/ckpt/best.pth
TMPDIR=/dev/shm python scripts/eval_metrics.py --ckpt exp_out/moc2_bgsrm_6040/ckpt/best.pth
```

**Với TruFor và DTD (cho Zam):**

1. Chạy `--check-only` để có `inventory.json`. File này ghi danh sách ảnh của từng nhóm.
2. Cho TruFor/DTD chạy trên các ảnh đó. Lưu mỗi bản đồ xác suất (2 chiều, giá trị trong `[0,1]`) vào `<pred-dir>/<tên nhóm>/<tên ảnh>.npy`, ví dụ `preds/trufor/ts1/lama/lama_rem_test_X..._00.npy`.
3. Chấm: `python scripts/eval_metrics.py --pred-dir preds/trufor --tag trufor_zeroshot`.

Bản đồ có kích thước khác mask sẽ được resize theo mask. File có giá trị ngoài `[0,1]` (ví dụ lưu theo thang 0–255) sẽ bị từ chối.

**Tham số hay dùng:**

| Tham số | Ý nghĩa |
|---|---|
| `--sets 1,2,3` | Chỉ chấm một số tập |
| `--wild-root DIR` | Bật Test Set 4. Cấu trúc thư mục: `images/`, `masks/` (không bắt buộc), `pristine/`. OCR mask đặt ở `ocr_mask/wild/{images,pristine}/` |
| `--dct-source native` | Đọc DCT gốc của file `.jpg` (xem mục 6, điểm 3) |
| `--data-synth-root`, `--ocr-root`, `--stress-root` | Truyền đường dẫn cụ thể. Mặc định script tự dò giống `ds_hybrid.py`; đường dẫn đã truyền mà không tồn tại thì script dừng, không tự thay bằng thư mục khác |

**Kết quả** nằm trong `exp_out/eval/<tag>/`:

| File | Nội dung |
|---|---|
| `summary.csv` | Mỗi nhóm hoặc dòng gộp là 1 dòng: P/R/F1/IoU, `auc_max`, `auc_topk`, `auc_*_vs_clean183`, `tpr_*`, `fpr_*` |
| `per_image.csv` | Điểm của từng ảnh, để lọc lại hoặc phân tích lỗi mà không cần chạy lại model |
| `summary.json` | Cấu hình đã chạy, commit git, epoch và điểm val của checkpoint, các nhóm bị bỏ qua |
| `inventory.json` | Danh sách ảnh của từng nhóm |

## 5. Mô hình nhận đầu vào thế nào

Đầu vào được chuẩn bị giống `ReceiptValDs` lúc validation:
- Ảnh có cạnh dài hơn 512 thì thu nhỏ về 512.
- Mô hình nhận ảnh xám (kênh Y) nhân thành 3 kênh, giống `multi_jpeg`.
- Dùng `pad_collate` và fp16 autocast như lúc validation.
- OCR mask đọc từ `ocr_mask/`, theo đúng cấu trúc thư mục `src/seg_char.py --all-project` tạo ra (nhánh `Zang`).

Trước khi chạy, script kiểm tra:
- đủ GT mask và OCR mask cho mọi ảnh (thiếu thì dừng và chỉ cách sửa);
- số ảnh của từng nhóm khớp với số dự kiến 326 / 200 / 200 / 250 / 249 / 183 (lệch thì cảnh báo).

## 6. Các quyết định cần nhóm xác nhận

| # | Quyết định hiện tại | Lý do | Người chốt |
|---|---|---|---|
| 1 | Pixel F1 tính trung bình theo ảnh, ngưỡng 0.5 | Khớp với số val Mốc 1/2 | Kiều |
| 2 | Báo cả điểm ảnh `max` và `topk` 1% | Protocol (CSV #11) chưa chốt; báo cả hai thì khi chốt chỉ cần chọn cột, không phải chạy lại | Kiều |
| 3 | `--dct-source recompress` làm mặc định: giải nén, nén lại QF100, rồi lấy DCT | Giống validation. Nhược điểm: ở stress test, mô hình không đọc được bảng lượng tử QF70/50 thật của file. Muốn đọc DCT gốc thì dùng `--dct-source native`. Chọn chế độ nào thì **mọi mô hình phải dùng cùng chế độ đó** | Kiều + Zam |
| 4 | Chế độ `native` tìm QF bằng cách so **tập giá trị** của bảng lượng tử, không so thứ tự, rồi dùng đúng bảng lúc train | Repo đang mâu thuẫn về thứ tự bảng của Pillow: `src/get_qt.py` coi là zigzag, `build_qt_lookup` coi là row-major. So tập giá trị thì đúng dù thứ tự nào là đúng | Quag (xác nhận thứ tự của `qt_table.pk`) |
| 5 | AUC chính so với crop sạch cùng vị trí; AUC so với 183 hóa đơn sạch là cột phụ | `DATA_SYNTH.md` yêu cầu so ảnh cùng kích thước và định dạng. 183 hóa đơn sạch là ảnh nguyên trang bị thu nhỏ, nên kết quả so với chúng bị lẫn yếu tố kích thước | Kiều |
| 6 | **Không** bỏ qua dải ghép biên 3px của AnyText/TextDiffuser | GT là mask trước khi làm mờ, nên dải biên mang nhãn "thật". Mô hình đánh dấu dải này sẽ bị tính là dương tính giả | Kiều |

## 7. Đã kiểm tra và chưa kiểm tra

**Đã kiểm tra** (`--self-test`, chạy trên dữ liệu giả lập nhỏ, có đáp án tính tay):
- Công thức P/R/F1/IoU trên một trường hợp biết trước: P = 0.5, R = 1/3, F1 = 0.4, IoU = 0.25.
- Dự đoán đúng hoàn toàn cho F1 = 1 và AUC = 1. Bỏ sót 1 trong 2 ảnh cho F1 = 0.5, TPR = 0.5, AUC = 0.5.
- 4 file ảnh sạch nhưng chỉ có 2 crop khác nhau thì đếm đúng 2.
- Bản đồ dự đoán 32×32 với mask 64×64 được resize đúng.
- Báo động nhầm trên hóa đơn sạch cho FPR = 1. Nhóm không có ảnh thì bị bỏ qua.

**Chưa kiểm tra:**
- Phần chạy model (`--ckpt`): nạp checkpoint, dataloader, chế độ `native`. Code dựng lại từ `ReceiptValDs`, `pad_collate` và vòng `evaluate()` của `run_moc2_srm.py`, nhưng chưa chạy thật. **Chạy smoke test `--limit 5` trước.** Cách đối chiếu: ADCD-Net gốc nên cho F1 trên `ts1/tsroie` gần 0.62–0.66 (`ADCD-Net/fig/docpro.png` ghi 0.623; epoch 0 của Mốc 1 cho 0.657 trên tập val).
- Chưa có kết quả thật nào.

## 8. Việc còn lại

| Việc | Người |
|---|---|
| Chạy `--check-only` trên server; tạo OCR mask còn thiếu bằng `src/seg_char.py --all-project` (cần cho cả ảnh sạch và ảnh stress) | Zang |
| Chấm ADCD-Net gốc (zero-shot) và `best.pth` của Mốc 1 | Zam / Zang |
| Cho TruFor và DTD lưu `.npy` theo `inventory.json`, rồi chấm bằng `--pred-dir` | Zam |
| Chốt các điểm 1–6 ở mục 6 trong Metrics Protocol | Kiều |
| Gửi ảnh Test Set 4 (cấu trúc thư mục ở mục 4) | Mỹ |
| Cập nhật CSV #12 sang "Đang thực hiện", ghi đường dẫn script | Viết |

Chưa làm, nhưng làm được sau mà không cần chạy lại model:
- F1 có và không có 12 mẫu SD-1.5 bị gắn cờ mực (lọc `per_image.csv` theo `qa/sd15_ink.jsonl`).
- Khoảng tin cậy bootstrap.

Lưu bản đồ xác suất của ADCD-Net để vẽ hình 300 DPI **thì cần thêm code**: nên dùng `ADCDNetWithBGSRM.extract_forensic_maps()`.
