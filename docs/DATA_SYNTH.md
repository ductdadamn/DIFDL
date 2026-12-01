# Sinh dữ liệu AI trên findit2 (LaMa + SD-1.5 + AnyText) — Hướng dẫn chạy

Phụ trách: Squad 1 (CSV #6, #7, #8 – phần AnyText). Toàn bộ dữ liệu sinh ra nằm trong `data_synth/` (đã có trong `.gitignore`).

## Quy ước dữ liệu (đã chốt)
| Mục | Quy ước |
|---|---|
| Nguồn | Chỉ hóa đơn sạch (`forged == 0`) của `findit2/{train,val,test}.txt`, bỏ `X51008114260.png`. AnyText **chỉ** dùng `test`. |
| Kích thước | Mảnh `512×512`, góc trên-trái là bội số của 8. |
| Định dạng | **PNG không nén** cho ảnh và mask. Bản JPEG `QF 70/50` (Test Set 3) do notebook 05 tạo riêng, xem mục *Stress Test JPEG*. |
| LaMa (Removal) | Inpaint một **cửa sổ ngữ cảnh** (mảnh 512 + 256px mỗi phía, tự giảm 128 → 0 nếu thiếu VRAM; KAGGLE_RUN_LOG #8) với mask là các dòng chữ OCR nới rộng 3px, sau đó chép lại phần ngoài mask từ ảnh gốc, nên GT = mask chính xác tới từng bit. |
| SD-1.5 Inpainting (Removal) | **Train 500:** vùng mới, khác mọi dòng LaMa/AnyText đã dùng (seed 123, ≤ 2 mảnh/hóa đơn). **Val 100 / Test 200:** **cùng crop + mask** với LaMa (`pair_id`), so sánh CNN và Diffusion có cặp đối chứng. GT giống hệt LaMa (dòng OCR + 3px). SD nhận mask phủ trọn các ô latent 8×8 của GT, prompt "blank receipt paper, no text" và negative cấm chữ. **Trước khi chạy SD, vùng GT được tô bằng màu + hạt giấy lấy từ vòng 8px xung quanh, rồi SD khử nhiễu từ `strength = 0.55`** (chốt qua sweep 1.0/0.85/0.7/0.55: số mẫu bị flag lần lượt 7/2/2/1 trên 10, ghi trong `sd15/gen_params.json`; bảng sweep lưu ở `qa/sweep/`). Lý do: pilot 29/11 cho thấy ở `strength=1.0` SD viết lại chữ lấy từ ngữ cảnh thay vì xóa (KAGGLE_RUN_LOG #14). Mọi pixel GT vẫn do SD-1.5 khử nhiễu và giải mã qua VAE. Kết quả được ghép bằng alpha **feather vào trong GT** (0.3 ở mép → 1 ở 3px bên trong, đúng 0 bên ngoài), nên ngoài GT bit-exact như LaMa, không lộ viền do VAE đổi màu toàn ảnh. |
| Chính sách ghép biên | Dữ liệu **train** (LaMa, SD-1.5): ngoài GT bit-exact, nhãn chính xác tới từng pixel. Dữ liệu **chỉ dùng test** (AnyText, TextDiffuser): Gaussian ~3px **ra ngoài** GT theo MASTER_PLAN. Với hai bộ này, dải chuyển tiếp không tính là giả. |
| QA mực SD-1.5 | Tỷ lệ pixel tối (<120) trong GT sau khi sửa phải ≤ tỷ lệ GT bị **đường kẻ bảng** phủ trong ảnh gốc + 2%. Đường kẻ = run tối ngang ≥ 24px, hoặc cột GT tối ≥ 90%; đây là loại mực duy nhất được phép còn lại. (Bản đầu so với vòng giấy 6px nên tính nhầm cả chữ của dòng bên cạnh, làm số bịa ra lọt qua.) Không đạt → thử lại seed+1, seed+2; vẫn không đạt → giữ bản ít mực nhất, `flag=true` trong `qa/sd15_ink.jsonl`. Vùng đó vẫn bị sửa nên nhãn vẫn đúng. Báo tỷ lệ flag ở Limitations. |
| AnyText (Replacement / Insertion) | `text-editing` trên mảnh 512, rồi ghép biên Gaussian ~3px: `I_out = M_soft·I_AI + (1−M_soft)·I_orig`. GT = mask nhị phân **trước** khi blur. File `raw/` lưu ảnh AI chưa ghép. |
| Đối chứng sạch | Mỗi mẫu có thêm `pristine/<id>.png`: cùng crop, lấy từ hóa đơn gốc. Dùng file này khi tính Image-level AUC/FPR để so ảnh cùng kích thước và cùng định dạng. |
| Tái lập | Seed toàn cục 42, mỗi mẫu có `seed` riêng trong manifest. |

Cấu trúc thư mục đầu ra:
```
data_synth/
  splits/        findit2_clean_*.txt, tsroie_*.txt, split_summary.json
  ocr_cache/     <stem>.json  (box + text OCR của từng hóa đơn)
  manifest_lama.jsonl, manifest_anytext.jsonl, selection_stats.json
  manifest_sd15.jsonl, sd15_selection_stats.json          (notebook 04, từ output nb01)
  lama/{train,val,test}/{images,masks,pristine}/<id>.png
  sd15/{train,val,test}/{images,masks,pristine,raw}/<id>.png
  sd15_textdemo/{orig,sd15,raw}/, textdemo_sheet.png      (hình minh họa, KHÔNG thuộc dataset)
  anytext/test/{images,masks,pristine,raw}/<id>.png
  qa/            <gen>_report.json, <gen>_contact_sheet.png
```

## Bộ dữ liệu đã phát hành — v1 (28/11/2026) + v2 (29/11/2026: SD-1.5, JPEG stress)
Dùng **đúng các version dưới đây** cho train và đánh giá, và ghi rõ trong báo cáo (Chương 3). Nếu ai chạy lại notebook, Kaggle tạo Version 2 với output **khác** → không trộn.

| Notebook (Kaggle, private) | Version | Code (`feat/data`) | Nội dung output | Kết quả QA |
|---|---|---|---|---|
| [nb01-prep](https://www.kaggle.com/code/mitepiccagole/nb01-prep) | 1 | `6a032a5` (code chọn vùng không đổi từ đó) | `splits/`, `ocr_cache/`, `manifest_lama.jsonl` (1400), `manifest_anytext.jsonl` (250), `selection_stats.json` | sạch 483/159/183; 21 hóa đơn < 512px bị bỏ; `test_small_text_rate` = 0.0007 |
| [nb02-lama](https://www.kaggle.com/code/mitepiccagole/nb02-lama) | 1 | `4d16255` | `lama/{train,val,test}/{images,masks,pristine}/` | `generated_ok` 1000/200/200, 0 lỗi, 0 cảnh báo |
| [nb03-anytext](https://www.kaggle.com/code/mitepiccagole/nb03-anytext) | 1 | `944cbe9` | `anytext/test/{images,masks,pristine,raw}/` (175 replacement + 75 insertion) | `generated_ok` 250, 0 lỗi; 4 text chuẩn hóa NFKC (KAGGLE_RUN_LOG #13) |
| [anytext-save](https://www.kaggle.com/code/mitepiccagole/anytext-save) | 1 | `739a295` (script tải) | `anytext_model/` — trọng số AnyText v1.1.3 từ ModelScope `damo/` (~7.5GB) | doctor đọc từ `/kaggle/input` (chỉ đọc): 11 PASS (#12) |
| [nb04-sd15](https://www.kaggle.com/code/mitepiccagole/nb04-sd15) | **2** (v1 **không dùng**: lần chạy bị ngắt; v2 là bản đầy đủ, nb05 v5 nén từ v2) | `72056da` | `manifest_sd15.jsonl`, `sd15/{train,val,test}/{images,masks,pristine,raw}/`, `sd15/gen_params.json` (strength 0.55 + prefill giấy), `qa/sd15_ink.jsonl`, `qa/sweep/`, `sd15_textdemo/` | `generated_ok` 500/100/200, 0 lỗi; cặp LaMa 300/300; 12 mẫu flag mực (1.5%: 3 test, 9 train) (#14) |
| [nb06-tsroie](https://www.kaggle.com/code/mitepiccagole/nb06-tsroie) | 1 | `a317f1d` | `splits/tsroie_{train,val,test}.txt`, `tsroie/{train,val,test}/{images,masks}/` (chép nguyên byte từ dataset private `mitepiccagole/t-sroie-test`), `qa/tsroie_report.json` | 998/255/326, 0 orphan, 0 lỗi; `findit2_clean_*` trùng khớp nb01; ảnh gốc đều JPEG QF95 4:2:0 512×512; 17 mask không nhị phân hoàn toàn (ngưỡng 127) |
| [nb07-textdiffuser](https://www.kaggle.com/code/mitepiccagole/nb07-textdiffuser) | 1 | `15bc1d1` (code `9f97b24`) | `manifest_textdiffuser.jsonl`, `textdiffuser/test/{images,masks,pristine,raw}/` (TD-2, guidance 2.5 / 20 steps), `qa/textdiffuser_*`, `qa/anytext_ocr*`, `qa/sweep_td2/`, `qa/td2_vs_anytext_sheet.png` | 249/250 (1 bỏ qua: `6×` có ký tự ngoài ASCII), 0 lỗi; cặp AnyText 249/249; OCR viết đúng: TD-2 69.1% / AnyText 40.8% (#16) |
| [nb05-jpeg](https://www.kaggle.com/code/mitepiccagole/nb05-jpeg) | **5** (v1–v4 **không dùng**: v2 thiếu sd15, v3 thiếu tsroie, v4 thiếu textdiffuser) | `09be9c9` | `data_synth_stress/{lama,sd15,anytext,textdiffuser,tsroie}/test_qf{70,50}/{images,pristine}/*.jpg` + `masks/*.png`, `stress_manifest.json` | 200/200/250/249/326 mỗi QF, 0 lỗi; bảng lượng tử + 4:2:0 đã kiểm từng file; T-SROIE = nén lần 2 (QF95 → 70/50), không có `pristine` |
| [nb08-release](https://www.kaggle.com/code/mitepiccagole/nb08-release) | 1 | `5520bc0` | `difdl-synth-v2/` = gộp nb01 v1, nb02 v1, nb03 v1, nb04 v2, nb05 v5, nb06 v1, nb07 v1 + `RELEASE.json`, `SHA256SUMS` | 19,326 file, 1.45 GB, `[OK] all 19326 files match`; **mã `RELEASE.json` = `25e3441fa3981f29866ab34ffd9e0f8180e1ede27a63184791daf04de634b4e7`** |
| [nb09-pack](https://www.kaggle.com/code/mitepiccagole/nb09-pack) → **Dataset `mitepiccagole/difdl-synth-v2` v1** (private) | nb09 v1 / Dataset v1 | `d915de5` | 2 tar của đúng nb08 v1 (`data_synth.tar` 12,629 file 1.38 GB; `data_synth_stress.tar` 6,699 file 0.12 GB) + `RELEASE.json`, `SHA256SUMS`, `TARS.sha256`, `PACK.json` (KAGGLE_RUN_LOG #18) | nguồn khớp 19,326/19,326 trước khi đóng gói, mọi file trong tar khớp sau khi đóng gói; `TARS.sha256`: `d1f6f1db…f64f5e` (data_synth), `ed3553c9…16e2` (stress) |

**Lấy dữ liệu** (cần được chủ notebook thêm làm *Collaborator — Can view*):
- Trên Kaggle: *Add Input → Notebooks* → tìm tên notebook → output nằm ở `/kaggle/input/notebooks/mitepiccagole/<notebook>/data_synth/`.
- Về server/máy: `kaggle kernels output mitepiccagole/nb02-lama -p <thư-mục>` (tương tự `nb03-anytext`), dùng API token của chính mình (`~/.kaggle/kaggle.json`). Lệnh này lấy **version mới nhất** → kiểm tra trên trang notebook rằng version mới nhất vẫn đúng là version ghi trong bảng.

**Lưu ý khi dùng:**
- Train: chỉ `lama/{train,val}` và `sd15/{train,val}` (`images + masks`). **Không** train trên `pristine/`, `raw/`, `sd15_textdemo/` hay bất cứ gì của `anytext/` (Test Set 2 = AI chưa thấy).
- Test Set 1: `lama/test` và `sd15/test` là **cặp** (cùng crop + mask, nối theo `pair_id`). Báo F1 riêng cho từng generator; hiệu F1 giữa hai bên chỉ phản ánh khác biệt CNN và Diffusion. Hai bộ dùng chung `pristine/`, nên khi tính AUC/FPR gộp chỉ lấy mỗi pristine một lần.
- Đánh giá AnyText: báo kết quả **tách theo `op`** (replacement / insertion, cột `op` trong manifest) bên cạnh số tổng — insertion thường đậm/khác font nên dễ phát hiện hơn.
- **Không chạy lại nb01**: OCR trên GPU có thể lệch nhẹ → manifest khác → không khớp dữ liệu LaMa/AnyText đã sinh. T-SROIE: chạy riêng `scripts/split_findit2_ids.py` (danh sách findit2 sạch không phụ thuộc T-SROIE).

## Chạy toàn bộ trên Kaggle (không cần GPU hay package trên laptop)
Ba notebook trong [`notebooks/kaggle/`](../notebooks/kaggle/). Lên Kaggle chọn **Create → Notebook → File → Import Notebook**, sau đó chỉnh *Settings* như bảng dưới. Mỗi notebook tự `git clone -b feat/data` repo vào `/tmp/DIFDL`, nên không cần upload code. Nếu repo để private, thêm secret `GITHUB_TOKEN` (*Add-ons → Secrets*); token không được ghi vào output.

| Notebook | Accelerator | Input cần thêm | Thời gian (ước tính) | Output `/kaggle/working/data_synth/` |
|---|---|---|---|---|
| `01_prep_findit2` | GPU T4 (tự lùi về CPU) | Dataset findit2 của nhóm | ~10–20 phút GPU (CPU: vài giờ) | `splits/`, `ocr_cache/`, `manifest_*.jsonl`, `selection_stats.json` |
| `02_lama_findit2` | GPU T4 | Dataset nhóm + **output notebook 01** | 15–30 phút | `lama/**`, `qa/lama_*` |
| `03_anytext_findit2` | GPU T4 | Dataset nhóm + **output notebook 01** | 15 phút dựng env + 40–60 phút | `anytext/test/**`, `qa/anytext_*` |

**Môi trường cô lập (quan trọng):** image Kaggle thay đổi không báo trước (11/2026 đang là Python 3.13, numpy 2, Pillow 13), và cài package không ghim phiên bản từng gây lỗi (`paddleocr` 3.7 kéo model PP-OCRv6 mà `paddle` 3.0 không đọc được). Vì vậy **mọi script đều chạy trong venv Python 3.10 ghim phiên bản** đặt ở `/tmp`, dựng bằng `uv`: `scripts/setup_kaggle_venv.sh ocr|lama` và `scripts/setup_anytext.sh`. Python của Kaggle chỉ dùng để clone repo và hiển thị ảnh. Notebook được sinh từ [`notebooks/kaggle/make_notebooks.py`](../notebooks/kaggle/make_notebooks.py): sửa file này rồi chạy lại để tạo notebook, không sửa `.ipynb` bằng tay. Các cell code có nhãn `# NBx-y` để báo lỗi theo nhãn.

**Chạy `00_doctor` trước (GPU T4, ~20–30 phút)** trên một session mới. Notebook này kiểm tra GPU, ổ đĩa, mạng tới từng nguồn tải và dataset, rồi dựng thử 3 venv và chạy mỗi tool trên 1 ảnh. Chỉ chạy 01/02/03 khi không còn `FAIL`. Các lần lỗi và bài học được ghi trong [KAGGLE_RUN_LOG.md](KAGGLE_RUN_LOG.md).

Cả ba notebook đều bật **Internet = On**. Notebook 01 phải **Save Version (Save & Run All)** xong trước, rồi notebook 02/03 mới thêm output của nó qua *Add Input → Your Work*. Hai notebook 02 và 03 chạy song song được.

Các script tự dò dữ liệu trong `/kaggle/input` (`--findit2-root auto`, `--tsroie-root auto`): tìm thư mục có đủ `train.txt`, `val.txt`, `test.txt` + `train/`, và thư mục `*SROIE*` có `images/` + `masks/`. Nếu tìm thấy 0 hoặc từ 2 kết quả trở lên, script dừng và yêu cầu truyền đường dẫn cụ thể.

### Notebook 01 — chia split & chọn vùng
- Bản thân file split của findit2 có ID hóa đơn trùng giữa các split (ví dụ `X51006619709` có ở cả train và val). Quy tắc xử lý: mỗi ID **thuộc về split sớm nhất** (train → val → test) và bị bỏ khỏi các split sau. Script in dòng `[CONFLICT]` và ghi vào `split_summary.json → id_conflicts`. Thêm `--strict` nếu muốn script dừng khi gặp trùng. Vì vậy số lượng có thể lệch 1–2 so với 483/159/183 (in WARN).
- T-SROIE không có trong dataset findit2 trên Kaggle, nên khi không tìm thấy, script chỉ bỏ qua phần chia T-SROIE. Phần này **không cần cho LaMa/AnyText**, nhưng cần cho `ds_hybrid.py` và Test Set 1: upload T-SROIE lên Kaggle rồi chạy lại cell split.
- Cell smoke test OCR (`--ocr-test 2`) in số dòng, thời gian và chiều cao chữ trung vị trước khi OCR toàn bộ. Model được ghim là `PP-OCRv5_server_det` (giống `src/seg_char.py`) và `PP-OCRv5_mobile_rec`. OCR cache được ghi dần, nên khi session bị ngắt chỉ cần *Run All* lại.
- `selection_stats.json` → `test_small_text_rate` là tỉ lệ dòng số cao dưới 14px, quá nhỏ để AnyText viết. **Đưa con số này vào phần Limitations.**
- Nếu có annotation SROIE task-1, có thể thay OCR bằng `--ocr-source sroie --sroie-box-dir <dir>`.

### Notebook 02 — LaMa
- Venv `/tmp/venv_lama`: torch 2.3.0+cu121 (giống env chính của dự án) và `simple-lama-inpainting==0.1.2`. File `big-lama.pt` được tải vào `/tmp/torch`.
- Smoke test 10 mẫu → QA → xem contact sheet → chạy đủ. Mẫu đã có sẽ được bỏ qua.

### Notebook 04 — SD-1.5 Inpainting Removal
- Add Input: findit2 + **nb01-prep** (bắt buộc) + **nb02-lama** (kiểm tra cặp) + **nb03-anytext** (hình "SD viết chữ").
- `select_sd15_regions.py` đọc `ocr_cache/` + manifest của nb01 (không OCR lại), viết `manifest_sd15.jsonl` và kiểm tra bất biến: train không trùng dòng LaMa/AnyText, không rò ID hóa đơn giữa các split, val/test khớp LaMa từng mục.
- Venv `/tmp/venv_sd15`: torch 2.3.0+cu121, diffusers 0.29. Model `stable-diffusion-v1-5/stable-diffusion-inpainting` ghim commit `8a4288a` (bản `runwayml/` đã bị gỡ khỏi HF), chỉ tải fp16 safetensors (~2 GB) vào `/tmp/sd15_model`. Safety checker tắt (ảnh hóa đơn, tránh bị bôi đen nhầm).
- Sweep `strength` ∈ {1.0, 0.85, 0.7, 0.55} trên cùng 10 mẫu test, mỗi giá trị một thư mục riêng; `sd15_sweep_sheet.py` vẽ bảng so sánh và in tỷ lệ flag → chốt `STRENGTH` → chạy đủ 800 (~45–70 phút T4). `gen_params.json` khóa cấu hình: chạy tiếp vào cùng `--out` với tham số khác (hoặc vào thư mục có ảnh cũ không rõ cấu hình) thì script **dừng**. `qa_synth.py --gen sd15 --pair-root <lama>` kiểm tra thêm: ngoài GT bit-exact, mask và pristine trùng với cặp LaMa, và tỷ lệ flag.
- `--textdemo 10`: SD được yêu cầu **viết** số mới trên cùng crop/hộp với AnyText replacement → `sd15_textdemo/textdemo_sheet.png` (gốc | SD-1.5 | AnyText) cho Mỹ (CSV #21) và Kiều (Error Analysis).

### Notebook 05 — Stress Test JPEG QF 70 / 50 (Test Set 3, CSV #10)
- CPU, ~2 phút. Add Input các notebook sinh dữ liệu (`nb02-lama`, `nb03-anytext`, `nb04-sd15`, `nb06-tsroie`; sau này TextDiffuser). NB5-3 chạy với `--require lama sd15 anytext tsroie`: thiếu bộ nào thì dừng.
- **T-SROIE là ngoại lệ:** ảnh gốc đã là JPEG, nên bản QF70/50 là **nén lần 2** (giải mã rồi nén lại trên cùng lưới 8×8, giống ảnh bị đăng lại), không phải nén 1 lần từ ảnh không mất mát. `stress_manifest.json` ghi rõ ở mục `sources`. Báo kết quả stress của T-SROIE riêng, không gộp với LaMa/SD/AnyText. `scripts/make_jpeg_stress.py --src auto` tự tìm mọi `<gen>/test/`.
- Mỗi ảnh được nén **1 lần** từ PNG gốc ra file `.jpg` thật trên đĩa (không mô phỏng trong RAM): Pillow 10.3 ghim (venv `jpeg`), bảng lượng tử IJG chuẩn theo QF, 4:2:0, baseline. Script đọc lại từng file và kiểm tra định dạng, bảng lượng tử và subsampling.
- **`pristine/` cũng được nén cùng QF.** Nếu chỉ nén ảnh giả, mô hình có thể phân biệt giả/thật nhờ định dạng file → AUC/FPR dưới nén vô nghĩa. Mask giữ PNG, chép nguyên từng byte.
- Output: `data_synth_stress/<gen>/test_qf{70,50}/{images,pristine}/<id>.jpg` + `masks/<id>.png` + `stress_manifest.json`. Khi đánh giá, đưa thẳng file `.jpg` vào từng model, **không** chuyển lại sang PNG. Lưu ý cho Zam: `GeneralValDs` của ADCD-Net (`src/ds.py`, `jpeg_record=[100]`) giải mã ảnh rồi nén lại ở QF100 trước khi lấy DCT, nên nó thấy dấu vết nén trong điểm ảnh chứ **không** đọc bảng lượng tử QF70/50 của file. Muốn ADCD-Net dùng DCT gốc của file thì phải sửa loader. Đây là quyết định của Metrics Protocol, phải ghi rõ và áp dụng giống nhau cho mọi mô hình.

### Notebook 06 — T-SROIE (CPU, ~2 phút)
- Input: dataset findit2, dataset **private** T-SROIE (thư mục `T-SROIE_test/` gồm `images/*.jpg` + `masks/*.png`; tên dataset hoặc thư mục phải chứa `sroie`), và `nb01-prep`.
- NB6-3: `split_findit2_ids.py --require-tsroie` gán mỗi ảnh T-SROIE vào split của hóa đơn findit2 cùng ID → `splits/tsroie_{train,val,test}.txt`. Dừng nếu không thấy T-SROIE, có ảnh không có ID findit2, hoặc số ảnh khác 998/255/326.
- NB6-4: `prepare_tsroie.py` kiểm tra từng cặp (JPEG đọc được, có mask, cùng kích thước), ước lượng QF và subsampling của ảnh gốc, đối chiếu `findit2_clean_*.txt` với nb01 (phải giống hệt), rồi **chép nguyên byte** sang `tsroie/{train,val,test}/{images,masks}/`, cùng bố cục với các generator khác. Báo cáo: `qa/tsroie_report.json`, `qa/tsroie_contact_sheet.png`.
- Train dùng `tsroie/{train,val}`; Test Set 1 dùng `tsroie/test` (326 ảnh). `tsroie/test` không có `pristine/` (T-SROIE không kèm ảnh gốc), nên FPR vẫn đo trên 183 ảnh sạch của findit2/test.
- Kết quả lần chạy đầu (v1): tất cả 1579 ảnh đều là JPEG **QF95**, 4:2:0, 512×512. Mỗi hóa đơn có nhiều crop chồng lên nhau (`<id>_<i>_<j>.jpg`), nhưng vì chia theo ID nên không rò rỉ giữa các split. 17 mask có giá trị trung gian (mép khử răng cưa), nên khi dùng phải nhị phân hóa ở ngưỡng 127. Hóa đơn `X51006619709` có trong cả train và val của findit2; nó được giữ ở train giống nb01, nên các crop T-SROIE của hóa đơn này nằm ở train.
- **Lưu ý cho Quag (`ds_hybrid`):** mọi ảnh T-SROIE đều là ảnh giả và đều là JPEG QF95, trong khi LaMa/SD-1.5 là PNG. Nếu không nén lại đồng loạt thì mô hình có thể học lối tắt "lưới JPEG95 = giả". Augment JPEG (`min_qf=65`) phải áp dụng cho **mọi** nguồn, kể cả ảnh sạch.

### Notebook 07 — TextDiffuser-2 (Unseen Test Set 2, GPU)
- **Ghép cặp với AnyText:** `manifest_textdiffuser.jsonl` được sinh từ `manifest_anytext.jsonl`, mỗi dòng AnyText cho một dòng TD-2 (175 replacement + 75 insertion), với cùng crop, cùng hộp và cùng `new_text`. Hai dòng nối với nhau qua `pair_id`. Nhờ vậy khác biệt giữa hai mô hình chỉ còn do generator. Tổng 250 mẫu, vượt kế hoạch 150–200, để mỗi mẫu AnyText đều có cặp.
- **Model:** `JingyeChen22/textdiffuser2-full-ft-inpainting` (ghim commit `44ba2e1`) cùng VAE, tokenizer và scheduler DDPM của `stable-diffusion-v1-5` (ghim `451f4fe`), đúng như demo chính thức.
  - Chạy bằng diffusers 0.29 (venv `sd15`). Fork `diffusers_td2` chỉ đổi `conv_in` thành 9 kênh và ghép `[latent, mask, ảnh bị che]`. Mình tự làm đúng việc đó và nạp UNet với `in_channels=9` ở chế độ chặt: có key nào thiếu, thừa hoặc lệch kích thước là dừng.
  - Prompt gồm caption, rồi `l t r b` (tọa độ trên lưới 128 = pixel/4), rồi mỗi ký tự là một token `[c]`.
  - Chỉ hỗ trợ ASCII in được. Chữ có ký tự khác, hoặc prompt dài hơn 77 token, bị **bỏ qua và ghi lại** trong `qa/textdiffuser_skipped.jsonl` thay vì cắt bớt âm thầm như demo.
- **GT và ghép:** GT là hình chữ nhật TD-2 thực sự vẽ lại (hộp nới ra ngoài theo lưới 4px, luôn chứa GT của AnyText). Ghép mềm 3px ra ngoài GT giống AnyText. `qa_synth.py --pair-root` kiểm tra pristine trùng với AnyText và mask TD-2 chứa mask AnyText.
- **Kết quả v1 (OCR đọc lại, khớp chính xác sau khi chuẩn hóa; OCR đọc ảnh gốc chỉ đúng 88.5%, nên đây là cận dưới):**

  | | replacement | insertion | tất cả |
  |---|---|---|---|
  | TextDiffuser-2 (249) | 62.6% (CER 0.138) | 84.0% (CER 0.025) | **69.1%** |
  | AnyText (250) | 38.3% (CER 0.295) | 46.7% (CER 0.157) | **40.8%** |

  TD-2 viết đúng chữ nhiều hơn hẳn AnyText trên cùng vùng. Nhìn bằng mắt, chữ TD-2 thường **đậm và sắc hơn** chữ in nhiệt xung quanh. AnyText hay ra chữ mờ, sai font, đôi khi có màu (đỏ, tím). Cả hai đều lộ dấu vết nhìn thấy được. Ghi vào Error Analysis và Limitations.
- **Pilot:** thử 3 cấu hình (guidance, steps) = (2.5, 20) mặc định demo, (2.5, 50), (7.5, 50) trên 12 mẫu, xem bảng phóng to và kết quả OCR rồi chốt. `gen_params.json` khóa cấu hình. Bảng pilot được lưu ở `qa/sweep_td2/`.
- **OCR đọc lại** (`ocr_text_check.py`, PaddleOCR giống nb01) trên dải quanh hộp, chạy cho cả TD-2 và **cả 250 mẫu AnyText**:
  - đo tỷ lệ viết đúng `new_text` (khớp chính xác và CER), tách theo `op`;
  - đo thêm mốc OCR trên ảnh gốc, để biết OCR tự nó sai bao nhiêu.
  - Mẫu viết sai vẫn là ảnh giả với nhãn đúng, vì vùng đó đã bị vẽ lại. Tỷ lệ này đưa vào phần mô tả Test Set 2 và Limitations.

### Notebook 03 — AnyText
- `scripts/setup_anytext.sh` dựng venv theo `environment.yaml` của AnyText (torch 2.0.1, modelscope 1.10, repo ghim ở commit `3d4a260`) tại `/tmp/DIFDL/.venv_anytext`.
- Trọng số: Add Input notebook **`anytext-save`** (bản đã lưu, không cần tải). Nếu không có, `scripts/download_anytext_model.sh` tải (~7.5GB) vào `/tmp/anytext_model` bằng client modelscope mới (1.10 không tải được từ server hiện tại), có retry và dự phòng mirror HF.
- Font: AnyText cần một file TTF tại `font/Arial_Unicode.ttf`. Notebook copy `DejaVuSans.ttf` của matplotlib sang tên đó, đủ cho chữ Latin và số.
- **Kiểm tra bằng mắt sau smoke test 5 mẫu** (contact sheet + thư mục `raw/`):
  - Chữ mới phải nằm **đúng trong box**. Nếu AnyText vẽ chữ chỗ khác hoặc vẽ lại cả mảnh, nghĩa là ảnh vị trí bị đảo màu: xóa `data_synth/anytext` rồi chạy lại với `--draw-pos-format file`.
  - Chữ phải đọc được và khớp `new_text`. Nếu chữ nhỏ bị vỡ, thử `--ddim-steps 30`, hoặc chạy lại notebook 01 với `--min-text-h` lớn hơn.

## QA & bàn giao
- `qa_synth.py` trả exit 1 nếu có: ảnh sai kích thước, mask rỗng, ảnh bị thay đổi ngoài vùng mask, hoặc leakage ID giữa các split.
- Contact sheet gồm các cột: pristine | tampered | mask (đỏ) | |diff|×4. Gửi cho Mỹ làm Visual QA (CSV #9).
- Bàn giao: Zang lấy output về server (`kaggle kernels output mitepiccagole/nb02-lama -p ...`, tương tự `nb03-anytext`), chạy `src/seg_char.py` để tạo `ocr/`, rồi `src/build_path_pkl.py`. Tên mask trùng tên ảnh (`.png`), tương thích với `GeneralValDs`.

## Chạy thử pipeline không cần GPU
Hai script sinh dữ liệu có `--backend dummy` (tô màu nền hoặc vẽ chữ bằng PIL). Chế độ này chỉ dùng để kiểm tra I/O, crop, blend và QA (chỉ cần numpy + Pillow), **không** dùng làm dữ liệu thật.
