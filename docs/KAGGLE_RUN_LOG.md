# Nhật ký chạy Kaggle — các lần lỗi & bài học

Mỗi lần chạy hỏng được ghi theo khuôn: **Triệu chứng → Nguyên nhân gốc → Cách sửa (commit) → Bài học**. Nhãn cell `NBx-y` khớp với nhãn trong notebook (sinh bởi `notebooks/kaggle/make_notebooks.py`). Log thô của từng lần chạy để ở `notebooks/kaggle/nb*_output.md` (không commit).

## Checklist trước khi viết/sửa notebook (rút ra từ các lỗi bên dưới)
1. **Chạy `00_doctor` trước** trên một session mới. Chỉ chạy 01/02/03 khi doctor không còn `FAIL` (trừ các check được ghi là tùy chọn).
2. **Không cài gì vào Python của Kaggle.** Mọi script chạy trong venv Python 3.10 ở `/tmp`. Python của Kaggle chỉ để clone repo và hiển thị ảnh. Image Kaggle thay đổi không báo trước (11/2026: Python 3.13, numpy 2.1, Pillow 13).
3. **Khóa cả cây dependency, không chỉ package chính:** dùng `uv pip install --exclude-newer <ngày>` (snapshot), cộng với pin rõ các package "anh em" phát hành cùng nhau (paddle / paddleocr / paddlex).
4. **Ghim tên model**, không để thư viện tự chọn model mặc định, vì mặc định đổi theo phiên bản.
5. Mỗi bước nặng có **cell smoke test nhỏ** (1–10 mẫu) và **chạy tiếp được** sau khi bị ngắt.
6. Dữ liệu "chính thức" chưa chắc sạch: kiểm tra giả định (ví dụ split disjoint) bằng code và **in ra** chỗ vi phạm, thay vì chỉ assert.

---

## #1 — NB1-4, run 1 (27/11/2026): `ValueError: (InvalidArgument) Type of attribute: strides is not right`
- **Triệu chứng:** `PaddleOCR(...)` crash khi tạo predictor cho `PP-OCRv6_medium_det`. NB1-2 có cảnh báo pip conflict (pyyaml, pillow).
- **Nguyên nhân gốc:**
  - Cài thẳng vào Python 3.13 của Kaggle với `paddlepaddle==3.0.0` nhưng để `paddleocr` tự lấy bản mới nhất (3.7.0).
  - paddleocr 3.7 mặc định dùng model **PP-OCRv6** (định dạng mới), mà runtime paddle 3.0 không đọc được.
- **Cách sửa (`bdccb66`):**
  - Thêm venv cô lập `scripts/setup_kaggle_venv.sh ocr`.
  - Ghim `paddleocr>=3.0,<3.1`.
  - Ghim tên model `PP-OCRv5_server_det` / `PP-OCRv5_mobile_rec`.
- **Bài học:** checklist mục 2 và 4.

## #2 — NB1-3, run 1 (27/11/2026): `[FAIL] findit2 train/val share 1 IDs ['X51006619709']`
- **Triệu chứng:** script chia split thoát với exit 1.
- **Nguyên nhân gốc:**
  - Chính file split của findit2 có `X51006619709.png` ở **cả** train và val. Bản ở val là `forged=1`, nên không mất ảnh sạch nào.
  - Phát hiện kèm một lỗi tiềm ẩn: `id2split` ghi đè theo thứ tự, nên ID trùng bị gán vào split **sau cùng**. Ảnh T-SROIE của ID đó lẽ ra có thể rơi vào test.
- **Cách sửa (`bdccb66`):**
  - Mỗi ID thuộc về **split sớm nhất** và bị bỏ khỏi các split sau.
  - Script in `[CONFLICT]` và ghi vào `split_summary.json → id_conflicts`.
  - Thêm `--strict` để dừng hẳn nếu muốn.
- **Bài học:** checklist mục 6. Khi viết báo cáo, ghi rõ chính sách này trong phần chia dữ liệu (Ch.3).

## #3 — NB1-4, run 2 (27/11/2026): `TypeError: PaddlePredictorOption.__init__() takes 1 positional argument but 2 were given`
- **Triệu chứng:** venv OCR dựng thành công (`paddle 3.0.0 | paddleocr 3.0.3`), nhưng `PaddleOCR(...)` crash trong `prepare_common_init_args`.
- **Nguyên nhân gốc:**
  - `paddleocr 3.0.3` khai báo `paddlex` không có cận trên, nên uv lấy **paddlex 3.7.2**. API của paddlex 3.7 lệch với paddleocr 3.0.
  - Lỗi lặp lại cùng kiểu với #1, chỉ ở tầng dependency sâu hơn. Ghim package chính thôi là chưa đủ.
- **Cách sửa (commit này):**
  - Mọi venv được resolve bằng **snapshot ngày** `--exclude-newer`: OCR `2025-07-15`, LaMa `2024-07-01`, AnyText `2024-08-01`.
  - Ghim thêm `paddlex>=3.0,<3.1`.
  - Mỗi venv lưu `freeze.txt` (khóa đầy đủ) và file `.ok` chỉ được ghi khi import thành công.
  - Torch được cài riêng, không qua snapshot (index PyTorch có thể không có thời điểm upload).
- **Phát hiện kèm (vô hại):** `uv venv` cảnh báo `--system flag has no effect` vì Kaggle đặt sẵn `UV_SYSTEM_PYTHON`. Các script giờ `unset` biến này.
- **Bài học:** checklist mục 3. Thêm `00_doctor` + `scripts/kaggle_doctor.py` để phát hiện loại lỗi này **trước** khi chạy notebook thật, đúng như đề xuất của Thiết: tách cell chẩn đoán ra để không phải viết lại notebook nhiều lần.

## #4 — NB0-8 (doctor `anytext --full`), run 1 (27/11/2026): `FileDownloadError: File README.md download incomplete, content_length: None`
- **Triệu chứng:** load pipeline AnyText thất bại ngay khi tải file đầu tiên của model. Check sau đó báo `KeyError: 'pipe'`, nhưng đó chỉ là hệ quả.
- **Nguyên nhân gốc:**
  - `modelscope==1.10.0` (11/2023) là bản AnyText bắt buộc để **chạy** model, nhưng client này không còn tương thích với **server** ModelScope hiện nay: server không gửi header `content-length` nữa.
  - Đây là loại lỗi mà khóa theo ngày không chặn được, vì bên kia là một dịch vụ đang chạy, không phải package.
- **Cách sửa (commit này):**
  - `scripts/download_anytext_model.sh` tải trọng số bằng **client modelscope mới** trong venv riêng `/tmp/venv_msdl` (thử `damo/…` rồi `iic/…`, revision `v1.1.3` rồi mặc định) vào `/tmp/anytext_model`, và kiểm tra có `ms_wrapper.py` + `configuration.json`.
  - modelscope 1.10 chỉ còn **load từ thư mục local**, thông qua `scripts/anytext_loader.py`, module dùng chung cho script sinh dữ liệu và doctor.
- **Phát hiện kèm:** `setup_anytext.sh` cũ ghim các phiên bản **khác** với `environment.yaml` chính thức của AnyText (torch 2.1.2 thay vì 2.0.1, open_clip 2.0.2 thay vì 2.7.0, torchmetrics 0.6.0 thay vì 0.11.4…). Đã căn lại theo bản chính thức, khóa ngày 2024-01-15, ghim repo ở commit `3d4a260`, và bỏ các package chỉ dùng cho demo/translator.
- **Bài học:**
  - Khi tích hợp một repo bên ngoài, **đọc file environment/inference của chính repo đó** trước khi tự ghim phiên bản.
  - Tách bước *tải* (dùng client mới) khỏi bước *chạy* (dùng runtime cũ đã ghim).

## #5 — NB0-7 (doctor `anytext`), run 1 (27/11/2026): `ModuleNotFoundError: No module named 'ms_wrapper'` — lỗi của chính doctor
- **Nguyên nhân gốc:** check doctor (và `gen_anytext_findit2.py`) giả định `ms_wrapper.py` nằm trong repo GitHub của AnyText. Thực tế file này nằm trong **repo model** trên ModelScope và chỉ có sau khi tải trọng số. Môi trường không có lỗi gì.
- **Cách sửa (commit này):** thay bằng check "thư mục model có đủ `ms_wrapper.py` + `configuration.json`", và bỏ đoạn import sai trong script sinh dữ liệu.
- **Bài học:** check chẩn đoán cũng là code và cũng cần kiểm chứng. Một FAIL có thể là do giả định của check sai, không nhất thiết là môi trường lỗi.

## #6 — NB1-5, run 1 (27/11/2026): OCR toàn bộ trên CPU chạy quá lâu
- **Triệu chứng:** không có lỗi, nhưng OCR ~825 hóa đơn (`PP-OCRv5_server_det`, ảnh ~932×1697) trên 4 nhân CPU của Kaggle chậm tới mức không chấp nhận được.
- **Nguyên nhân gốc:** gói PyPI `paddlepaddle` **chỉ có CPU**. Bản GPU là gói khác, `paddlepaddle-gpu`, và bản 3.0.0 chỉ có trên index riêng của Paddle (PyPI dừng ở 2.6). Notebook 01 lại được đặt `Accelerator = None`.
- **Cách sửa (commit này):**
  - `setup_kaggle_venv.sh ocr` tự phát hiện GPU (`nvidia-smi`). Có GPU thì cài `paddlepaddle-gpu==3.0.0` từ index Paddle (thử `cu126` rồi `cu118`), **không** qua snapshot giống torch, rồi chạy phép nhân ma trận trên GPU để kiểm tra. Nếu thất bại thì tự lùi về bản CPU, không bao giờ để venv hỏng. Ép thiết bị bằng `OCR_DEVICE=cpu|gpu`. Kết quả ghi vào `.ok` (`device=`, `want=`).
  - `select_edit_regions.py --device auto|gpu:0|cpu` (mặc định auto) và in `s/receipt` + ETA mỗi 25 hóa đơn.
  - Notebook 01 chuyển sang GPU T4. Doctor kiểm tra mạng tới index Paddle và in thiết bị OCR sẽ dùng.
- **Bài học:** "ghim phiên bản" phải bao gồm cả **biến thể phần cứng** của gói (CPU/GPU là hai tên gói khác nhau). In tốc độ/ETA ngay từ đầu để phát hiện chậm sớm, thay vì đợi hết.

## #7 — NB1-5, run 2 (27/11/2026): OCR GPU xong `825/825 1.2s/receipt` nhưng cell vẫn chạy lâu trên CPU
- **Triệu chứng:** OCR trên GPU xong khoảng 17 phút, sau đó cell vẫn chạy và Kaggle chỉ thấy CPU hoạt động, không có dòng log nào.
- **Nguyên nhân gốc:**
  - Bước chọn vùng sửa (chạy CPU, đúng như thiết kế) tạo `Receipt.text_mask` cho **cả 825 hóa đơn** bằng `MaxFilter(13)` của PIL trên ảnh độ phân giải gốc.
  - Đo được: 0.7 s cho ảnh 932×1697, và **13.5 s** cho ảnh scan 7016×4961 (có trong findit2, xem log `max_side_limit`).
  - Trong khi đó mask này chỉ phục vụ Insertion, tức chỉ hóa đơn test.
- **Cách sửa (commit này):**
  - Mask được tạo lazy, và nới mỗi box thêm 6px thay vì dilation. Kết quả **giống hệt từng pixel** (đã kiểm chứng), nhưng chỉ mất ~0.007 s/ảnh.
  - In thêm `[SELECT] ...` để biết đang ở bước nào.
- **Bài học:** đo luôn cả bước "nhẹ" sau bước nặng, vì dữ liệu thật có ảnh lớn hơn median rất nhiều. Mỗi pha dài phải in log tiến độ.

## #8 — NB2-4 (smoke 10 mẫu LaMa), run 1 (27/11/2026): `CUDA out of memory. Tried to allocate 25.45 GiB`
- **Triệu chứng:** 4 mẫu đầu sinh tốt. Tới mẫu thứ 5 thì TorchScript của LaMa OOM. Cảnh báo `cudnnException ... NOT_SUPPORTED` đi kèm vô hại: cuDNN chỉ thử một plan khác.
- **Nguyên nhân gốc:**
  - Thiết kế cũ cho LaMa inpaint **cả tấm hóa đơn** ở độ phân giải gốc để có ngữ cảnh giấy.
  - findit2 có các bản scan cỡ 7016×4961 (đã thấy ở #7). Bộ nhớ của FFC/FFT tăng theo diện tích ảnh, nên cần khoảng 25 GiB, trong khi T4 chỉ có 16 GB.
  - Smoke test và doctor chỉ thử ảnh cỡ median nên không bắt được.
- **Cách sửa (commit này):**
  - LaMa chỉ inpaint một **cửa sổ ngữ cảnh**: mảnh 512 nới thêm `--context 256` px mỗi phía (tối đa 1024×1024), vẫn ở độ phân giải gốc, không resize.
  - Khi OOM thì thử lại với 128, rồi 0. Mẫu lỗi được liệt kê ở cuối, các mẫu khác chạy tiếp (trước đây một mẫu lỗi làm chết cả cell).
  - Kiểm tra thêm: mask phải nằm trọn trong crop.
  - Phát hiện kèm: venv LaMa in `want=cpu` (nhãn chỉ dành cho OCR), đã đổi thành `want=n/a`.
- **Bài học:**
  - Smoke test phải gồm **ca biên của dữ liệu** (ảnh lớn nhất), không chỉ N mẫu đầu.
  - Vòng lặp sinh dữ liệu dài phải chịu lỗi từng mẫu, không được để một mẫu làm chết cả lần chạy.

## #9 — NB0-8/NB0-9 (doctor AnyText), run 2 (27/11/2026): không có model dir + `HTTPError 操作过于频繁，请稍后再试!`
- **Triệu chứng:**
  - `model dir` FAIL ("got hub id"): script tải không tạo được `/tmp/anytext_model`.
  - `pipeline load` FAIL với mã 10013201001, nghĩa là ModelScope báo "thao tác quá thường xuyên, thử lại sau".
- **Nguyên nhân gốc:**
  1. ModelScope **giới hạn tần suất tải** với khách ẩn danh, mà IP của Kaggle dùng chung nên càng dễ bị chặn.
  2. Repo ModelScope nặng **~15 GB**, chứ không phải 5–6 GB như mình ước: 7.9 GB trong đó là model dịch zh→en, không dùng tới vì `use_translator=False`. Tải toàn bộ vừa lâu vừa sinh ra rất nhiều request.
  3. Ở chế độ `auto`, loader **lặng lẽ chuyển sang hub** khi không có thư mục local. Vì vậy lỗi gốc (tải thất bại) bị che bởi một lỗi thứ cấp (bị chặn tần suất). Đây là lỗi thiết kế của mình.
- **Cách sửa (commit này):**
  - `download_anytext_model.sh` thử theo thứ tự:
    1. Dùng bản đã có trong `/tmp/anytext_model` hoặc **dưới `/kaggle/input`**.
    2. ModelScope `v1.1.3`, **bỏ qua** `nlp_csanmt_translation_zh2en/` và `description/`, thử 3 lần với thời gian chờ tăng dần 0 / 60 / 180 s.
    3. Mirror HuggingFace `camenduru/anytext`, ghim theo commit, chỉ tải ckpt + clip + wrapper, rồi kiểm tra sha256 của ckpt. `ms_wrapper.py` lấy từ ModelScope v1.1.3 nếu tải được hai file nhỏ này, nếu không thì dùng bản cũ hơn có sẵn trên mirror.
  - `anytext_loader.resolve_model('auto')` không bao giờ chuyển sang hub nữa: không có model thì báo lỗi ngay, nói rõ cần chạy gì. Model dir được coi là đủ khi có cả ckpt và clip.
- **Bài học:**
  - Ngoài phiên bản client, dịch vụ bên ngoài còn có thể **chặn tần suất**, nên luôn cần nguồn dự phòng và cách lưu lại (Kaggle Dataset) để không phải tải lại.
  - **Không lặng lẽ chuyển sang phương án khác** khi bước trước đã lỗi, vì như vậy lỗi gốc sẽ bị che mất.
  - Kiểm tra kích thước repo trước khi ước lượng thời gian và dung lượng ổ đĩa.

## #10 — NB0-9 (doctor `anytext --full`), run 3 (27/11/2026): `ModuleNotFoundError: AnyTextPipeline: No module named 'skimage'`
- **Tiến triển:** bản sửa #9 hoạt động. Model tải về được từ ModelScope (`damo/...`), và NB0-8 cho 6 PASS / 0 FAIL.
- **Triệu chứng:** khi load pipeline thì thiếu `skimage`.
- **Nguyên nhân gốc:**
  - `cldm/recognizer.py` của AnyText import `skimage` (dùng `_umeyama`), nhưng `environment.yaml` không ghi `scikit-image`. Gói này chỉ được kéo vào **gián tiếp** qua `basicsr==1.4.2`.
  - Lúc dựng venv, mình bỏ các gói "chỉ dùng cho demo/train" (basicsr, gradio, tensorflow…) mà không kiểm tra **cây import thực tế**, nên làm rơi luôn dependency gián tiếp này.
  - Check `import modelscope.pipelines` của doctor không bắt được, vì code của AnyText chỉ được import khi load pipeline.
- **Cách sửa (commit này):**
  - Thêm `scikit-image`, `six`, `matplotlib` vào `setup_anytext.sh` (vẫn khóa theo snapshot). Tăng `deps=2` trong stamp để venv cũ tự được dựng lại.
  - Thêm `scripts/anytext_import_scan.py`: quét tĩnh bằng `ast`, không chạy code, bắt đầu từ `ms_wrapper.py` và đi theo **mọi** import cục bộ trong repo (kể cả import trong hàm). Script liệt kê mọi module bên thứ ba, rồi kiểm tra bằng `find_spec` trong chính venv.
  - Setup chạy bước quét này trước khi ghi `.ok`, và doctor có thêm check `import scan`. Thiếu module nào thì báo **tất cả cùng lúc**, kèm file import nó, thay vì mỗi lần chạy chỉ lộ ra một lỗi.
- **Bài học:** khi rút gọn danh sách package của một repo ngoài, phải **kiểm tra cây import thực tế** bằng máy, không đoán theo tên package. Gói trung gian (basicsr) có thể là thứ duy nhất kéo vào một dependency thật.

---

## #11 — NB0-5 (setup AnyText), run 4 (27/11/2026): `AttributeError: module 'open_clip' has no attribute '__version__'`
- **Triệu chứng:** mọi package đã cài xong, nhưng dòng kiểm tra cuối của `setup_anytext.sh` crash khi in `open_clip.__version__`. Do `set -e`, script dừng luôn: không ghi `.ok`, chưa chạy import scan (#10).
- **Nguyên nhân gốc:** `open_clip_torch==2.7.0` (bản ghim theo `environment.yaml`) không export `__version__` ở cấp package; chỉ các bản mới hơn mới có. Câu lệnh in version được viết theo thói quen với bản mới, chưa từng chạy với bản 2.7.0.
- **Cách sửa (commit này):**
  - Setup lấy version qua `importlib.metadata.version('<tên distribution>')` thay vì `module.__version__`.
  - `versions()` của doctor: nếu module không có `__version__` thì hỏi `importlib.metadata` (qua `packages_distributions`), không trả `?` nữa.
  - Danh sách package không đổi nên không cần tăng `deps=`. Vì `.ok` chưa được ghi, chạy lại NB0-5 sẽ cài lại (nhanh, nhờ cache của uv) rồi chạy tiếp import scan.
- **Bài học:** câu lệnh kiểm tra cũng là code. Đọc version phải qua metadata của distribution, không qua thuộc tính của module.

---

## #12 — NB0-10 (doctor `anytext --full --model input`), 28/11/2026: load AnyText từ `/kaggle/input` (chỉ đọc) — kiểm chứng, không phải lỗi
- **Câu hỏi:** model đã được lưu thành output của notebook `anytext-save` và Add Input vào notebook. Liệu modelscope 1.10 / AnyText có cần ghi vào thư mục model không? Nếu có thì sẽ crash trên `/kaggle/input`.
- **Cách kiểm:** doctor thử ghi một file (probe) vào thư mục model, rồi so danh sách file (kích thước, mtime) trước khi load và sau khi sửa xong 1 ảnh.
- **Kết quả:**
  - Probe báo `READ-ONLY (OSError: Read-only file system)`.
  - Load mất 33 s, sửa ảnh PASS (inside 19.7 vs outside 5.6). Audit báo 0 file bị ghi trong 16 file. Tổng 11 PASS / 0 FAIL.
  - **Đã chứng minh:** notebook 03 dùng thẳng bản `/kaggle/input`, không cần tải lại model và không phụ thuộc ModelScope.
- **Sửa kèm:** check import scan trước đây dò `ms_wrapper.py` theo chuỗi `--model` thô, nên khi chạy với `input` thì không tìm thấy (chỉ quét được 56 thay vì 57 file). Nay nó dùng đúng thư mục model mà `resolve_model` trả về.

---

## #13 — NB3-6 (smoke AnyText 5 mẫu), 28/11/2026: 1/5 mẫu vẽ ra chữ rác ("Micen 64" thay cho ": 08")
- **Tiến triển:** notebook 03 chạy trọn từ bản model trong `/kaggle/input` (không tải lại), tốc độ 6.3 s/ảnh, 5/5 mẫu sinh xong, 0 lỗi nặng.
- **Triệu chứng:** với mẫu `anytext_rep_test_X51006334741_02`, log in ra `Prompt: ... "：08"` (byte `EF BC 9A` = U+FF1A, dấu hai chấm **full-width**), và ảnh ra là chữ vô nghĩa "Micen 64".
- **Nguyên nhân gốc:**
  - PaddleOCR trả dấu câu full-width (`：`, `，`, ...). `mutate_digits` chỉ đổi chữ số nên giữ nguyên dấu đó trong `new_text`.
  - AnyText v1.1.3 coi `：` là glyph CJK. Đã xác minh `ms_wrapper.py` v1.1.3 không biến đổi text; dấu `：` đi nguyên vào prompt.
- **Cách sửa (commit này):** `gen_anytext_findit2.py` chuẩn hóa `unicodedata.normalize("NFKC", new_text)` trước khi tạo prompt (`：08` → `:08`), in `[norm]` cho từng mẫu bị đổi và in tổng số cuối run.
  - **Không** sửa `select_edit_regions.py`, vì như thế manifest sẽ đổi và làm lệch dữ liệu LaMa đã sinh. GT mask vẫn giữ đúng box cũ.
- **Nhận xét chất lượng 4 mẫu còn lại (contact sheet NB3-7):**
  - `2→5` và `0→9`: tự nhiên.
  - `12.19 S → 12.89S`: đúng chữ nhưng khác font (serif) và mất khoảng trắng.
  - `UD21-31/2-30 → UD81-71/9-37`: đúng chữ nhưng nhạt và mờ.
  - Nhãn (mask) của cả 5 mẫu đều đúng, vì vùng đó đều đã bị sửa. Đây là kiểu hạn chế đưa vào Error Analysis: AnyText không giữ được font của hóa đơn in nhiệt.

---

## #14 — NB4-5 (smoke SD-1.5 10 mẫu test), 29/11/2026: SD **viết lại chữ** thay vì xóa; QA mực để lọt
- **Đã chạy ổn:**
  - doctor `sd15`: 5 PASS, 4.0 s/ảnh, VRAM 2.6 GB, ngoài GT bit-exact sau khi ghép.
  - NB5 JPEG stress: 900 ảnh, verify đạt.
  - NB4: chọn vùng 800 mục, smoke 10/10 mẫu, 0 hard failure, kiểm tra cặp với LaMa 10/10.
- **Triệu chứng (contact sheet):** có 6/10 mẫu trong đó SD sinh ra **chữ/số mới, đọc được**:
  - `1.00 SR → 5.00 SR`, `3.08 → 0.80`, `169.78 → .00`, `332.30 → 0.00`;
  - `TEL: 03-3271 9872 → FAELLIZTN`, và `4.90/0.00` thành ký tự xoay ngang.
  - Chỉ 4/10 mẫu là xóa sạch.
  - Prompt "blank paper" và negative "text, digits…" gần như không có tác dụng.
- **Nguyên nhân gốc:**
  1. Với `strength=1.0`, SD bắt đầu từ nhiễu thuần. UNet inpainting 9 kênh nhìn thấy ngữ cảnh xung quanh toàn là chữ in, nên "hoàn thiện" vùng mask bằng glyph cùng phong cách. Ngữ cảnh thắng prompt.
  2. QA mực lấy mốc tham chiếu là vòng 6px quanh GT. Vòng này chứa chữ của dòng bên trên/dưới (`dark_ring` 0.13–0.26), nên ngưỡng quá lỏng và đúng các mẫu viết số bịa lại được "ok". 4 mẫu bị flag lại là những mẫu có ít mực bịa hơn.
- **Hệ quả nếu cứ chạy full:**
  - Nhãn vẫn đúng, vì vùng đó vẫn bị sửa.
  - Nhưng tập "SD-1.5 Removal" thực chất thành nửa Replacement. So sánh cặp LaMa vs SD trên cùng mask trộn lẫn hai yếu tố: kiến trúc generator **và** loại thao tác.
- **Cách sửa (commit này):**
  - `paper_prefill`: tô GT bằng trung vị màu của nửa sáng vòng 8px, cộng hạt Gaussian theo std của giấy.
  - `--strength` < 1: SD khởi tạo từ latent của tờ giấy đã tô, không phải từ nhiễu thuần. Kênh masked-image giữ nguyên ngữ cảnh. Mọi pixel GT vẫn được SD khử nhiễu và giải mã qua VAE, nên vết diffusion vẫn còn.
  - `--steps` 30: số bước thực = 30 × strength.
  - QA mực mới (`rule_ink`): chỉ đường kẻ bảng trong ảnh gốc mới được coi là mực hợp lệ. Đã thử trên ảnh tổng hợp: glyph còn sót và số bịa bị flag, đường kẻ ngang/dọc được giữ.
  - `gen_params.json` khóa cấu hình theo thư mục output. Ảnh smoke cũ (strength 1.0, không có params) sẽ làm script **dừng**, không bị trộn vào dataset.
  - NB4 thêm bước sweep `strength` 1.0/0.85/0.7/0.55 trên cùng 10 mẫu, có bảng so sánh, trước khi chạy full.
- **Kết quả sweep NB4-4 (cùng 10 mẫu test, `sweep_sheet.png`), chốt `strength = 0.55`:**

  | strength | flag | mean dark | s/ảnh | Nhìn bằng mắt |
  |---|---|---|---|---|
  | 1.0 | 7/10 | 0.078 | 13.2 | Bịa số ở 6/10 mẫu (`5.00 SR`, `0.80`, `00.00`, `FAELLIZTN`, ký tự xoay) |
  | 0.85 | 2/10 | 0.014 | 8.6 | Còn mờ `0.00` ở mẫu `…433533` |
  | 0.7 | 2/10 | 0.012 | 6.5 | Vẫn còn `0.00` mờ ở `…433533` |
  | **0.55** | **1/10** | **0.004** | **4.7** | Xóa sạch; chỉ còn vệt "2.35" rất mờ ở `…337872` (dark 0.003, dưới ngưỡng) |

  - Mẫu còn bị flag ở mọi mức strength là `…268275`. Hộp GT (dòng `BANK ACC…` + 3px) cắt vào nửa dưới dòng chữ bên trên ("Goods Sold…"), nên SD vẽ lại nửa đó thành "Gnnde Sold". Đây là giới hạn của mask chứ không phải SD bịa chữ, và nhãn vẫn đúng.
  - Không hạ strength dưới 0.55: thấp hơn nữa thì kết cấu vùng xóa sẽ chủ yếu là lớp màu+hạt giấy mình tô (thủ công), không còn là của SD. Ở 0.55, mức nhiễu ban đầu vẫn lớn, khoảng 16/30 bước khử nhiễu và VAE decode toàn vùng.
  - Đã kiểm 10 mẫu; tỷ lệ flag của 800 mẫu sẽ được đo ở lần chạy full.
- **Chạy đủ NB4-5 (strength 0.55, commit `72056da`), 29/11:**
  - 800/800 mẫu (500/100/200), 0 lỗi nặng, 0 cảnh báo.
  - Kiểm tra cặp với LaMa đạt 300/300 (val + test).
  - Phải thử lại seed ở 37 mẫu; **12 mẫu bị flag (1.5%)**: 3 test, 9 train.
  - Tốc độ 3.93 s/ảnh, tổng khoảng 52 phút.
  - Contact sheet: vùng xóa là giấy trơn, không còn số bịa nhìn thấy được.
- **NB4-7 textdemo (SD-1.5 được yêu cầu viết `new_text`, strength 1.0):**
  - SD không viết đúng được mẫu nào: hoặc để trống (`C/N No`), hoặc chữ nhòe/sai ("3.50 → 1.38", "UDON@ 44.05 → SIT2QUIN sBIE"), hoặc thành khối vô nghĩa (dãy mã vạch).
  - AnyText viết đúng phần lớn, tuy khác font.
  - Hình `sd15_textdemo/textdemo_sheet.png` dùng cho Ch.3/Ch.4.
- **Ghi cho báo cáo:** đây là bằng chứng trực tiếp cho luận điểm *Generator Training Domain*. SD-1.5 (LAION) không biết "xóa chữ khỏi hóa đơn" là gì; nó tái tạo phân phối chữ từ ngữ cảnh. Giữ ảnh contact sheet (`qa_nb4/sd15_contact_sheet.png`, bản strength 1.0) làm hình cho Ch.4.

---

## #15 — NB5-3 (JPEG stress), 29/11/2026: `[skip] sd15` nhưng vẫn Save Version (nb05-jpeg v2 thiếu SD-1.5)
- **Triệu chứng:** sau khi đã lưu nb04-sd15 v1, NB5-3 vẫn in `[skip] sd15: no sd15/test/{images,masks} under /kaggle/input`, nén xong lama + anytext rồi `[OK]`. Version 2 được lưu nhưng thiếu SD-1.5.
- **Nguyên nhân gốc:**
  - `make_jpeg_stress.py --src auto` coi mọi generator là tùy chọn, nên thiếu một bộ cũng không làm cell fail.
  - Vì sao không thấy sd15 thì chưa rõ: hoặc chưa Add Input `nb04-sd15`, hoặc version 1 của nb04 không có file output. Lần chạy tới sẽ in danh sách input để xác định.
- **Cách sửa (commit này):** thêm `--require`. NB5-3 giờ gọi `--require lama sd15 anytext`: thiếu một bộ là dừng, in danh sách input đang gắn, không ghi file nào, nên không thể Save một version thiếu.
- **Chạy lại (commit `9474bde`), 29/11:** sau khi Add Input lại nb04-sd15 v1, cả ba bộ đều được tìm thấy (`[auto] sd15: /kaggle/input/notebooks/mitepiccagole/nb04-sd15/data_synth/sd15/test`). Như vậy nb04-sd15 v1 có đủ output; lần trước chỉ là chưa gắn input. Kết quả: lama 200, sd15 200, anytext 250 (mỗi bộ có đủ images, pristine, masks ở cả QF70 và QF50), 0 lỗi, `[OK] all JPEG files verified`. Lưu thành nb05-jpeg Version 3.

---

## #16 — NB7-3..NB7-6 (TextDiffuser-2 doctor + pilot), 30/11/2026: chọn guidance 2.5 / 20 steps (kiểm chứng, không phải lỗi)
- **Doctor `td2`: 6 PASS / 0 FAIL.**
  - Tải model mất 62s (3.82 GB, ghim commit).
  - Nạp chặt bằng diffusers 0.29 gốc, không dùng fork: `conv_in (320, 9, 3, 3)`, 0 key lệch, tokenizer 51583 token, đúng bằng vocab của text encoder.
  - Prompt đúng dạng: `l25 t50 r75 b56 [T] [O] [T] [A] [L] …`.
  - Tốc độ 3.1 s/ảnh, đỉnh VRAM 2.63 GB.
  - Cảnh báo `cudnnException … CUDNN_STATUS_NOT_SUPPORTED` vô hại: cuDNN tự chuyển sang thuật toán khác.
- **Ảnh doctor** cho thấy VAE làm nhòe **toàn bộ** chữ ngoài hộp trong ảnh thô (raw). Vì vậy bắt buộc phải ghép lại vào ảnh gốc. Pipeline đã ghép, và ngoài vùng blend giữ bit-exact.
- **Pilot 12 mẫu (8 replacement + 4 insertion)**, OCR đọc lại trên ảnh gốc đạt 100% nên OCR đáng tin:

  | cấu hình (guidance, steps) | OCR khớp chính xác | CER trung bình | s/ảnh | nhận xét trên bảng |
  |---|---|---|---|---|
  | 2.5, 20 (mặc định demo TD-2) | 10/12 | 0.042 | 3.7 | nét chữ gần với chữ xung quanh nhất; 1 mẫu ra màu xanh lá, 1 mẫu ra `8..70` |
  | 2.5, 50 | 9/12 | 0.073 | 8.5 | không tốt hơn, chậm gấp 2.3 lần |
  | 7.5, 50 | 11/12 | 0.021 | 8.7 | chữ **đậm quá** và màu bão hòa (`TOTAL 34.30` ra xanh dương đậm), lệch hẳn kiểu in hóa đơn |

- **Quyết định: 2.5 / 20.**
  - Hơn kém nhau chỉ 1 mẫu trên 12, nằm trong nhiễu của mẫu nhỏ.
  - Test Set 2 cần ảnh giả **trông thật**. Cấu hình 7.5 cho chữ đậm và màu lạ, khiến ảnh giả dễ bị phát hiện chỉ vì kiểu chữ.
  - Đây là mặc định chính thức của demo inpainting TD-2, dễ bảo vệ hơn tham số tự chỉnh, và nhanh gấp 2.3 lần.
- **Ghi cho báo cáo:** trên cùng 12 mẫu, AnyText viết sai nhiều hơn TD-2 (`21/01/2016`, `BM192.51`, `$4.50`, `3 46`). Số chính thức lấy từ OCR của đủ 250 cặp sau khi chạy xong.
- **Chạy đủ (nb07-textdiffuser v1, Save & Run All):**
  - 249/250 mẫu, 3.7 s/ảnh, khoảng 15 phút. Mẫu bị bỏ là `td2_rep_test_X51008099088_03` (chữ `6×`, có dấu × ngoài ASCII). Có 5 chữ được chuẩn hóa NFKC.
  - `qa_synth`: 0 lỗi nặng; kiểm tra cặp AnyText đạt 249/249 (pristine trùng, mask TD-2 chứa mask AnyText).
  - OCR viết đúng: TD-2 69.1% (replacement 62.6%, insertion 84.0%), AnyText 40.8% (38.3% / 46.7%). Mốc OCR trên ảnh gốc là 88.5%.


## #17 — NB8-2 (release), 30/11/2026: chạy hơn 25 phút, không in gì
- **Triệu chứng:** NB8-2 chạy hơn 25 phút mà không in dòng nào, trong khi hướng dẫn ghi "~5–10 phút".
- **Nguyên nhân:**
  - Không phải lỗi tên notebook. Đường dẫn input dùng slug có gạch nối (`/kaggle/input/notebooks/mitepiccagole/nb02-lama/...`). Tên hiển thị trên giao diện có thể dùng gạch dưới, nhưng script so theo slug. Nếu lệch, script đã dừng ngay với `[STOP] attached notebook outputs ... != expected`.
  - Script chép tuần tự hàng chục nghìn file PNG (vài GB) từ `/kaggle/input`. Ổ này là ổ mạng nên mỗi file nhỏ tốn thời gian chờ.
  - Script không in tiến độ, và con số ước lượng trong hướng dẫn quá lạc quan.
- **Cách sửa (commit này):**
  - `assemble_release.py` lập danh sách trước (in `[plan] N files`), rồi chép song song bằng 16 thread, in tiến độ và ETA mỗi 2000 file.
  - Bước so file trùng cũng chạy song song.
  - Ước lượng trong NB8 sửa thành ~20–40 phút.
- **Phát hiện kèm theo:** nb04-sd15 trên Kaggle có **Version 2**, trong khi bảng phát hành ghi v1.
  - Mỹ xác nhận v1 là lần chạy bị ngắt; v2 là bản đầy đủ, và nb05-jpeg v5 cũng gắn v2.
  - `qa/sd15_report.json` của v2 khớp đúng các số đã ghi ở #14: 500/100/200, 0 lỗi, 12 flag (cùng 12 id), cặp LaMa 300/300.
  - Bảng phát hành giờ ghi **nb04-sd15 = 2**.
- **Kết quả lần chạy thử (chưa có bản sửa này):** sau ~25 phút chép xong 1.5 GB thì dừng với `[STOP] same file, different content in two notebooks: data_synth/splits/split_summary.json: nb01-prep != nb06-tsroie`.
  - Nguyên nhân: nb01 chạy split khi chưa có T-SROIE nên ghi `"tsroie": {}`, còn nb06 ghi đủ số 998/255/326. Hai bản chỉ khác ở chỗ đó. Các file danh sách (`findit2_clean_*.txt`) trùng từng byte, không bị báo.
  - Cách sửa:
    - Với file JSON, nếu một bản **chứa trọn** bản kia (giống hệt, chỉ khác ở các trường rỗng của bản kia), giữ bản đầy đủ hơn. Việc chọn này được ghi vào `RELEASE.json → resolved_duplicates`. Mọi khác biệt khác vẫn dừng.
    - Bước so file trùng chạy **trước** khi chép, nên nếu có xung đột thật thì dừng sau vài giây chứ không phải sau 25 phút. Khi dừng, script không tạo thư mục output.
- **Bài học:** kiểm tra nào rẻ thì chạy trước, việc nặng (chép dữ liệu) để sau.


## #18 — Tạo Dataset từ output nb08-release v1, 30/11/2026: `502 Server Error` (`DatasetService/CreateDataset`)
- **Triệu chứng:** *Output → New Dataset* (và cả *Datasets → New Dataset → Notebook Output Files*) báo `Non-JSON response from datasets.DatasetService/CreateDataset (502)`. Chờ hơn 30 phút không thấy dataset nào được tạo. Thử nhiều lần đều hỏng.
- **Nguyên nhân (suy đoán, không kiểm chứng được phía Kaggle):** output gồm 19,326 file lẻ (1.45 GB). Server Kaggle xử lý quá lâu nên bị hết thời gian chờ. Nội dung output không có lỗi: NB8-3 đã `[OK]` cả 19,326 file.
- **Cách sửa (commit này):** notebook mới `09_pack_release` cùng `scripts/pack_release.py`.
  - Đóng gói **đúng** output của nb08 v1 thành 2 file tar, không nén thêm và tất định (cùng input cho ra cùng tar). Kèm `TARS.sha256` và `PACK.json`.
  - Trước khi đóng gói, kiểm tra mã `RELEASE.json` (`25e3441f…`) và toàn bộ `SHA256SUMS`. Sau khi đóng gói, đọc lại từng file trong tar để so mã.
  - Dataset tạo từ output chỉ có vài file nên ổn định hơn, tải về cũng nhanh hơn.
  - Bản phát hành vẫn là nb08 v1, tar chỉ là cách vận chuyển.
- **Lưu ý:** một session nháp chạy lại NB8-2 sẽ tạo `RELEASE.json` mới (khác `created_utc`) nên mã khác. Mã chuẩn là của **Version 1** đã lưu, lấy từ tab Output.
- **Kết quả (nb09-pack v1, 30/11):** nguồn `[OK] all 19326 files match`, 2 tar (1.38 GB + 0.12 GB), mọi file trong tar khớp, `sha256sum -c TARS.sha256` OK. Tạo Dataset `difdl-synth-v2` từ output **thành công ngay lần đầu** (Dataset v1).
- **Bài học:** đừng phát hành hàng chục nghìn file lẻ qua giao diện web. Đóng gói thành ít file lớn, kèm checksum cho cả tar lẫn nội dung bên trong.

---

## Rủi ro còn mở (chưa kiểm chứng trên Kaggle)
| Rủi ro | Doctor check phát hiện | Phương án nếu FAIL |
|---|---|---|
| Ngày snapshot OCR chưa đúng (paddleocr 3.0.x / paddlex 3.0.x chưa có hoặc đã quá) | `ocr: versions`, `declared_deps`, `PaddleOCR init` | Đổi `OCR_EXCLUDE_NEWER=<ngày>` rồi chạy lại cell, không cần sửa code |
| Cả ModelScope lẫn mirror HF đều hỏng/chặn | `download_anytext_model.sh` in `[FAIL]` | Tải 1 lần ở session nào được, upload thư mục model thành Kaggle Dataset private → Add Input; `auto` tự tìm |
| `ms_wrapper.py` bản mirror HF (cũ hơn) không nhận `font_path`/`text-editing` | doctor `anytext --full` | Chạy lại lúc ModelScope hết chặn để lấy wrapper v1.1.3 (`ANYTEXT_SOURCE=modelscope`) |
| `uv` không resolve được torch khi có snapshot (lỗi "no version of torch") | build venv lama / anytext | Bỏ torch khỏi lệnh cài thứ hai trong script setup |
| Chiều của `draw_pos` (trắng/đen) | `anytext --full: text-editing` (so diff trong box với ngoài box) | `--draw-pos-format file` |
| `paddlepaddle-gpu` không cài/chạy được (index Paddle chậm/không vào được, lệch cuDNN) | NB1-2 in `[WARN] ... falling back to CPU`; doctor `net paddle_gpu_index`, `paddle_device` | Tự lùi về CPU; nếu CPU vẫn chậm, thêm `--det-model PP-OCRv5_mobile_det` vào NB1-5 |
