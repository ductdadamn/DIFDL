# Phát hành dữ liệu tổng hợp thành Kaggle Dataset private (và dùng trên server)

**Vì sao làm vậy:**
- Lệnh `kaggle kernels output` luôn lấy **version mới nhất** của notebook. Ai đó lỡ chạy lại notebook là dữ liệu tải về đổi theo mà không ai biết.
- Một **Dataset** gom đủ mọi thứ vào một chỗ, có version, share được cho từng người và tải bằng API.
- File `SHA256SUMS` đi kèm cho phép mọi máy kiểm tra mình đang dùng **đúng** từng byte của bản phát hành.

Bản phát hành **không bao giờ bị sửa**. Muốn thay đổi thì tạo bản mới (`difdl-synth-v3`), kèm ghi chú thay đổi.

## A. Mỹ: tạo bản phát hành (làm 1 lần sau khi nb07 xong)

1. **Chuẩn bị.** Cập nhật bảng phát hành trong [DATA_SYNTH.md](DATA_SYNTH.md): đủ nb01–nb07, mỗi notebook một số version.
2. **Import notebook.** Import `notebooks/kaggle/08_release.ipynb`, đặt tên `nb08-release`. Settings: Accelerator = None, Internet = On.
3. **Add Input** (*Your Work → Notebooks*): nb01-prep, nb02-lama, nb03-anytext, nb04-sd15, nb05-jpeg, nb06-tsroie, nb07-textdiffuser.
   - Ở khung **Input** bên phải, xem version của từng notebook, phải trùng với bảng.
   - Không thêm dataset findit2 hay T-SROIE gốc vào notebook này.
4. **Điền version** vào `VERSIONS` ở **NB8-2** cho trùng bảng.
5. **Chạy** NB8-1, NB8-2, NB8-3.
   - NB8-2 **dừng** nếu thiếu hoặc thừa notebook, hoặc nếu hai notebook cho ra cùng một file mà nội dung khác nhau.
   - NB8-3 phải in `[OK] all … files match`.
6. **Lưu.** Bấm Save Version → Save & Run All.
7. **Đóng gói thành .tar (notebook 09).** Tạo Dataset trực tiếp từ output nb08 (19k file lẻ) **thất bại**: lỗi 502 nhiều lần, xem KAGGLE_RUN_LOG #18. Vì vậy:
   - Import `notebooks/kaggle/09_pack_release.ipynb`, đặt tên `nb09-pack`. Settings: Accelerator = None, Internet = On.
   - Add Input **đúng 1** notebook: `nb08-release` **Version 1**.
   - Chạy NB9-1, NB9-2, NB9-3, rồi Save Version → Save & Run All.
     - NB9-2 kiểm tra mã `RELEASE.json` (phải là `25e3441f…`) và toàn bộ `SHA256SUMS` của nb08 trước khi đóng gói. Sau khi đóng gói, nó đọc lại từng file trong tar để so mã.
     - NB9-3 phải in `... .tar: OK` cho cả hai tar.
   - Mở trang `nb09-pack`, đúng version vừa lưu, chọn tab **Output**, bấm **New Dataset**. Nếu không thấy: *Datasets → New Dataset → Notebook Output Files → nb09-pack*.
   - Đặt tên `difdl-synth-v2`, chế độ **Private**, **tắt** tự cập nhật nếu có tùy chọn đó.
   - Output chỉ có 2 tar và vài file nhỏ. Nếu *vẫn* 502: tải các file trong tab Output về máy, rồi *Datasets → New Dataset → upload file* (khoảng 1.5 GB).
8. **Share.** Trong trang Dataset, chọn *Settings → Sharing*, thêm tài khoản Kaggle của Viết, Quag, Zang, Zam, chọn quyền **Can view**.
9. **Ghi lại** vào bảng trong DATA_SYNTH.md: tên dataset, version của dataset, và dòng `SHA256SUMS` của `RELEASE.json`.
   - Lệnh lấy dòng đó: `grep RELEASE.json SHA256SUMS`.
   - Báo cho cả nhóm. Đánh dấu `[x]` cho mục tương ứng trong [TEAM_NOTES.md](TEAM_NOTES.md).

**Không public dataset:** dữ liệu chứa ảnh hóa đơn thật (findit2/SROIE) và T-SROIE, quyền phân phối lại chưa rõ. Test Set 2 cũng phải giữ kín đến khi đánh giá xong.

## B. Đồng đội: tải về server và kiểm tra

Cần: API token của **chính mình** đặt ở `~/.kaggle/kaggle.json` (quyền `600`), và đã được share dataset.

```bash
pip install kaggle
kaggle datasets download mitepiccagole/difdl-synth-v2 -p /data/difdl/dl --unzip
cd /data/difdl/dl && sha256sum -c TARS.sha256                 # 2 tar: OK
for t in difdl-synth-v2.*.tar; do tar -xf "$t" -C /data/difdl; done
grep RELEASE.json /data/difdl/difdl-synth-v2/SHA256SUMS       # phải là 25e3441f... (bảng DATA_SYNTH.md)
cd /path/to/DIFDL && python scripts/data_checksums.py verify /data/difdl/difdl-synth-v2
#  -> [OK] all N files match ...   (hoặc trên Linux: cd /data/difdl/difdl-synth-v2 && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w /data/difdl/difdl-synth-v2     # chỉ đọc: không ai lỡ ghi đè
rm -r /data/difdl/dl                         # tar không cần nữa (tùy)
```

- Nếu báo `[FAIL]`, có thể do tải thiếu, giải nén lỗi, hoặc tải nhầm version: **đừng dùng**. Tải lại, rồi báo Mỹ.
- Lệnh `download` lấy version mới nhất của dataset. Bản phát hành không đổi nên không sao; nhưng nếu sau này có v3 thì so `RELEASE.json` để biết mình đang có bản nào.
- Gặp lỗi `403` hoặc `404`: kiểm tra mình đã được share chưa, và `kaggle.json` có đúng là token của tài khoản được share không.

## C. Bên trong bản phát hành

```
Dataset `difdl-synth-v2`: difdl-synth-v2.data_synth.tar, difdl-synth-v2.data_synth_stress.tar,
  RELEASE.json, SHA256SUMS, SHA256SUMS.stats.json (bản đọc nhanh), TARS.sha256, PACK.json
Sau khi giải nén:
difdl-synth-v2/
  RELEASE.json        tên, ngày, commit, mỗi thư mục lấy từ notebook nào + version
  SHA256SUMS          sha256 từng file (định dạng sha256sum)
  SHA256SUMS.stats.json   số file + dung lượng theo thư mục
  data_synth/         lama/ sd15/ anytext/ textdiffuser/ tsroie/ sd15_textdemo/ splits/ qa/ manifest_*.jsonl
  data_synth_stress/  <gen>/test_qf{70,50}/ + stress_manifest.json
```

- **Quy tắc dùng** (cái nào để train, cái nào chỉ để test, ghép cặp, pristine, ngưỡng mask): xem [DATA_SYNTH.md](DATA_SYNTH.md) và [TEAM_NOTES.md](TEAM_NOTES.md).
- **Không có trong bản phát hành:** `ocr_cache/`, vì nó chỉ dùng khi chạy lại nb01. Nếu cần thì thêm `--with-ocr-cache` vào NB8-2.
