# Quy tắc Sử dụng Server Chung (RTX 5060 Ti 16GB — Zang & Quag)

Tài liệu quy định chuẩn vận hành khi dùng chung server **RTX 5060 Ti 16GB (Blackwell `sm_120`, CUDA 12.8)** cho nhóm **DIFDL**.

---

## 1. Năm Quy tắc Bắt buộc

1. **KHÔNG để AI / Coding Agents chạy trực tiếp vào server:**
   * Tuyệt đối không cấp SSH / remote terminal cho AI agent tự chạy lệnh trực tiếp trên server.
   * AI agent chỉ làm việc trên máy cá nhân để soạn code/đề xuất lệnh; **người dùng tự đọc kỹ, kiểm tra lại rồi tự copy-paste chạy trên server**.

2. **Chỉ được làm việc trong đúng thư mục dự án:**
   ```bash
   cd ~/workspaces/difdl_ds/DIFDL
   ```
   * Không tải dữ liệu, không tạo môi trường, không lưu checkpoint hay xả file tạm ra `$HOME` hoặc bên ngoài `~/workspaces/difdl_ds/`.
   * Khi chạy train, luôn đặt `TMPDIR=/dev/shm` để tránh làm đầy ổ hệ thống.

3. **Tuyệt đối chỉ sử dụng `conda`, KHÔNG sử dụng `pip`:**
   * Mọi thao tác kích hoạt môi trường và quản lý/cài đặt thư viện **chỉ dùng `conda`** (`conda activate`, `conda install`).
   * **Cấm dùng `pip` / `pip3` / `python -m pip`** trên server để tránh ghi đè PyTorch `cu128` (`sm_120`) hoặc gây xung đột dependency của env `difdl`.
   * Kích hoạt môi trường chính trước khi chạy:
     ```bash
     source ~/workspaces/difdl_ds/activate_difdl.sh
     # hoặc: conda activate ~/workspaces/difdl_ds/envs/difdl
     ```

4. **Bắt buộc kiểm tra GPU (`nvidia-smi`) & tiến trình trước khi chạy:**
   * Trước khi chạy bất kỳ script hay job train nào, luôn kiểm tra VRAM trống và các task đang chạy:
     ```bash
     nvidia-smi
     ps aux | grep -E "python|run_moc" | grep -v grep
     ```
   * **Không chạy đè** lên GPU khi đang có job train của người khác (dễ gây OOM cho cả 2); **tuyệt đối không `kill`** tiến trình không phải của mình.

5. **Tuân thủ khung giờ sử dụng server: `00:00 – 18:00` hàng ngày:**
   * Chỉ chạy tác vụ trong khung **00:00 – 18:00**. Sau **18:00** phải nhường server, trừ khi có xác nhận được phép chạy quá giờ.
   * **Tình trạng script chặn giờ `0h–18h`:**
     * Trước đây chỉ có 2 script gen-data (`scripts/run_server_gendata.sh` và `scripts/run_server_full_gendata.sh`) có kiểm tra giờ `18:00`; các script train (`run_moc1_finetune.py`, `run_moc2_srm.py`, `MEFNet_V1/run.py`...) **chưa có** bước chặn giờ tự động.
     * Hiện đã bổ sung script kiểm tra dùng chung **`scripts/server_guard.sh`** áp dụng cho **mọi lệnh** (chặn sai thư mục, chặn ngoài khung `00:00–18:00`, chặn `pip`, kiểm tra `nvidia-smi` & VRAM đang bị chiếm).

---

## 2. Cách dùng nhanh `scripts/server_guard.sh`

```bash
cd ~/workspaces/difdl_ds/DIFDL

# 1. Kiểm tra nhanh đủ 4 điều kiện (thư mục, khung giờ 0-18h, GPU VRAM, task đang chạy):
bash scripts/server_guard.sh --check

# 2. Bọc bất kỳ lệnh chạy/train nào qua server_guard.sh:
bash scripts/server_guard.sh -- python scripts/run_moc2_srm.py --check-only --srm-mode bgsrm

# 3. Chạy ngầm với nohup (sau khi đã pass --check):
bash scripts/server_guard.sh --check && \
nohup env TMPDIR=/dev/shm ~/workspaces/difdl_ds/envs/difdl/bin/python -u <script.py> \
  > run.log 2>&1 &
```

*(Nếu hôm nào được phép chạy quá `18:00`, chạy interactive script sẽ hỏi `[y/N]`, hoặc truyền thêm `--ignore-window`.)*
