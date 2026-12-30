# Hướng dẫn Viết & Biên dịch Báo cáo DIFDL (`report/`)

Thư mục này chứa mã nguồn **Báo cáo LaTeX 5 chương** của đồ án nhóm DIFDL.

- **Ngôn ngữ báo cáo:** **100% tiếng Anh** (chuẩn `pdfLaTeX` + `natbib`/`unsrtnat`).
- **Hạn nộp chính thức:** **12/01/2027**.
- **Nhánh Git làm việc:** **`report`** (tách từ `main` tại tag **`v1.0-freeze`**).
- **Nguồn số liệu đóng băng:** Benchmark chính thức **`results_benchmark/`** (commit **`1e73038`**). **Tuyệt đối không dùng** số cũ từ đợt `beta 2026-12-12`.

---

## 1. Quy trình Git nhanh (tránh conflict cho 7 người)

```bash
# Lần đầu kéo nhánh report về máy
git fetch origin
git switch report              # hoặc: git checkout -b report origin/report

# Trước mỗi lần bắt đầu viết hoặc trước khi push
git pull --rebase origin report

# Sau khi sửa XONG đúng file của mình
git add report/sections/<file_cua_ban>.tex   # hoặc file hình trong report/figures/
git commit -m "docs(report): <mo ta ngan gon>"
git push origin report
```

**3 nguyên tắc tránh xung đột:**
1. **Chỉ sửa file được phân công** (xem Mục 3 bên dưới). Không tự chỉnh `main.tex` hoặc `preamble.tex` — nếu cần thêm gói/macro, nhắn **Viết** cập nhật chung.
2. **Không commit file build hay file tạm LaTeX** (`build/`, `*.aux`, `*.log`, `*.pdf`, ...) — đã cấu hình sẵn trong `report/.gitignore`.
3. **Đồng bộ VN–Pháp (Kiều — CET, chậm hơn VN 6h):** tài liệu cần Kiều review gửi trước **15:00 VN (9:00 CET)**; họp Sync cố định **20:30 VN (14:30 CET) Thứ 4 & Chủ nhật**.

---

## 2. Hướng dẫn Set up Môi trường & Biên dịch

Chọn **1 trong 3 cách** phù hợp với máy của bạn:

### Cách 1 — Overleaf (khuyên dùng cho laptop văn phòng, không cần cài gì)
1. Tạo project trống trên Overleaf, upload (hoặc đồng bộ Git) toàn bộ nội dung bên trong thư mục **`report/`**.
2. Vào **Menu** (góc trên trái):
   - **Compiler:** `pdfLaTeX`
   - **Main document:** `main.tex`
3. Nhấn **Recompile** để xuất PDF.
4. Khi gửi nội dung về GitHub, nhớ chép đúng file `.tex` / hình trong `figures/` đã sửa rồi commit lên nhánh `report`.

### Cách 2 — Local trên Windows (VS Code + MiKTeX)
1. Cài **MiKTeX** từ https://miktex.org/download. Trong MiKTeX Console → *Settings*, bật:
   - *Install missing packages on-the-fly:* **Always** (hoặc **Yes**).
2. *(Nếu muốn chạy `latexmk`)* cài thêm **Strawberry Perl** (https://strawberryperl.com/).
3. Trong VS Code, cài extension **LaTeX Workshop** (`James-Yu.latex-workshop`).
4. Mở thư mục `report/` và biên dịch `main.tex` (nút Build của LaTeX Workshop hoặc lệnh ở Mục 2.4). File PDF đầu ra nằm ở `report/build/main.pdf`.

### Cách 3 — Local trên Linux / macOS

**Ubuntu / Debian (có `sudo`):**
```bash
sudo apt update
sudo apt install -y texlive-latex-base texlive-latex-recommended \
  texlive-latex-extra texlive-fonts-recommended texlive-science \
  texlive-pictures latexmk
```

**Linux không cần `sudo` — TinyTeX (cách đã kiểm chứng chạy sạch trên máy Viết):**
```bash
# 1. Cài TinyTeX vào ~/.TinyTeX
curl -sL "https://yihui.org/tinytex/install-bin-unix.sh" | sh

# 2. Thêm vào PATH (thêm dòng này vào ~/.bashrc nếu chưa có)
export PATH="$HOME/.TinyTeX/bin/x86_64-linux:$PATH"

# 3. Cập nhật tlmgr và cài đủ các gói dự án đang dùng
tlmgr update --self
tlmgr install setspace caption booktabs multirow makecell titlesec \
  fancyhdr enumitem algorithms algorithmicx listings natbib cleveref \
  xcolor hyperref pgf siunitx threeparttable mathtools tools grfext
```

**macOS (Homebrew):**
```bash
brew install --cask mactex-no-gui
# Hoặc bản nhẹ basictex rồi chạy:
# sudo tlmgr update --self && sudo tlmgr install setspace caption booktabs multirow makecell titlesec fancyhdr enumitem algorithms algorithmicx listings natbib cleveref xcolor hyperref pgf siunitx threeparttable mathtools tools grfext latexmk
```

### 2.4. Lệnh biên dịch chuẩn (cấu hình sẵn trong `.latexmkrc`)
```bash
cd report

# Biên dịch đầy đủ (tự chạy pdflatex + bibtex tới khi ổn định)
latexmk -pdf main.tex          # Kết quả: report/build/main.pdf

# Ép biên dịch lại từ đầu nếu bị kẹt cache sau khi sửa lỗi
latexmk -pdf -g main.tex

# Xóa toàn bộ file tạm trong build/
latexmk -C
```

> Lưu ý: Trước khi xuất PDF nộp chính thức (`12/01/2027`), **Viết** sẽ tắt các ghi chú `[TODO: ...]` bằng cách bỏ comment dòng `\newcommand{\todo}[1]{}` trong `preamble.tex` sau khi mọi phần đã hoàn tất.

---

## 3. Cấu trúc Thư mục & Phân công 7 Thành viên

```text
report/
├── .gitignore                          # Bỏ qua build/, *.aux, *.log, main.pdf, ...
├── .latexmkrc                          # Cấu hình pdflatex + bibtex (output vào build/)
├── README.md                           # File hướng dẫn này
├── main.tex                            # File tổng liên kết \input (Viết)
├── preamble.tex                        # Gói LaTeX, căn lề, style, macro (Viết)
├── references.bib                      # Tài liệu tham khảo chung (kiểm tra % VERIFY:)
├── figures/                            # Hình 300 DPI PNG / PDF vector (Mỹ + Zam)
│   ├── moc0_curves_report.png          # Đã chép từ reproduce_adcd/
│   ├── moc1_curves_report.png          # Đã chép từ results_moc1/
│   └── moc2_ablation_report.png        # Đã chép từ results_moc2/
├── frontmatter/
│   ├── titlepage.tex                   # Trang bìa (placeholder — cấu hình sau)
│   ├── acknowledgements.tex            # Lời cảm ơn (Viết)
│   ├── abstract.tex                    # Abstract hoàn chỉnh (Viết)
│   └── acronyms.tex                    # Danh mục từ viết tắt & ký hiệu (Viết)
└── sections/
    ├── ch1_introduction.tex            # Ch.1 Introduction
    ├── ch2_background.tex              # Ch.2 Background & Related Work
    ├── ch3_methodology.tex             # Wrapper Ch.3 (chỉ \input, không viết text ở đây)
    ├── ch3_1_dataset.tex               # 3.1 Multi-Generator Dataset & Split Protocol
    ├── ch3_2_baseline_fixes.tex        # 3.2 Data Adaptation & 4 Bug Fixes
    ├── ch3_3_bgsrm.tex                 # 3.3 BG-SRM & Saturation Guard
    ├── ch4_experiments.tex             # Wrapper Ch.4 (chỉ \input, không viết text ở đây)
    ├── ch4_1_setup_repro.tex           # 4.1 Setup, Protocol & M0/M1 Curves
    ├── ch4_2_benchmark.tex             # 4.2 Official 8-Model Benchmark (1e73038)
    ├── ch4_3_ablation_stress.tex       # 4.3 Ablation & JPEG Stress (QF70/50)
    ├── ch4_4_commercial_qual.tex       # 4.4 Commercial AI, Visuals & Error Analysis
    ├── ch4_5_mefnet_comparison.tex     # 4.5 Auxiliary MEF-Net Comparison (0.5–1 trang)
    ├── ch5_conclusion.tex              # Ch.5 Conclusion, Limitations & Future Work
    └── appendix.tex                    # Phụ lục A/B/C
```

| Thành viên | File phụ trách chính | Nguồn tham chiếu bắt buộc |
| :--- | :--- | :--- |
| **Viết** *(PM & Report Lead)* | `main.tex`, `preamble.tex`, `frontmatter/{acknowledgements,abstract,acronyms}.tex`, `ch1`, `ch3_2`, `ch4_2`, `ch4_3`, `ch4_5`, `ch5`, `appendix.tex` | `results_benchmark/`, `results_moc1/`, `results_moc2/`, `src/` |
| **Kiều** *(Academic Advisor)* | `sections/ch2_background.tex`, phần Error Analysis trong `ch4_4_commercial_qual.tex`, review học thuật chéo | `ADCD-Net/README.md`, `results_benchmark/error_cases.csv`, `MASTER_PLAN.md` |
| **Quag** | `sections/ch3_2_baseline_fixes.tex`, `sections/ch3_3_bgsrm.tex`, `sections/ch4_5_mefnet_comparison.tex` | `src/model/{srm,model}.py`, `src/loss/lovasz_loss.py`, `results_mef/final/` *(check `origin/Zang` `711dd40`/`2eff0ba` nếu trích V4 CNF)* |
| **Mỹ** | `sections/ch3_1_dataset.tex`, hình 300 DPI vào `report/figures/` & chèn vào `ch4_4_commercial_qual.tex` | `docs/DATA_SYNTH.md`, `docs/DATASET_RELEASE.md`, `forensic_maps` |
| **Thiết** | Phần `commercial-test-v2` trong `ch3_1_dataset.tex` & `ch4_4_commercial_qual.tex`, rà soát chính tả/trình bày | `results_benchmark/summary_commercial.csv`, `test_set_metadata_summary.csv` |
| **Zang** | `sections/ch4_1_setup_repro.tex`, Phụ lục A (`appendix.tex`) | `reproduce_adcd/`, `results_moc1/`, `results_moc2/` |
| **Zam** | Bảng số liệu & phân tích trong `ch4_1`, `ch4_2`, `ch4_3`, Phụ lục B (`appendix.tex`) | `results_benchmark/` (**chỉ commit `1e73038`**) |
| *Phụ trách bìa (cấu hình sau)* | `frontmatter/titlepage.tex` | Chỉ sửa file này, không cần đụng `main.tex` |

---

## 4. Quy ước Viết LaTeX & Xử lý Lỗi Thường gặp

### 4.1. Bộ Macro bắt buộc dùng (định nghĩa trong `preamble.tex`)
- **Mô hình / Module:** `\adcdnet`, `\bgsrm`, `\vanillasrm`, `\satguard`, `\trufor`, `\dtd`, `\catnet`, `\ffdn`, `\mefnet`, `\docres`, `\fph`, `\hcd`, `\ppe`
- **Dataset / Generator:** `\doctamper`, `\tsroie`, `\findit`, `\lama`, `\sdonefive`, `\anytext`, `\tdtwo`
- **Ký hiệu toán học:** `\taufull`, `\taucrop`, `\ocrmask`, `\muloc`, `\vloc`, `\vbg`, `\qf`
- **Ghi chú nháp:** `\todo{noi dung can bo sung}`

### 4.2. Hình ảnh, Trích dẫn & Tham chiếu chéo
- **Hình ảnh:** lưu trong `report/figures/` (ưu tiên PNG **300 DPI** hoặc PDF vector). Trong LaTeX chỉ cần ghi tên file (không cần `figures/` vì đã đặt `\graphicspath{{figures/}}`):
  ```latex
  \includegraphics[width=0.92\linewidth]{ten_hinh.png}
  ```
- **Trích dẫn:** dùng `\citep{key}` (trong ngoặc) hoặc `\citet{key}` (làm chủ ngữ). Khóa lấy trong `references.bib`.
- **Tham chiếu chéo:** dùng `\cref{fig:...}`, `\cref{tab:...}`, `\cref{sec:...}`, `\cref{ch:...}`.

### 4.3. 4 lỗi LaTeX hay gặp (đã test thật & cần tránh)
1. **Không gõ tiếng Việt có dấu ngoài comment `%`:** `pdflatex` đang cấu hình font tiếng Anh (`T1`). Nếu gõ `Mỹ`, `Kiều`, `Thiết` trong nội dung hoặc `\todo{...}` sẽ báo lỗi `Unicode character ... not set up for use with LaTeX`. Viết tên không dấu (`My`, `Kieu`, `Thiet`) trong text/TODO hoặc đặt trong dòng comment `%`.
2. **Dấu `[` ngay sau `\\` trong bảng:** LaTeX sẽ hiểu `[...]` là tham số khoảng cách dòng và crash `Missing number, treated as zero`. Luôn bọc ngoặc nhọn: `{[Student 2]} & {[ID]} \\`.
3. **Công thức toán hoặc ký tự đặc biệt trong `\section` / `\subsection`:** dùng `\texorpdfstring{...}{...}` để không gây warning bookmark PDF. Ví dụ:
   ```latex
   \subsection{JPEG Stress Testing \texorpdfstring{($\qf\,70$ and $\qf\,50$)}{(QF 70 and QF 50)}}
   ```
4. **Escape ký tự đặc biệt:** luôn viết `\%`, `\&`, `\_` trong văn bản thường (trừ bên trong `\texttt{}` hay math mode thì vẫn cần `\_`).

---

## 5. Quy tắc Số liệu & Checklist Góp ý GVHD (21/12)

Trước khi chốt bất kỳ mục nào, đối chiếu đủ 6 điểm sau:

1. **Chỉ dùng số liệu `results_benchmark/` (commit `1e73038`):** tuyệt đối không trích số cũ từ đợt `beta 2026-12-12`.
2. **Văn phong học thuật tự nhiên:** viết rõ ràng, trực diện, tránh lối viết phô trương/rập khuôn kiểu AI; mọi giải thích kỹ thuật phải sát mã nguồn để cả 7 người hiểu sâu và bảo vệ miệng được.
3. **Bắt buộc giải thích *"Zero-shot có Unseen > Seen"* (Mục 4.2):** nêu đủ 3 nguyên nhân đo được (ZS chưa thấy cả 5 tập; Seen chứa 400 mẫu `Removal` là điểm mù của ZS; chênh kích thước mask & JPEG QF95 vs PNG) kèm bằng chứng đảo chiều `T-SROIE > AnyText > TD-2` dưới nén `QF70`.
4. **Định vị đúng `MEF-Net` (Mục 4.5):** gói gọn **0.5–1 trang phụ trợ cuối Ch.4** để trả lời câu hỏi *"why not build a receipt specialist to compare?"*. Gọi chính xác là **mô hình chuyên biệt hóa đơn dùng backbone ImageNet (`ConvNeXt-Tiny`) không qua pretraining pháp y `DocTamperV1`** — **không** gọi là *"from scratch"*. Kiểm tra `origin/Zang` (`711dd40` / `2eff0ba`) trước khi trích số V4 CNF.
5. **Công thức & Limitations trung thực (Ch.3 & Ch.5):**
   - Trong `src/model/srm.py`, gọi đúng là **độ phân tán cục bộ** $\mathrm{AvgPool}_{9\times 9}((r - \mu_{\mathrm{loc}})^2)$ tính ở `float32` (không gọi là *conventional local variance*).
   - Ghi rõ `\bgsrm` + truncation $[-3,+3]$ + `ocr_mask == 0` **hạn chế mạnh** (*strongly suppresses*), không triệt tiêu tuyệt đối đáp ứng biên chữ.
   - Nêu đầy đủ giới hạn: `Commercial Full-page` (`AUC 0.20–0.64`), confounding generator–thao tác ở tập Train, ablation `single-seed = 42`, chênh `+432 params` so với `Vanilla SRM`, nhạy `Uneven illumination`.
   - Không gọi tập Test là *"untouched holdout"* và không tuyên bố *"zero data leakage tuyệt đối"* — ghi chuẩn: *"no `source_id` overlap was detected across our split checks"*.
6. **Kiểm tra tài liệu tham khảo:** xác minh lại 2 mục đánh dấu `% VERIFY:` trong `references.bib` (`vanderlinden2023finditagain`, `tsroie_docprotocol`) từ PDF/nguồn gốc trước khi nộp.
