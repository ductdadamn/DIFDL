# Codeforces Round ICCV'25 (Div. 1): Bài F. ADCD-Net

> Nguồn: *ADCD-Net: Robust Document Image Forgery Localization via Adaptive DCT Feature and Hierarchical Content Disentanglement* (Wong et al., ICCV 2025, arXiv:2507.16397v1).

```
time limit per test   : 1 lần forward
memory limit per test : 23M tham số
input                 : một ảnh tài liệu JPEG
output                : bản đồ pixel giả mạo
```

## Đề bài

Bạn nhận một ảnh chụp tài liệu, ví dụ hóa đơn. Có thể ai đó đã sửa vài ký tự trong ảnh, chẳng hạn đổi `804.17` thành `604.17`. Vùng bị sửa rất nhỏ và hòa vào nền giấy gần như đồng màu. Trước khi đến tay bạn, ảnh còn có thể bị nén JPEG nhiều lần, cắt mép, dịch vài pixel, thu nhỏ, thêm nhiễu hoặc làm mờ.

Hãy chỉ ra **từng pixel bị chỉnh sửa**.

## Input

| Ký hiệu | Kiểu | Ý nghĩa |
|---|---|---|
| `H, W` | số nguyên | Kích thước ảnh |
| `X` | `{0..255}^{H×W×3}` | Ảnh RGB sau khi giải nén |
| `X_dct` | `Z^{H×W}` | Hệ số DCT đã lượng tử hóa của kênh Y, theo khối 8×8, đọc thẳng từ bitstream JPEG. Trong code, giá trị này bị cắt bằng `np.clip(abs(dct), 0, 20)` ([src/ds.py:293](src/ds.py#L293)) |
| `X_qt` | `N^{8×8}` | Bảng lượng tử hóa lấy từ header JPEG |
| `X_bg` | `{0,1}^{H×W}` | Kết quả của OCR (CRAFT): **1 là nền, 0 là chữ**. Trong repo, `X_bg = 1 − ocr_mask` |

## Output

`Ŷ ∈ {0,1}^{H×W}`, trong đó 1 nghĩa là pixel bị sửa.

## Constraints

- Khi train, ảnh được crop 256×256 (`img_size = 256` trong [src/cfg.py:51](src/cfg.py#L51)). Khi test, mô hình chạy trên ảnh nguyên và padding trong collate.
- Số pixel giả `|{Y = 1}|` rất nhỏ so với `H·W`, nên các lớp mất cân bằng nặng.
- Ảnh test có thể bị nén JPEG 1–3 lần với `QF ≥ 75` (giao thức DocTamper).
- **Test hack:** ảnh có thể bị crop hoặc dịch `n` pixel với `n mod 8 ≠ 0`, hoặc resize 0.98. Khi đó lưới khối 8×8 bị lệch.
- **Giả định (prior):** phần lớn nền là thật, vì người sửa thường chỉ đụng vào vùng chữ mang thông tin.
- Nhãn căn lưới `s_aln ∈ {0,1}` chỉ có khi train, do bạn tự sinh bằng augmentation.

## Chấm điểm

Điểm là Pixel-F1 trên ba tập test chéo miền: `Test` (30k ảnh), `FCD` (2k), `SCD` (18k). Bài có các subtask, tương ứng Bảng 4 (ablation, AVG F1 trên 3k ảnh có distortion):

| # | Lời giải | AVG F1 |
|---|---|---|
| 1 | Chỉ dùng RGB | .602 |
| 2 | Thêm DCT, cộng thẳng vào | .661 |
| 3 | Thêm FOCAL loss (contrastive) | .682 |
| 4 | Thêm **Adaptive DCT** | .719 |
| 5 | Thêm HCD, chỉ tái tạo `X` | .715 |
| 6 | Thêm HCD, tái tạo `[X, X_dct]` | .741 |
| 7 | Thêm PPE nhưng **không có** HCD | .709 |
| 8 | **Đầy đủ** | **.750** |

## Ví dụ

```
Input  : ảnh hóa đơn, dòng "HT 804.17", chữ "8" đã bị sửa
Output : 0 0 0 0 0 0 0 0 0
         0 0 0 1 1 0 0 0 0   <- chỉ đánh dấu vùng của ký tự bị sửa
         0 0 0 1 1 0 0 0 0
         0 0 0 0 0 0 0 0 0
```
Hình 8 của paper có đúng ví dụ này.

## Note: hai cái bẫy

1. **WA với lời giải chỉ tin DCT (DTD).** Trên ảnh sạch, DTD đạt F1 = .935. Khi bị crop 2%, dịch 1 pixel hoặc resize 0.98, F1 giảm 67–73% vì thống kê DCT dựa vào việc lưới 8×8 thẳng hàng.
2. **Text–BG bias.** Chữ đen trên nền trắng có độ tương phản rất mạnh. Vì vậy, trong không gian đặc trưng, pixel của chữ thật bị kéo về gần chữ giả thay vì về gần nền thật (Hình 2e).

---

# Editorial

Kiến trúc là một U-Net gồm **một encoder và hai decoder**, cộng thêm ba kỹ thuật A, B, C dưới đây.

## A. Encoder RGB–DCT thích ứng: học khi nào nên tin DCT

- `E_rgb` là encoder Restormer, khởi tạo từ DocRes.
- `E_dct` là FPH (lấy từ DTD), nhận `(X_dct, X_qt)`.

Hai nhánh được trộn ở mỗi level `i = 1..L`:

```
F_fuse^{i+1} = f_fuse^i( F_rgb^i  +  ŝ_aln · F_dct^i )                (1)
ŝ_aln        = f_asp(F_dct^L) ∈ (0,1)    // một số vô hướng cho mỗi ảnh, dùng chung cho mọi level
L_aln        = BCE(ŝ_aln, s_aln)          // s_aln = 1 nếu lưới thẳng hàng, 0 nếu đã crop/shift/resize
```

Cách này giống MoE gating. Điểm khác là cổng `ŝ_aln` có **giám sát trực tiếp** bằng một bài toán phân loại phụ, chứ không học gián tiếp qua loss chính. Bảng 3 xác nhận `ŝ` học được tốt hơn cả khi cố định `ŝ = 0` lẫn `ŝ = 1`:
- `ŝ = 0` tốt hơn khi có noise, blur, crop, shift, resize.
- `ŝ = 1` tốt hơn khi bị downscale hoặc nén JPEG.

## B. HCD: tách nội dung khỏi vết giả

```
[F_cnt^i, F_frg^i] = f_cdm(F_fuse^i) ∈ R^{H×W×2C}     // f_cdm là một MLP ở mỗi scale  (2)
F̃_frg^i          = random_permute_spatial(F_frg^i)

L_rec = ‖[X, X_dct] − D_rec({F_cnt^i + F_frg^i})‖₁
      + ‖[X, X_dct] − D_rec({F_cnt^i + F̃_frg^i})‖₁                                    (7)
```

**Vì sao cách này hoạt động.** Giả sử `F_frg` còn mang thông tin nội dung (hình dạng chữ). Khi xáo trộn vị trí các pixel của nó, ảnh tái tạo sẽ hỏng và loss tăng. Muốn loss nhỏ, mạng buộc phải dồn toàn bộ nội dung sang `F_cnt`, khi đó `F_frg` chỉ còn vết giả.

Phải tái tạo cả `X_dct` chứ không chỉ `X` (dòng 5 so với dòng 6: .715 so với .741). Lý do là DCT cũng mang text–BG bias: nền chủ yếu chứa tần số thấp, còn chữ chứa tần số cao.

Khi inference, **bỏ `D_rec`**.

## C. PPE: lấy nền làm prototype "sạch", rồi tìm pixel khác thường

Gọi `F̂_frg^i` là output ở level `i` của decoder `D_frg`.

```
p^i       = Σ_{h,w} X_bg(h,w)·F̂^i(h,w) / Σ_{h,w} X_bg(h,w)      // masked mean trên vùng nền   (3)
S^i(h,w)  = cos( F̂^i(h,w), p^i )                                 // độ giống prototype sạch      (4)
Ŷ         = f_flh( F̂^L ⊙ f_pps(S) + f_ppb(S) )                   // điều biến FiLM: scale + bias (5)
```

Bản chất đây là phát hiện outlier so với một centroid sạch. PPE **phụ thuộc vào HCD**: nếu không có HCD (dòng 7, .709), centroid của nền bị bias nên kết quả còn kém hơn dòng 4.

## Loss tổng

```
L     = λ_aln·L_aln + λ_rec·L_rec + λ_frg·L_frg + λ_con·L_con          (6)
L_frg = λ_ce·CE(Ŷ, Y) + Lovász(Ŷ, Y)
```

`L_con` là SupCon theo FOCAL, tính trên từng level của `F̂_frg`:

```
L_con,i = Σ_{z∈Z} (−1/|P|) Σ_{p∈P} log[ exp(z·p) / Σ_{j∈{0,1}} Σ_{a∈A_j} exp(z·a) ]   (8)
```

Mỗi lớp chỉ lấy mẫu `min(n, |A_j|+1)` pixel để chống mất cân bằng và giảm chi phí.

## Pseudocode

```
solve(X, X_dct, X_qt, X_bg):
    Frgb[1..L] = E_rgb(X);   Fdct[1..L] = E_dct(X_dct, X_qt)
    s = f_asp(Fdct[L])                                  // "có nên tin DCT không?"
    for i in 1..L: Ffuse[i+1] = f_fuse[i](Frgb[i] + s * Fdct[i])
    for i:         Fcnt[i], Ffrg[i] = f_cdm(Ffuse[i])   // Fcnt chỉ dùng lúc train
    F̂[1..L] = D_frg(Ffrg)
    for i: p = masked_mean(F̂[i], X_bg); S[i] = cos(F̂[i], p)
    return argmax f_flh(F̂[L] * f_pps(S) + f_ppb(S))
```

**Độ phức tạp.** Attention của Restormer (MDTA) tính theo chiều kênh, nên chi phí là `O(HW·C²)`, tuyến tính theo số pixel. Mô hình có 23M tham số, so với 66M của DTD và 114M của CAT-Net.

## Bảng xếp hạng (Bảng 1 và Bảng 2)

| Mô hình | Test | FCD | SCD | AVG F1 |
|---|---|---|---|---|
| ADCD-Net | **.806** | .815 | .740 | **.787** |
| PS-Net | .798 | .827 | .741 | .785 |
| DTD | .792 | .816 | .754 | .778 |
| TruFor | .691 | .667 | .594 | .655 |

- Trên 1.000 ảnh sạch, tỉ lệ báo động nhầm (FAR) là **1.2%**, thấp nhất trong các mô hình được so sánh.
- Tính trung bình qua mọi loại distortion, ADCD-Net cao hơn mô hình đứng thứ hai (TruFor) **20.79%**.

---

## Ghi chú cho đồ án

- **Câu hỏi hội đồng dễ hỏi: "BG-SRM khác PPE ở đâu?"** Cả hai đều dựa trên cùng prior "nền là sạch" (`ocr_mask == 0` chính là `X_bg = 1`). Khác biệt:
  - PPE so sánh trong **không gian đặc trưng đã học**: cosine giữa từng pixel và prototype, đưa vào bước (5).
  - BG-SRM so sánh **thống kê residual tần số cao trên ảnh thô**, sau khi truncate.
  - BG-SRM cũng điều biến `feat` trước `out_head`, đúng vị trí PPE tác động trong (5). Nên viết rõ điểm này trong báo cáo để không bị coi là làm trùng.
- **Không trộn hai nhóm số liệu.** Bảng 1 trong PDF (AVG .787) dùng giao thức DocTamper. Các số `0.588 / 0.623 T-SROIE` trong `AGENTS.md` lấy từ `ADCD-Net/fig/docpro.png` (Doc Protocol 7 bộ) và không có trong bản PDF v1 này. Khi trích dẫn, cần ghi đúng nguồn của từng con số.

---

*Phạm vi: dựa trên 10 trang đầu của PDF (bài chính và references), chưa đọc phần supplementary nếu có. Các hệ số `λ` và số level `L` không có trong bài chính.*
