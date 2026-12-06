# Chương 3 — Cơ chế chống bão hòa (Saturation Guard) trong BG-SRM

*Bản nháp cho Chương 3 (kiến trúc BG-SRM). Code: `src/model/srm.py`, test: `scripts/verify_bgsrm.py` (`test_physics`), PR #9. Các chỗ `[...]` cần điền sau khi đo trên server.*

---

### 3.x.y. Cơ chế chống bão hòa (Saturation Guard) trong BG-SRM

**Bối cảnh.** Nhánh BG-SRM đo độ lệch nhiễu tần số cao của từng vùng so với nền giấy của chính tờ hóa đơn. Gọi $g \in [0,255]$ là kênh độ sáng của ảnh đầu vào và $K_k$ là ba bộ lọc SRM. Residual sau khi cắt ngưỡng là $R_k = \operatorname{clip}(K_k * g, -T, T)$ với $T = 3$. Gọi $v_{\text{loc}}(p)$ là phương sai cục bộ của $R$ trong cửa sổ $9\times9$ quanh pixel $p$, và $v_{\text{bg}}$ là trung bình của $v_{\text{loc}}$ trên vùng nền $\mathcal{B} = \{p : \text{ocr\_mask}(p) = 0\}$. Độ lệch nhiễu so với nền được tính bằng

$$
d(p) = \operatorname{clip}\!\left(\log\frac{\sqrt{v_{\text{loc}}(p)+\varepsilon}+\delta}{\sqrt{v_{\text{bg}}+\varepsilon}+\delta},\,-3,\,3\right).
$$

Giá trị $d < 0$ biểu thị một vùng mịn bất thường so với giấy, là dấu hiệu đặc trưng của inpainting (LaMa, SD-1.5) khi xóa chữ. Giá trị $d > 0$ biểu thị một vùng nhiễu bất thường.

**Vấn đề.** Công thức trên ngầm giả định rằng mọi pixel đều mang thông tin về hạt nhiễu giấy. Giả định này sai ở các pixel bị **cắt bão hòa**: mực in nhiệt quá đậm bị cắt về 0, hoặc nền giấy bị máy quét làm cháy sáng về 255. Tại các vùng này, nhiễu cảm biến và hạt giấy bị xóa hoàn toàn bởi giới hạn của thang giá trị, nên $v_{\text{loc}} \approx 0$ và $d \approx -3$. Đây cũng chính là giá trị của một vùng bị AI làm mịn. Nói cách khác, vùng bão hòa **thật** sinh ra đúng chữ ký của vùng **giả mạo**. Thực nghiệm trên ảnh tổng hợp cho thấy ba trường hợp gần như không phân biệt được (Bảng 3.y, cột "Trước").

**Giải pháp.** Gọi $s(p) = \mathbb{1}[g(p) \le 2 \,\lor\, g(p) \ge 253]$ là chỉ báo bão hòa, và $\rho(p)$ là tỉ lệ pixel bão hòa trong cửa sổ $9\times9$ quanh $p$. Một pixel được coi là **đo được nhiễu** khi $V(p) = \mathbb{1}[\rho(p) < 0.5]$. Nhánh BG-SRM được sửa ở hai điểm:

1. **Đầu ra:** $d'(p) = V(p)\cdot d(p)$. Vùng không đo được nhiễu nhận giá trị 0, trùng với giá trị của nền giấy bình thường. Vùng đó do vậy được xử lý như "không có bằng chứng bất thường", thay vì "có bằng chứng giả mạo".
2. **Tham chiếu:** $v_{\text{bg}}$ chỉ lấy trung bình trên $\mathcal{B} \cap \{V = 1\}$. Nhờ đó, một nền giấy bị cháy sáng một phần không kéo độ nhiễu tham chiếu về 0. Nếu toàn bộ nền bị cháy sáng, tham chiếu lùi về tập mọi pixel đo được nhiễu.

Ngưỡng $\rho < 0.5$ được chọn để nét chữ mảnh bị cắt bão hòa (1–2 px) không làm mất hiệu lực cả cửa sổ. Thông tin ở viền chữ bình thường vì vậy được giữ nguyên; chỉ các mảng bão hòa lớn mới bị loại.

**Tính chất.** Cơ chế này không thêm tham số học được: nhánh BG-SRM vẫn có 1.425 tham số và nhánh Vanilla SRM có 993. Cơ chế cũng không làm thay đổi phép điều biến khởi tạo bằng 0, nên ở bước khởi đầu mô hình vẫn trùng từng bit với ADCD-Net gốc. Biến thể Vanilla SRM (Mốc 2a) không bị thay đổi, vì nó không có bước so sánh với nền. Do đó ablation Mốc 2a và Mốc 2b vẫn chỉ khác nhau đúng ở thành phần đối chiếu với nền giấy.

**Bảng 3.y.** Giá trị $d$ trung bình theo vùng, trên cùng một ảnh tổng hợp $128\times128$ (nhiễu giấy $\sigma = 1.2$, seed 7; đúng ảnh của `test_physics`).

| Vùng | Trước | Sau |
|---|---|---|
| Nền giấy | +0.08 | +0.06 |
| Mực bị cắt về 0 | −2.92 | 0.00 |
| Giấy cháy sáng 255 | −2.92 | 0.00 |
| Vùng AI làm mịn (phẳng, không bão hòa) | −3.00 | −3.00 |

Sau khi sửa, tín hiệu của vùng AI làm mịn được giữ nguyên, còn hai trường hợp bão hòa thật không còn bị nhầm với nó. Trên dữ liệu thật, tỉ lệ pixel bão hòa sau nén JPEG (QF 65) là `[… % mực, … % giấy, đo trên … ảnh LaMa/T-SROIE val]`.

**Giới hạn.** Một vùng sửa nằm trọn trong vùng bão hòa, ví dụ xóa chữ trên nền đã cháy sáng hoàn toàn, sẽ không được BG-SRM phát hiện. Đây không phải điểm yếu riêng của phương pháp: vùng đó về mặt vật lý không còn chứa thông tin nhiễu để khai thác. Các nhánh RGB và DCT của ADCD-Net vẫn hoạt động ở vùng này. Ảnh hưởng định lượng của cơ chế lên kết quả cuối cùng được trình bày trong `[Mục 4.x — Ablation Mốc 2]`.
