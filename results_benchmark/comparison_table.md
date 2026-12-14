> [!WARNING]
> **Cảnh báo bảng đợt beta `2026-12-12`:** Cột `Commercial` trong lần chạy này đã trỏ nhầm vào `inputs/` sạch (`raw/` rỗng) nên **KHÔNG hợp lệ (INVALID)** — không dùng cho báo cáo. Ngoài ra, cột `paired_crop` AUC/FPR của đợt beta bị ảnh hưởng bởi lỗi OCR mask đã vá ngày `14/12` (Pixel-F1/IoU ảnh giả & `FPR-183` không bị ảnh hưởng).

| Model | Seen: T-SROIE (F1 / IoU) | Seen: LaMa + SD-1.5 (F1 / IoU) | Unseen: AnyText (F1 / IoU) | Unseen: TextDiffuser (F1 / IoU) | Wild: Commercial (INVALID — beta) | 183 Clean (FPR ↓) | QF70 Seen1P / Unseen / T-SROIE2P (F1) | QF50 Seen1P / Unseen / T-SROIE2P (F1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| trufor | 0.5170 / 0.4108 | 0.5021 / 0.4057 | 0.6840 / 0.5464 | 0.6929 / 0.5532 | INVALID (beta) | 0.5847 (n=183) | 0.0979 / 0.1880 / 0.3161 | 0.0862 / 0.1854 / 0.3137 |
| dtd | 0.4946 / 0.4103 | 0.3741 / 0.3058 | 0.8094 / 0.7065 | 0.7292 / 0.6285 | INVALID (beta) | 1.0000 (n=183) | 0.0177 / 0.2910 / 0.3519 | 0.0172 / 0.2505 / 0.2971 |
| adcdnet | 0.6196 / 0.5276 | 0.1596 / 0.1270 | 0.6383 / 0.5578 | 0.4891 / 0.4129 | INVALID (beta) | 0.4044 (n=183) | 0.0352 / 0.4188 / 0.5098 | 0.0269 / 0.3732 / 0.4938 |
| moc1 | 0.8736 / 0.7957 | 0.9291 / 0.8832 | 0.8665 / 0.7788 | 0.8063 / 0.7240 | INVALID (beta) | 0.5956 (n=183) | 0.8277 / 0.6971 / 0.8467 | 0.7321 / 0.6142 / 0.8096 |
| moc2a_vanilla | 0.8783 / 0.8010 | 0.9281 / 0.8820 | 0.8665 / 0.7794 | 0.8092 / 0.7282 | INVALID (beta) | 0.6230 (n=183) | 0.8253 / 0.6993 / 0.8442 | 0.7338 / 0.6174 / 0.8054 |
| moc2b_bgsrm | 0.8780 / 0.7999 | 0.9258 / 0.8796 | 0.8695 / 0.7854 | 0.8071 / 0.7266 | INVALID (beta) | 0.3770 (n=183) | 0.8257 / 0.7052 / 0.8504 | 0.7356 / 0.6229 / 0.8091 |
