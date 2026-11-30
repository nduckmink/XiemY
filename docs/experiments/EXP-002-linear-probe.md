# EXP-002: Linear probe (dạy thêm lớp phân loại nhỏ)

- **Ngày:** 2026-11-30 (đã chạy trên Kaggle CPU, 5.997 ảnh: 4.799 dạy, 1.198 kiểm tra)
- **Câu hỏi:** Q2, nấc B (xem [step-0](../decisions/step-0.md) và [EXP-001](EXP-001-attr-zeroshot.md))
- **Giả thuyết:** giữ nguyên model, chỉ dạy một lớp phân loại nhỏ trên "dấu vân tay ảnh" (embedding) là đủ đưa FashionCLIP lên đích: loại đồ ≥ 0,90; màu ≥ 0,75; họa tiết, phong cách ≥ 0,65, mà vẫn giữ tốc độ CPU ~14 ảnh/giây (lớp phân loại gần như không tốn thời gian).
- **Dữ liệu:** Fashion Product Images, đồ nam, khoảng 6.000 ảnh lấy đều theo loại đồ (loại hiếm lấy hết). Chia 80% dạy, 20% kiểm tra, chia đều theo loại đồ, seed 42.
- **Taxonomy:** bản v0 đã chỉnh sau EXP-001: bỏ smart-casual, gộp chinos vào trousers.
- **Model / cấu hình:** `configs/exp-002-linear-probe.yaml`: FashionCLIP (chính), Marqo-FashionSigLIP (đối chứng). Chạy bằng `notebooks/02-exp002-linear-probe-kaggle.ipynb`.
- **Phương pháp:** với mỗi thuộc tính, hồi quy logistic (logistic regression), cân bằng trọng số giữa các nhãn để nhãn hiếm không bị lấn át, chọn mức "chặt/lỏng" (tham số C) bằng kiểm tra chéo 3 phần trên tập dạy. So với zero-shot trên **cùng** 20% ảnh kiểm tra.
- **Metric:** Macro F1, accuracy theo thuộc tính.
- **Đầu ra giữ lại:** `heads_<model>.json` (trọng số các lớp phân loại, vài chục KB) để dùng lại mà không phải dạy lại.

## Kết quả

Số liệu gốc: [results/exp002/](results/exp002/summary.md). Trọng số lớp phân loại của FashionCLIP: `results/exp002/heads_fashion-clip.json` (~370 KB).

**Macro F1 trên 1.198 ảnh kiểm tra (máy chưa thấy khi học):**

| Model | Cách | Nhóm | Loại đồ | Màu | Họa tiết* | Phong cách |
|---|---|---|---|---|---|---|
| FashionCLIP | chưa học (zero-shot) | 0,93 | 0,82 | 0,63 | 0,80 | 0,69 |
| FashionCLIP | **học thêm (linear probe)** | **0,97** | **0,90** | **0,74** | **0,90** | **0,87** |
| Marqo-FashionSigLIP | chưa học (zero-shot) | 0,90 | 0,82 | 0,60 | 0,86 | 0,77 |
| Marqo-FashionSigLIP | học thêm (linear probe) | 0,97 | 0,89 | 0,73 | 0,91 | 0,87 |
| *Đích* | | | *0,90* | *0,75* | *0,65* | *0,65* |

\* Họa tiết: 1.366 ảnh dạy / 360 ảnh kiểm tra (chỉ ảnh có từ khóa trong tên).

**Chi tiết đáng chú ý (FashionCLIP, sau khi học):**
- Loại đồ: hầu hết trên 0,90. Thấp nhất là **boots 0,29** và **loafers 0,80**, nhưng cả bộ chỉ có 14 boots, 8 loafers, 5 blazer (vài ảnh trong tập kiểm tra), nên chưa đủ để kết luận. Coat không có ảnh nào trong dữ liệu.
- Màu: tốt ở đen, xanh dương, nâu, trắng, "màu khác" (0,78 đến 0,89). Yếu ở **olive 0,49**, **beige 0,65**, **navy 0,66**.
- Phong cách (sau khi bỏ smart-casual): casual 0,92, formal 0,88, sporty 0,80.
- Mức C được chọn là 10 cho mọi thuộc tính, tức là mức lớn nhất trong lưới thử (0,1; 1; 10). Có thể còn tăng nhẹ nếu thử C lớn hơn.
- Tốc độ ghi trong summary (5,3 ảnh/giây) gồm cả thời gian đọc ảnh gốc cỡ lớn từ đĩa, nên không so trực tiếp với con số 14 ảnh/giây của EXP-001 (chỉ đo phần model). Lớp phân loại gần như không tốn thêm thời gian.

## Kết luận và bước tiếp theo

1. **Học thêm một lớp nhỏ là đủ:** FashionCLIP + lớp phân loại đạt đích ở loại đồ (0,90), họa tiết (0,90), phong cách (0,87); màu **gần đạt** (0,74 so với 0,75). Điểm tăng so với chưa học: loại đồ +0,08, màu +0,12, họa tiết +0,10, phong cách +0,18.
2. **Chọn FashionCLIP** làm model chính của Phase 1: điểm ngang hoặc hơn Marqo-FashionSigLIP sau khi học, nhỏ hơn và nhanh hơn khoảng 2,5 lần trên CPU.
3. **Không cần mốc 3 (LoRA) lúc này:** khoảng cách còn lại ở màu (0,01) không đáng công tinh chỉnh model. Nếu cần, các cách rẻ hơn: thử C lớn hơn, thêm ảnh màu olive/beige/navy.
4. **Hạn chế cần nhớ:** nhãn họa tiết là nhãn yếu (suy từ tên); các loại đồ hiếm (boots, loafers, blazer, coat) thiếu dữ liệu; mới đánh giá trên ảnh sản phẩm nền trắng, chưa thử ảnh "đời thực".

**Đề xuất tiếp theo:** mốc 4, tìm kiếm sản phẩm bằng ảnh và bằng chữ (Q3), dùng chính FashionCLIP.
