# EXP-001: Zero-shot trích thuộc tính menswear

- **Ngày:** 2026-11-30 (đã chạy trên Kaggle CPU, 1.000 ảnh)
- **Câu hỏi:** Q2, nấc A (xem [step-0](../decisions/step-0.md))
- **Giả thuyết:** model chuyên thời trang (FashionCLIP, Marqo-FashionSigLIP) cho Macro F1 cao hơn model tổng quát cùng cỡ (CLIP, SigLIP 2) ở cả 4 thuộc tính; loại đồ dễ nhất, phong cách khó nhất.
- **Dữ liệu:** Fashion Product Images (Kaggle, paramaggarwal), chỉ đồ nam, khoảng 1.000 ảnh lấy đều theo loại đồ, seed 42.
- **Model / cấu hình:** `configs/exp-001-attr-zeroshot.yaml`; chạy bằng `notebooks/01-exp001-zeroshot-kaggle.ipynb`.
- **Metric:** Macro F1 và accuracy cho từng thuộc tính; tốc độ (ảnh/giây) trên GPU và trên CPU.

## Cách quy đổi nhãn (đọc trước khi xem kết quả)

| Thuộc tính | Lấy từ | Ghi chú |
|---|---|---|
| Nhóm, loại đồ | cột `articleType`, tinh chỉnh bằng từ khóa trong tên (polo, chino, loafer, boot, coat) | Casual Shoes và Sports Shoes gộp thành sneakers nếu tên không chứa loafer/boot |
| Màu | cột `baseColour` | Gộp các sắc gần nhau (Charcoal → grey, Khaki → beige...). Multi, Silver, Gold bị bỏ. Các màu khác → other |
| Họa tiết | **từ khóa trong tên sản phẩm** (striped, checked, printed, solid) | Nhãn yếu: chỉ ảnh có từ khóa mới được chấm |
| Phong cách | cột `usage` | Casual, Smart Casual, Formal, Sports. Ethnic, Party, Travel bị bỏ |

Mỗi nhãn được mô tả bằng 2 câu tiếng Anh (`src/xiemy/taxonomy.py`), lấy trung bình; model chọn nhãn có câu mô tả gần ảnh nhất.

## Kết quả

Số liệu gốc: [results/exp001/](results/exp001/summary.md) (`summary.md`, `results.csv`, `per_class_f1.json`).

**Macro F1** (1 là hoàn hảo; in đậm là cao nhất mỗi cột):

| Model | Họ | Cỡ | Nhóm | Loại đồ | Màu | Họa tiết* | Phong cách** | Tốc độ CPU (ảnh/giây) |
|---|---|---|---|---|---|---|---|---|
| CLIP B/32 | tổng quát | 150M | 0,93 | 0,74 | 0,43 | 0,68 | 0,25 | 14 |
| FashionCLIP | thời trang | 150M | 0,93 | 0,81 | **0,65** | 0,81 | 0,49 | **14** |
| Marqo-FashionSigLIP | thời trang | 200M | 0,91 | **0,83** | 0,63 | **0,85** | 0,55 | 3,5 |
| SigLIP 2 base | tổng quát | 375M | **0,94** | **0,83** | 0,58 | 0,84 | **0,58** | 2,6 |
| *Đích cuối Q2* | | | | *0,90* | *0,75* | *0,65* | *0,65* | *≥ 10* |

\* Họa tiết chỉ chấm trên 299 ảnh có từ khóa trong tên (nhãn yếu).
\*\* Phong cách: nhãn smart-casual chỉ có **4 ảnh** trong mẫu, F1 của nhãn này gần 0 với mọi model và kéo điểm trung bình xuống. Bỏ smart-casual ra, phong cách đạt khoảng 0,76 (SigLIP 2), 0,73 (Marqo), 0,65 (FashionCLIP), 0,32 (CLIP).

**Những gì nhìn thấy trong chi tiết từng nhãn:**
- **Nhóm đồ** gần như đã giải xong (0,91 đến 0,94). Chỗ sai chủ yếu là áo khoác bị nhầm với áo.
- **Loại đồ:** áo sơ mi, quần jeans, quần short, sandal đạt trên 0,95. Yếu nhất là **trousers và chinos** (khoảng một nửa trousers bị đoán thành chinos) và **boots, loafers**. Đây phần nhiều là lỗi **nhãn**: chinos chỉ được gán khi tên sản phẩm có chữ "chino", nên nhiều quần chinos thật đang mang nhãn trousers.
- **Màu:** đen, trắng, nâu, xám tốt (0,75 đến 0,88). Kém ở **navy** (SigLIP 2 gọi 53/87 ảnh navy là blue), **olive** (model đoán olive quá nhiều cho ảnh không phải olive) và **other** (nhóm "màu khác" khó mô tả bằng một câu).
- **Phong cách:** model hay đoán "sporty" quá tay (FashionCLIP gán sporty cho 424/1.000 ảnh, trong khi thực tế chỉ có 141).

## Kết luận và bước tiếp theo

1. **Model chuyên thời trang có hơn model tổng quát không? Có, rõ rệt ở cỡ nhỏ.** Cùng 150 triệu tham số, FashionCLIP hơn CLIP ở mọi thuộc tính trừ nhóm: loại đồ +0,07, màu +0,22, họa tiết +0,13, phong cách +0,24. Ở cỡ lớn hơn, Marqo-FashionSigLIP (200M) ngang SigLIP 2 (375M) dù nhỏ gần một nửa.
2. **Chưa model nào đạt đích ở loại đồ (cao nhất 0,83 so với 0,90) và màu (0,65 so với 0,75)** khi chỉ dùng zero-shot. Đây đúng là việc của mốc 2.
3. **Tốc độ:** chỉ hai model cỡ B/32 (CLIP, FashionCLIP) đạt mức ≥ 10 ảnh/giây trên CPU. Hai model họ SigLIP chỉ khoảng 3 ảnh/giây.
4. **Taxonomy chỉnh nhẹ** (Minh duyệt 2026-11-30, đã áp dụng từ EXP-002): bỏ smart-casual khỏi v0 vì dữ liệu gần như không có; gộp chinos vào trousers vì nhãn chinos suy từ tên sản phẩm không đáng tin. Số liệu EXP-001 ở trên vẫn là theo taxonomy cũ.

**Đề xuất cho EXP-002 (linear probe):**
- Model chính: **FashionCLIP**, vì nhanh nhất, nhỏ nhất, đạt tiêu chí CPU và có điểm màu tốt nhất. Chạy kèm **Marqo-FashionSigLIP** làm đối chứng (điểm zero-shot cao nhất ở loại đồ và họa tiết).
- Dữ liệu: dùng khoảng 8.000 đến 10.000 ảnh đồ nam (1.000 ảnh là quá ít để vừa dạy vừa kiểm tra), chia 80% để dạy, 20% để kiểm tra. Trên Kaggle CPU, FashionCLIP xử lý 10.000 ảnh mất khoảng 12 phút.
- Kỳ vọng: linear probe thường sửa được đúng các lỗi kiểu "đoán quá tay" (olive, sporty) và nhầm navy với blue, vì lớp phân loại học trực tiếp từ ảnh có nhãn thay vì dựa vào câu mô tả.
