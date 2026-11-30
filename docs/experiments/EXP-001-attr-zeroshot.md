# EXP-001: Zero-shot trích thuộc tính menswear

- **Ngày:** 2026-11-30 (chuẩn bị xong code, chưa có kết quả)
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

_Chưa chạy._

## Kết luận và bước tiếp theo

_Chưa có._ Sau khi có số: so với ngưỡng ở step-0, chọn model cho EXP-002 (linear probe, dùng lại embedding `emb_*.npy`).
