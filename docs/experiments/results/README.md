# Kết quả thí nghiệm (dữ liệu để vẽ biểu đồ)

Các file nhỏ, đủ để dựng lại mọi bảng và biểu đồ mà không phải chạy lại thí nghiệm. File embedding (`emb_*.npy`) không đưa lên git.

| Thư mục | File | Nội dung |
|---|---|---|
| `exp001/` | `summary.md` | Bảng tổng hợp |
| | `results.csv` | Macro F1, accuracy, tốc độ theo model × thuộc tính |
| | `per_class_f1.json` | F1 từng nhãn, khóa `model/thuộc tính` |
| | `sample.csv` | 1.000 ảnh đã dùng: id, tên sản phẩm, nhãn đúng |
| | `pred_<model>.csv` | Dự đoán của từng model theo id (ghép với `sample.csv` để vẽ ma trận nhầm lẫn) |
| `exp002/` | `summary.md`, `results.csv` | Zero-shot so với linear probe, theo model × thuộc tính |
| | `per_class_f1.json` | F1 từng nhãn, khóa `model/thuộc tính/cách` |
| | `sample_fashion-clip.csv` | 5.997 ảnh đã dùng, cột `is_test` đánh dấu ảnh kiểm tra |
| | `heads_fashion-clip.json` | Trọng số lớp phân loại đã học của FashionCLIP |

Lưu ý: EXP-001 dùng taxonomy cũ (còn smart-casual, chinos); EXP-002 dùng taxonomy đã chỉnh.
