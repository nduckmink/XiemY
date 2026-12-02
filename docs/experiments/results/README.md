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
| `exp003/` | `summary.md` | Bảng tổng hợp Style model |
| | `retrieval.csv`, `clustering.csv` | Phần A: món giống nhau có cùng nhãn không, gom cụm |
| | `preference.csv` | Phần B: điểm trung bình theo loại dấu vân tay × cách học × số lượt thích/chê |
| | `preference_runs.csv` | Phần B: từng lần chạy, từng người dùng giả lập (để vẽ biểu đồ) |
| | `personas.json` | Gu của các người dùng giả lập |
| | `sample_fashion-clip.csv` | 5.997 món đã dùng, cột `is_test` đánh dấu món "chưa thấy" |

Lưu ý: EXP-001 dùng taxonomy cũ (còn smart-casual, chinos); EXP-002 dùng taxonomy đã chỉnh.

## EXP-004 (Outfit engine)

| Thư mục | File | Nội dung |
|---|---|---|
| `exp004/` | `summary.md` | Bảng tổng hợp |
| | `results.csv` | Điểm hợp đôi (AUC), điền món (FITB), cả bộ (AUC) theo dấu vân tay × cách chấm × nhóm (`all`, `menswear`) |
| | `fitb_runs.csv` | Từng câu hỏi điền món: món đúng, 4 lựa chọn, đúng (1) / sai (0) theo từng cách |
| | `fitb_by_group.csv` | Tỉ lệ đúng theo loại món bị giấu (áo, quần, áo khoác, giày) |
| | `items.csv` | Các món đã dùng: mã, bộ đồ, phần train/valid/test, loại, tên, cờ kiểu đồ nam |
| | `meta.json` | Số bộ, số món, thời gian chạy |

File `emb_image.npy`, `emb_text.npy` không đưa lên git. Điểm trong `exp004/` đã được chấm lại sau khi sửa cách nhận diện bộ kiểu đồ nam (xem `meta.json`).

## EXP-005 (Outfit engine v0, tủ đồ mẫu)

| Thư mục | File | Nội dung |
|---|---|---|
| `exp005/` | `summary.md` | Bảng tổng hợp |
| | `compat.csv`, `compat_runs.csv` | Phần A: bộ thật trong top 10, vị trí của bộ thật, theo cách chấm (trung bình / từng tủ đồ) |
| | `taste.csv`, `taste_runs.csv` | Phần B: hợp gu và hợp nhau của top 10 theo trọng số w (trung bình / từng người dùng × tủ đồ) |
| | `context.csv`, `context_runs.csv` | Phần C: tỉ lệ model một mình sai quy tắc, số bộ còn lại sau lọc, theo tình huống |
| | `lookbook.md` | Ví dụ 3 bộ gợi ý cho 2 người dùng × 6 tình huống, kèm tên sản phẩm |
| | `meta.json` | Số tủ đồ, số người dùng, thời gian chạy |
