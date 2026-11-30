# EXP-002: Linear probe (dạy thêm lớp phân loại nhỏ)

- **Ngày:** 2026-11-30 (code sẵn sàng, chưa chạy)
- **Câu hỏi:** Q2, nấc B (xem [step-0](../decisions/step-0.md) và [EXP-001](EXP-001-attr-zeroshot.md))
- **Giả thuyết:** giữ nguyên model, chỉ dạy một lớp phân loại nhỏ trên "dấu vân tay ảnh" (embedding) là đủ đưa FashionCLIP lên đích: loại đồ ≥ 0,90; màu ≥ 0,75; họa tiết, phong cách ≥ 0,65, mà vẫn giữ tốc độ CPU ~14 ảnh/giây (lớp phân loại gần như không tốn thời gian).
- **Dữ liệu:** Fashion Product Images, đồ nam, khoảng 6.000 ảnh lấy đều theo loại đồ (loại hiếm lấy hết). Chia 80% dạy, 20% kiểm tra, chia đều theo loại đồ, seed 42.
- **Taxonomy:** bản v0 đã chỉnh sau EXP-001: bỏ smart-casual, gộp chinos vào trousers.
- **Model / cấu hình:** `configs/exp-002-linear-probe.yaml`: FashionCLIP (chính), Marqo-FashionSigLIP (đối chứng). Chạy bằng `notebooks/02-exp002-linear-probe-kaggle.ipynb`.
- **Phương pháp:** với mỗi thuộc tính, hồi quy logistic (logistic regression), cân bằng trọng số giữa các nhãn để nhãn hiếm không bị lấn át, chọn mức "chặt/lỏng" (tham số C) bằng kiểm tra chéo 3 phần trên tập dạy. So với zero-shot trên **cùng** 20% ảnh kiểm tra.
- **Metric:** Macro F1, accuracy theo thuộc tính.
- **Đầu ra giữ lại:** `heads_<model>.json` (trọng số các lớp phân loại, vài chục KB) để dùng lại mà không phải dạy lại.

## Kết quả

_Chưa chạy._

## Kết luận và bước tiếp theo

_Chưa có._ Nếu FashionCLIP + lớp phân loại đạt đích: sang mốc 4 (tìm kiếm). Nếu chưa: mốc 3 (LoRA) cho thuộc tính còn thiếu.
