# EXP-003: Style model, dấu vân tay phong cách và học sở thích

- **Ngày:** 2026-12-01 (chuẩn bị xong, chờ chạy trên Kaggle)
- **Trụ cột:** Style model (xem [ROADMAP](../../ROADMAP.md)). Gộp câu hỏi Q3 (tìm đồ giống nhau) và Q4 (phong cách) trong [research-plan](../research-plan.md), thêm phần học sở thích.
- **Câu hỏi:**
  - **A.** "Dấu vân tay ảnh" (embedding) của FashionCLIP có đặt các món cùng phong cách, cùng loại, cùng màu nằm gần nhau không?
  - **B.** Chỉ từ vài lượt thích và chê, máy có đoán được gu của một người không? Cần bao nhiêu lượt?
- **Giả thuyết:**
  - A: trong 10 món giống nhất với một món bất kỳ, ít nhất 8 món cùng phong cách (precision@10 ≥ 0,80), cao hơn rõ mức ngẫu nhiên.
  - B: với 5 thích + 5 chê, trong 10 món gợi ý có ít nhất 5 món đúng gu (precision@10 ≥ 0,50), trong khi chọn bừa chỉ được khoảng 1,5 món.
- **Dữ liệu:** Fashion Product Images, đồ nam, khoảng 5.000 ảnh lấy đều theo loại đồ. Chia 70% "đã thấy" (dùng để dạy lớp phân loại và để người dùng giả lập bấm thích/chê), 30% "chưa thấy" (dùng để chấm điểm). Seed 42.
- **Model / cấu hình:** `configs/exp-003-style-model.yaml`, FashionCLIP (chọn ở EXP-002). Chạy bằng `notebooks/03-exp003-style-model-kaggle.ipynb`. Có thể dùng lại dấu vân tay đã tính ở EXP-002 để chạy nhanh hơn.

## So sánh 3 loại dấu vân tay

| Tên | Là gì | Độ dài |
|---|---|---|
| `base` | Dấu vân tay gốc của FashionCLIP | 512 số |
| `attr` | Xác suất từ các lớp phân loại nhỏ kiểu EXP-002 (loại đồ, màu, họa tiết, phong cách), dạy lại chỉ trên phần "đã thấy" | khoảng 30 số |
| `hybrid` | Ghép `base` và `attr` | khoảng 540 số |

`attr` dễ hiểu (mỗi số là "khả năng món này là formal", "khả năng là màu navy"...), nhưng chỉ biết những gì đã được dạy. `base` chứa nhiều chi tiết hơn nhưng khó giải thích. Để kiểm tra `attr` có làm mất thông tin không, phần A chấm thêm **mùa (season)**, một nhãn không lớp phân loại nào được dạy.

## Phương pháp

**A. Dấu vân tay có gom đúng không**
- **Precision@K:** với mỗi món "chưa thấy", lấy K = 5 và 10 món giống nhất (độ tương đồng cosine), đếm tỉ lệ món cùng nhãn. So với mức ngẫu nhiên.
- **Gom cụm:** chia các món thành k nhóm bằng k-means (k = số nhãn), so nhóm với nhãn thật bằng NMI (0 là không liên quan, 1 là khớp hoàn toàn). Thêm silhouette: dương nghĩa là các món gần món cùng nhãn hơn món khác nhãn.

**B. Học sở thích với người dùng giả lập**
- **5 người dùng có tên** (gu dễ hình dung): Thanh lịch (formal, màu trầm, sơ mi, giày tây), Năng động (đồ thể thao), Tối giản (đen, trắng, xám, trơn), Đường phố (casual, jeans, sneaker, hình in), Tông đất (be, nâu, olive). Chi tiết trong `personas.json` sau khi chạy.
- **40 người dùng ngẫu nhiên:** mỗi người thích hoặc ghét 4 giá trị ngẫu nhiên (ví dụ thích navy, ghét sporty).
- Gu thật của mỗi người là một điểm số tính từ nhãn của món đồ, cộng chút nhiễu để giống người thật (đôi khi không nhất quán). 15% món điểm cao nhất là "thật sự thích". **Máy không bao giờ thấy điểm này**, chỉ thấy dấu vân tay ảnh của các món được bấm thích/chê.
- Mỗi người bấm 1, 3, 5, 10 lượt thích (và cùng số lượt chê) trên đồ "đã thấy". Lặp 5 lần với các món khác nhau.
- Hai cách dựng hồ sơ gu, đều rất nhẹ:
  - `centroid`: "vector gu" = trung bình các món thích trừ trung bình các món chê. Gợi ý món giống vector này nhất.
  - `logreg`: một lớp phân loại thích/chê nhỏ (hồi quy logistic) trên dấu vân tay.
- **Metric:** precision@10 (trong 10 món gợi ý từ đồ "chưa thấy", bao nhiêu món thật sự đúng gu) và AUC (khả năng xếp món thích trên món không thích, 0,5 là đoán bừa, 1 là hoàn hảo).

**Hạn chế đã biết:** gu giả lập được tính từ chính các nhãn mà `attr` được dạy, nên `attr` có lợi thế sẵn ở phần B. Người thật có gu tinh tế hơn (dáng, chất liệu, chi tiết) mà nhãn không mô tả hết, chỗ đó `base` có thể hơn. Vì vậy cần xem cả phần A (nhãn mùa) và so `base` với `hybrid`.

## Đầu ra

Trong `results/exp003/`: `summary.md` (bảng tổng hợp), `retrieval.csv`, `clustering.csv`, `preference.csv` (trung bình), `preference_runs.csv` (từng lần chạy, để vẽ biểu đồ), `personas.json`, `meta.json`, `sample_fashion-clip.csv`. File `emb_fashion-clip.npy` không đưa lên git.

## Kết quả

Chưa chạy.

## Kết luận và bước tiếp theo

Chưa có.
