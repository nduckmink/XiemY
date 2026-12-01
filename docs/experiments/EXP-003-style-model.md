# EXP-003: Style model, dấu vân tay phong cách và học sở thích

- **Ngày:** 2026-12-01 (đã chạy trên Kaggle CPU, 5.997 món: 4.198 "đã thấy", 1.799 "chưa thấy"; dùng lại dấu vân tay của EXP-002)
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

Số liệu gốc: [results/exp003/](results/exp003/summary.md). Phần B chạy hết khoảng 1,5 phút trên CPU.

### A. Dấu vân tay có gom đúng không

**Trong 10 món giống nhất với một món, bao nhiêu món cùng nhãn (precision@10, trên 1.799 món chưa thấy):**

| Nhãn | Ngẫu nhiên | `base` | `attr` | `hybrid` |
|---|---|---|---|---|
| Phong cách | 0,54 | 0,85 | 0,86 | **0,87** |
| Loại đồ | 0,11 | 0,89 | 0,91 | **0,91** |
| Màu | 0,15 | 0,44 | **0,67** | 0,64 |
| Họa tiết | 0,26 | 0,70 | **0,81** | 0,80 |
| Mùa (chưa từng dạy) | 0,42 | **0,53** | 0,48 | 0,50 |

**Gom cụm (NMI, 0 là không liên quan, 1 là khớp hoàn toàn):** dấu vân tay gốc tự gom theo **loại đồ** rất rõ (0,80) nhưng gần như **không gom theo phong cách** (0,05). `attr` gom theo phong cách tốt hơn nhiều (0,56).

### B. Học sở thích

**Trong 10 món gợi ý, bao nhiêu món đúng gu (precision@10, cách `centroid`; chọn bừa được 0,15):**

| Người dùng | Dấu vân tay | 1+1 | 3+3 | 5+5 | 10+10 |
|---|---|---|---|---|---|
| 5 người có tên | `base` | 0,51 | 0,60 | 0,72 | 0,73 |
| | `attr` | 0,57 | 0,68 | 0,73 | 0,74 |
| | `hybrid` | 0,60 | 0,68 | 0,72 | 0,76 |
| 40 người ngẫu nhiên | `base` | 0,38 | 0,46 | 0,50 | 0,57 |
| | `attr` | 0,46 | 0,53 | 0,57 | 0,66 |
| | `hybrid` | 0,45 | 0,52 | 0,58 | 0,65 |

(Cột "5+5" nghĩa là 5 lượt thích và 5 lượt chê.) `logreg` cho kết quả gần như y hệt `centroid`.

**Theo từng người có tên (5+5, `hybrid`):** Tông đất 0,96; Năng động 0,94; Thanh lịch 0,86; Đường phố 0,52; **Tối giản 0,32**.

## Kết luận và bước tiếp theo

1. **Đạt cả hai đích.** (A) 8,7/10 món giống nhất cùng phong cách (đích 8/10); loại đồ còn tốt hơn (9,1/10). (B) Với 5 thích + 5 chê, 7 đến 8 món trong 10 món gợi ý đúng gu với người dùng có tên, khoảng 6 món với người dùng ngẫu nhiên (đích 5; chọn bừa 1,5). Chỉ 1 thích + 1 chê đã được khoảng 5 đến 6 món.
2. **Chọn `hybrid` làm dấu vân tay của Style model.** Nó gần tốt nhất ở mọi bảng, và giữ được phần thông tin chưa dạy (mùa) mà `attr` làm mất. Vẫn rất nhẹ: 512 + khoảng 30 số mỗi món.
3. **Chọn `centroid` ("vector gu") để học sở thích.** Bằng `logreg` nhưng đơn giản hơn: hồ sơ gu chỉ là một dãy số, cập nhật ngay mỗi lượt thích/chê, dễ giải thích.
4. **Điểm yếu là màu.** Dấu vân tay gốc xếp món giống nhau chủ yếu theo loại đồ, ít quan tâm màu (0,44). Vì vậy gu "Tối giản" (dựa vào màu đen, trắng, xám, đồ trơn) chỉ đúng 3/10. Khi phối đồ, nên dùng trực tiếp nhãn màu từ Vision model thay vì chỉ dựa vào dấu vân tay.
5. **Hạn chế:** người dùng là giả lập, gu tính từ chính các nhãn đã dạy, nên điểm thật với người thật sẽ thấp hơn. Cần thử với lượt thích/chê thật khi có.

**Đề xuất tiếp theo:** Outfit engine, bắt đầu bằng câu hỏi "hai món có phối được với nhau không" (Q5).
