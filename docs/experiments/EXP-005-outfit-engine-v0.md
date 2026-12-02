# EXP-005: Outfit engine v0, chấm điểm và chọn bộ đồ từ tủ đồ mẫu

- **Ngày:** 2026-12-02 (đã chạy, CPU, khoảng 20 giây)
- **Trụ cột:** Outfit engine (mốc 6, bước 2). Ghép kết quả của Style model (EXP-003) và EXP-004.
- **Câu hỏi:** ghép "hợp nhau" + "hợp gu", dùng quy tắc hoàn cảnh chỉ để lọc, thì máy có chọn được bộ đồ hợp lý từ một tủ đồ không? Đánh đổi giữa hợp gu và hợp nhau ra sao?
- **Dữ liệu:** dùng lại nguyên kết quả chạy EXP-004 trên Colab (dấu vân tay của khoảng 20.000 món Polyvore), không cần ảnh mới. Code: `src/xiemy/outfit/engine.py` (bộ máy), `src/xiemy/experiments/exp005.py` (thí nghiệm), chạy bằng `scripts/run_exp005_outfit_scorer.py`.

## Cách chấm (quyết định của anh Minh: quy tắc chỉ lọc, model quyết định)

1. **Lọc theo hoàn cảnh (quy tắc):** bỏ món không hợp (ví dụ trời mưa bỏ sandal, giày tây; tiệc trang trọng bỏ áo thun, quần short, jeans, sneaker; trời nóng đi làm không mặc áo khoác). Loại đồ, phong cách do máy tự đoán từ ảnh (lớp phân loại EXP-002), không cần gán nhãn tay. 6 tình huống trong `SCENARIOS`.
2. **Ghép bộ:** mọi tổ hợp áo × quần × giày (± áo khoác tùy tình huống) từ những món còn lại.
3. **Chấm điểm (model):** điểm = hợp nhau (chuẩn hóa) + w × hợp gu (chuẩn hóa).
   - Hợp nhau: trung bình điểm từng cặp món trong bộ, model `pair-lr` trên dấu vân tay `hybrid` (EXP-004).
   - Hợp gu: trung bình độ giống của từng món với "vector gu" (5 thích + 5 chê, cách `centroid` của EXP-003).

## Tủ đồ mẫu

Mỗi tủ đồ = gộp các món của 10 bộ Polyvore kiểu đồ nam mà máy chưa thấy (khoảng 33 món: 10 áo, 10 quần, 10 giày, vài áo khoác), xáo trộn. Máy không biết món nào vốn đi với món nào. 100 tủ đồ. Đã lọc thêm các bộ có tên sản phẩm mang dấu hiệu đồ nữ (lace, ruffle, crop...), còn 193 bộ để lấy mẫu, nên các tủ đồ có trùng món với nhau.

## Kết quả

**A. Hợp nhau: bộ đồ thật có lên đầu không?** (khoảng 1.100 tổ hợp áo × quần × giày mỗi tủ, trong đó khoảng 12 tổ hợp là bộ thật)

| Cách chấm | Bộ thật trong top 10 | Chọn bừa | Vị trí trung bình của bộ thật (1 = đầu) |
|---|---|---|---|
| Chọn bừa | 0,12 | 0,10 | 0,50 |
| Chỉ so độ giống (`cosine`) | 0,89 | 0,10 | 0,67 |
| **`pair-lr` (EXP-004)** | **1,65** | 0,10 | **0,79** |

Model đưa bộ thật vào top 10 nhiều gấp khoảng **16 lần chọn bừa**. Các tổ hợp khác trong top 10 không hẳn là sai: nhiều bộ "chưa ai phối" vẫn hợp.

**B. Hợp gu: đánh đổi theo trọng số w** (5 người dùng có tên + 20 người dùng ngẫu nhiên, 30 tủ đồ)

| w | Hợp gu của top 10 (người có tên) | Hợp gu (người ngẫu nhiên) | Hợp nhau của top 10 |
|---|---|---|---|
| 0 (chỉ hợp nhau) | 0,51 | 0,51 | 1,00 |
| 0,5 | 0,73 | 0,68 | 0,99 |
| **1** | **0,83** | **0,76** | **0,95** |
| 2 | 0,88 | 0,80 | 0,88 |
| 4 | 0,91 | 0,82 | 0,78 |

Các số là vị trí trong tất cả tổ hợp của tủ (0,5 = trung bình, 1 = tốt nhất). Với **w = 1**, top 10 nằm ở nhóm 17% hợp gu nhất mà vẫn ở nhóm 5% hợp nhau nhất. Tăng w quá 2 thì bắt đầu chọn những bộ hợp gu nhưng kém hợp nhau.

**C. Quy tắc hoàn cảnh (chỉ lọc)**

| Tình huống | Model một mình gợi ý sai quy tắc (trong top 10) | Số bộ còn lại sau lọc | Tủ không còn bộ nào |
|---|---|---|---|
| Trời mát, đi chơi | 81% | 1.185 | 4% |
| Trời mưa | 82% | 1.731 | 5% |
| Đi tập thể thao | 69% | 261 | 1% |
| Nóng, đi làm | 92% | 55 | 3% |
| Tiệc tối trang trọng | 95% | 44 | 21% |

Không có lọc, phần lớn gợi ý tốt nhất của model sẽ sai hoàn cảnh (model không biết trời mưa hay đi tiệc), nên bước lọc là cần thiết. Sau lọc, top 10 vẫn giữ 74% đến 91% điểm hợp nhau của top 10 khi không lọc. 21% tủ đồ không có bộ nào cho tiệc trang trọng, vì tủ Polyvore chủ yếu là đồ casual: đúng là thiếu đồ chứ không phải lỗi.

Ví dụ cụ thể (tên sản phẩm, loại/màu/phong cách máy tự đoán) trong [results/exp005/lookbook.md](results/exp005/lookbook.md).

## Kết luận và bước tiếp theo

1. **Bộ máy v0 chạy được trọn vẹn:** lọc theo hoàn cảnh, rồi model chấm hợp nhau + hợp gu, từ ảnh không cần gán nhãn tay. Toàn bộ chạy trên CPU trong vài giây cho một tủ đồ.
2. **Chọn w = 1** (hợp gu ngang hợp nhau) làm mặc định: tăng mạnh độ hợp gu mà gần như không mất độ hợp nhau.
3. **Quy tắc lọc là bắt buộc:** model một mình gợi ý sai hoàn cảnh 70% đến 95% trường hợp.

**Hạn chế:**
- Tủ đồ mẫu lấy từ Polyvore nên vẫn lẫn món unisex hoặc hơi nữ tính; nhãn máy đoán (EXP-002) đôi khi sai trên ảnh Polyvore (ví dụ quần lụa bị đoán là shorts).
- Gu người dùng là giả lập, tính từ chính các nhãn máy đoán, nên phần B dễ hơn thực tế (giống hạn chế của EXP-003).
- Quy tắc hoàn cảnh còn thô (dựa trên loại đồ và phong cách, chưa có chất liệu, độ dày).

**Bước tiếp theo đề xuất:**
- Thử trên tủ đồ nam thật: ảnh đồ nam của Fashion Product Images (đã dùng ở EXP-002/003), hoặc ảnh tủ đồ của chính anh Minh. Cần một lần chạy Colab để tính dấu vân tay.
- Học model hợp nhau trên nhiều bộ Polyvore hơn (hiện 3.000 bộ) để tăng độ chính xác.
- Trang demo nhỏ: chọn người dùng và tình huống, xem 3 bộ đồ gợi ý kèm ảnh.
