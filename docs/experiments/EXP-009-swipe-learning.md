# EXP-009: Lớp lọc + model, máy học "hợp dịp" từ lượt quẹt

- **Ngày:** 2026-12-02 (Minh đã chạy trên Colab, khoảng 60 giây; 16 tủ đồ)
- **Trụ cột:** Outfit engine (mốc 6).
- **Vì sao:** EXP-008 cho thấy chấm "hợp dịp" bằng một câu mô tả (zero-shot) kém hơn bảng quy tắc EXP-007. Minh chọn (2026-12-02) "Kết hợp + thu dữ liệu": giữ lớp lọc EXP-007 làm lớp an toàn, model xếp hạng phần còn lại, và học "hợp dịp" từ lượt quẹt thích / không thích của người dùng theo từng dịp. Lượt quẹt được lưu lại làm dữ liệu cho một model chung sau này.
- **Code:** `src/xiemy/outfit/feedback.py` (lưu lượt quẹt, học vector dịp), `src/xiemy/experiments/exp009.py`, `scripts/run_exp009_swipe_learning.py`, notebook `notebooks/09-exp009-swipe-learning-colab.ipynb`.

## Cách làm

**Điểm hợp dịp của một món** = độ giống giữa ảnh món đó và một "vector dịp". Vector dịp bắt đầu từ câu mô tả (zero-shot, như EXP-008), rồi mỗi lần người dùng quẹt thì dịch đi:

vector dịp = câu mô tả + trung bình các món được thích − trung bình các món không thích (mỗi phần chuẩn hóa, trọng số 1 chốt trước).

Không cần quy tắc mới cho dịp mới: chỉ cần một câu mô tả và vài lượt quẹt.

**Lưu lượt quẹt:** mỗi lượt là một dòng (người dùng, dịp, các món, thích hay không, nhu cầu, thời điểm) trong file JSONL. Sau này gom nhiều người thì đủ dữ liệu huấn luyện một model "hợp dịp" chung.

**Người dùng giả lập** (vì chưa có người dùng thật): mỗi dịp có một "gu ẩn" viết từ nhãn shop, ghi trước khi chạy:

| Dịp | Gu ẩn |
|---|---|
| Đi làm ngày nóng | thích Formal, ghét Sports, hơi thích đồ mùa hè |
| Cuối tuần trời mát | thích Casual và đồ thu/đông, ghét đồ hè, hơi ghét Formal |
| Trời mưa | hơi thích đồ thu/đông |
| Tiệc tối trang trọng | rất thích Formal, rất ghét Sports |
| Đi tập | rất thích Sports, rất ghét Formal |

Người giả lập xem n bộ đồ ngẫu nhiên (lấy từ kho riêng, không lấy từ tủ đồ được chấm), thích nửa bộ tốt hơn theo gu ẩn, có nhiễu. Mỗi mức quẹt chạy 5 người giả lập.

## So sánh (cùng 20 tủ đồ mới, cùng ngưỡng lọc EXP-007 chọn trên tập riêng)

1. Chỉ lọc (EXP-007): lọc + hợp nhau.
2. Lọc + zero-shot (0 lượt quẹt).
3. Lọc + học từ 5 / 10 / 20 lượt quẹt.
4. Không lọc (chỉ quy tắc thời tiết) + 20 lượt quẹt: xem việc học có thay được lớp lọc không.

**Đo:** vị trí của 10 bộ đầu theo gu ẩn (0,5 = trung bình, 1 = tốt nhất); tỷ lệ đồ Sports / Formal trong 3 bộ đầu; hợp nhau; số món lặp lại giữa 3 bộ.

**Lưu ý trung thực:** gu ẩn viết từ nhãn shop, nên tỷ lệ Sports / Formal ở đây không còn là thước đo độc lập. Thí nghiệm này kiểm tra *cơ chế học có chạy và cần bao nhiêu lượt quẹt*, không chứng minh người thật quẹt như vậy. Kiểm tra cuối vẫn là ảnh tủ đồ thật của Minh.

## Dự đoán và quy tắc quyết định (ghi trước khi chạy)

- Điểm gu ẩn tăng dần theo số lượt quẹt; 20 lượt cao hơn "chỉ lọc" ít nhất 0,05.
- Đi tập: tỷ lệ Sports với 20 lượt ≥ mức của "chỉ lọc" (28% ở EXP-008). Tiệc tối: tỷ lệ Formal ≥ 50%.
- Không lọc + 20 lượt vẫn lọt nhiều hơn có lọc → giữ lớp lọc.
- Nếu 10 lượt đã đạt gần hết mức tăng của 20 lượt: onboarding mỗi dịp chỉ cần khoảng 10 lượt.
- Nếu học không hơn "chỉ lọc": giữ EXP-007 và chuyển sang tìm dữ liệu có nhãn dịp.

## Kết quả (lần 1)

Chi tiết: `docs/experiments/results/exp009/`.

| Cách | Điểm gu ẩn (0,5 = trung bình) | Đi tập: tỷ lệ Sports | Tiệc tối: tỷ lệ Formal | Hợp nhau |
|---|---|---|---|---|
| Chỉ lọc (EXP-007) | 0,48 | 26% | 57% | 0,83 |
| Lọc + 0 lượt quẹt | 0,52 | 30% | 58% | 0,76 |
| Lọc + 5 lượt | 0,54 | 33% | 57% | 0,75 |
| Lọc + 10 lượt | 0,53 | 32% | 58% | 0,76 |
| Lọc + 20 lượt | 0,55 | 33% | 58% | 0,76 |
| Không lọc + 20 lượt | (không so được) | 24%, lọt 12% Formal | 55% | 0,90 |

So với dự đoán ghi trước:

- Lọc + 20 lượt hơn "chỉ lọc" 0,066 (mốc 0,05): **đạt, nhưng phần lớn là nhờ câu mô tả** (0 lượt đã +0,04). Quẹt thêm chỉ nhích +0,02, và không tăng đều (10 lượt thấp hơn 5 lượt).
- Đi tập Sports 33% ≥ 28%, tiệc tối Formal 58% ≥ 50%: **đạt**.
- Không lọc thì đi tập lọt 12% đồ Formal: **giữ lớp lọc**, đúng như dự đoán.
- Lookbook: 3 bộ đầu gần như không đổi sau 20 lượt quẹt.
- Thêm điểm hợp dịp làm "hợp nhau" giảm từ 0,83 xuống 0,76.
- "Điểm gu ẩn" của cách không lọc tính trên tập bộ khác (gấp 5 lần, gồm cả bộ sai dịp) nên không so trực tiếp được.

**Vì sao quẹt gần như không có tác dụng (lỗi thiết kế, không phải do dữ liệu):** mọi ảnh trong FashionCLIP có chung một hướng lớn (độ giống trung bình với tâm là 0,73). Công thức cũ lấy "hướng trung bình các món thích" trừ "hướng trung bình các món không thích", hai hướng này gần trùng nhau nên hiệu chỉ dài 0,17 đến 0,33, so với câu mô tả dài 1. Lượt quẹt bị câu mô tả lấn át.

**Sửa (EXP-009b), chốt trước khi chạy lại:** phần quẹt = hướng từ món không thích sang món thích (phần chung triệt tiêu, chuẩn hóa về độ dài 1). Trọng số tăng theo số lượt: n / (n + 5), tức câu mô tả có giá trị bằng 5 lượt quẹt. Không chỉnh gì khác. Cùng dự đoán và quy tắc quyết định như trên.

Phụ: ở đi tập và tiệc tối, sau lớp lọc mỗi tủ chỉ còn 11 đến 14 bộ, nên dù học tốt cũng ít chỗ để xếp lại. Đó là tín hiệu "tủ thiếu đồ cho dịp này" (cơ hội gợi ý mua).

## Kết quả EXP-009b (công thức đã sửa)

Chi tiết: `docs/experiments/results/exp009b/`. Cùng tủ đồ, cùng người giả lập, chỉ đổi công thức.

| Cách | Điểm gu ẩn | Đi tập: Sports | Tiệc tối: Formal | Hợp nhau |
|---|---|---|---|---|
| Chỉ lọc | 0,48 | 26% | 57% | 0,83 |
| Lọc + 0 lượt | 0,52 | 30% | 58% | 0,76 |
| Lọc + 5 lượt | 0,53 | 32% | 57% | 0,72 |
| Lọc + 10 lượt | 0,52 | 30% | 56% | 0,73 |
| Lọc + 20 lượt | 0,55 | 32% | 57% | 0,74 |
| Không lọc + 20 lượt | (không so được) | 21%, lọt 7% Formal | 50% | 0,88 |

Sai số chuẩn của mỗi dòng khoảng 0,008 (350 lần chạy, độ lệch 0,16).

- Giờ lượt quẹt có đổi 3 bộ đầu (xem lookbook), nhưng điểm chỉ hơn lần 1 rất ít: 20 lượt 0,553 so với 0,546. So với 0 lượt, 20 lượt hơn 0,03; 10 lượt lại thấp hơn 0 lượt.
- Theo quy tắc ghi trước: 20 lượt hơn "chỉ lọc" 0,073 (≥ 0,05) và đạt mốc Sports / Formal, nhưng phần lớn là nhờ câu mô tả. Học từ quẹt chạy được nhưng còn yếu và nhiễu.
- Lớp lọc vẫn cần: không lọc thì đi tập lọt 7% đồ Formal, tiệc tối Formal giảm còn 50%.
- Dịp có nhiều bộ sau lớp lọc được lợi nhiều hơn (đi làm 0,49 → 0,60, cuối tuần 0,51 → 0,64). Đi tập và tiệc tối chỉ còn 11 đến 14 bộ mỗi tủ, nên gần như không đổi.
- Giới hạn có thể nằm ở chính mô phỏng: người giả lập thích cả bộ, nên tín hiệu cho từng món bị pha loãng; mùa (thu, đông) khó thấy qua ảnh. Không chỉnh thêm trên mô phỏng này để tránh overfit.

**Kết luận:** chốt thiết kế "lớp lọc EXP-007 + câu mô tả dịp + học từ lượt quẹt + lưu lượt quẹt". Muốn biết lượt quẹt có giá trị thật không thì cần lượt quẹt của người thật trên tủ đồ thật.
