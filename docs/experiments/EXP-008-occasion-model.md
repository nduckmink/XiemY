# EXP-008: Model chấm "hợp dịp" thay cho bảng quy tắc

- **Ngày:** 2026-12-02 (chưa chạy, chờ Minh chạy trên Colab)
- **Trụ cột:** Outfit engine (mốc 6).
- **Vì sao:** Minh thấy bảng quy tắc của EXP-007 phải viết tay cho từng dịp, nên không mở rộng được. Minh duyệt (2026-12-02): để model chấm "hợp dịp", chỉ giữ vài quy tắc an toàn hiển nhiên, và so với EXP-007.
- **Code:** `src/xiemy/experiments/exp008.py`, `scripts/run_exp008_occasion_model.py`, notebook `notebooks/08-exp008-occasion-model-colab.ipynb`. Engine: `rank_outfits(..., occasion=...)`.

## Cách làm

Điểm bộ đồ = hợp nhau + hợp gu + **hợp dịp** (mỗi phần chuẩn hóa, cộng bằng nhau; trọng số 1 chốt trước, không chỉnh).

**Điểm hợp dịp của một món**, có 2 cách:

1. **Zero-shot:** độ giống giữa ảnh món đồ và một câu mô tả dịp, đều qua FashionCLIP. Mỗi dịp một câu, ví dụ "a photo of a men's outfit for the office on a hot summer day". Thêm dịp mới chỉ cần thêm một câu, không cần quy tắc.
2. **Học từ dữ liệu:** người dùng Polyvore tự đặt tên cho bộ đồ ("office look", "gym day", "rainy day"...). Bộ nào có tên nhắc tới dịp thì món trong bộ đó là ví dụ "hợp dịp". Máy học một lớp hồi quy logistic nhỏ trên ảnh cho mỗi dịp (cần ít nhất 30 bộ có từ khóa). Chỉ chạy được nếu bản Kaggle có file `polyvore_outfit_titles.json`. Nếu không có, máy dùng zero-shot.

Điểm hợp dịp của bộ đồ = trung bình điểm các món.

**Quy tắc còn giữ (an toàn, theo thời tiết):** trời mát hoặc mưa thì phải có áo khoác; trời nóng đi làm hoặc đi tập thì không mặc áo khoác. Không còn quy tắc cấm theo loại đồ.

**"Tủ thiếu đồ cho dịp này"** cũng do điểm quyết định. Một món "hợp dịp" nếu nằm trong nhóm 30% điểm cao nhất của danh mục tham chiếu (khoảng 2.000 món riêng; ngưỡng chốt trước). Nhóm đồ cần cho dịp mà không có món nào hợp thì báo thiếu. Gợi ý mua là loại đồ có điểm hợp dịp cao nhất trong danh mục, do dữ liệu quyết định, không có danh sách viết tay.

## Thêm chiều "Nhu cầu" (góp ý nhà đầu tư, Minh duyệt 2026-12-02)

Công thức nhà đầu tư đề xuất: **Đối tượng × Bối cảnh × Nhu cầu**. Lần này thêm **Nhu cầu**, chấm zero-shot giống hợp dịp: mỗi nhu cầu một câu mô tả, điểm cộng thêm vào bộ đồ với trọng số 1.

| Nhu cầu | Câu mô tả | Dự đoán ghi trước (đo thô bằng nhãn shop) |
|---|---|---|
| Muốn ra dáng sếp | a sharp, authoritative men's outfit of a boss | nhiều đồ Formal hơn |
| Muốn trông trẻ trung | a youthful, trendy men's outfit | ít đồ Formal hơn |
| Muốn thoải mái | a relaxed, comfortable men's outfit | ít Formal, nhiều Casual/Sports hơn |
| Muốn gây ấn tượng, lịch lãm | an elegant, impressive men's outfit | nhiều đồ Formal hơn |
| Muốn đơn giản, kín đáo | a simple, understated men's outfit | nhiều màu trung tính hơn |

Đo: cùng tủ, cùng dịp, thêm nhu cầu thì 3 bộ đầu đổi bao nhiêu, tỷ lệ đồ Formal/Casual/Sports và màu trung tính đi theo dự đoán không, hợp gu và hợp nhau giảm bao nhiêu. Ảnh `lookbook_needs.png` đặt cạnh nhau, ví dụ "Tiệc tối + ra dáng sếp" và "Tiệc tối + trẻ trung". Không có nhãn thật cho "trẻ trung" hay "ra dáng sếp", nên số liệu chỉ là gợi ý; phần chính là Minh xem ảnh.

**Đối tượng** (tuổi, nghề, thu nhập, đi lại bằng gì) để sau, hỏi trong onboarding.

## So sánh và chấm

- Cùng 20 tủ đồ mới, cùng nhóm tham chiếu như EXP-007. Ba cách: **quy tắc EXP-007** (bảng v1 + ngưỡng nghi ngờ), **zero-shot**, **học từ dữ liệu**.
- **Thước đo không cách nào được thấy trước:** nhãn mục đích dùng của shop (Casual / Formal / Sports) cho các món trong 3 bộ đầu. Đi làm và tiệc tối thì ít đồ Sports là tốt. Đi tập thì nhiều đồ Sports là tốt.
- Ghi thêm: tỷ lệ vi phạm bảng v1 (thước đo này thiên vị cách quy tắc, chỉ để tham khảo), hợp gu, hợp nhau, độ trùng món của 3 bộ đầu.
- Trên Polyvore (nếu có tên bộ): với các bộ chưa dùng để học, điểm hợp dịp có xếp bộ "office look" trên các bộ khác không (AUC), zero-shot so với học từ dữ liệu.

**Giới hạn đã biết:** câu mô tả dịp và danh sách từ khóa trong tên bộ vẫn do người viết, nhưng mỗi dịp chỉ một câu hoặc một dòng, không phải một bảng cấm theo loại đồ.

## Kết quả

(Chờ chạy.)
