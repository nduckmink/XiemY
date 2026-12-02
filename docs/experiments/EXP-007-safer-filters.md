# EXP-007: Lọc theo hoàn cảnh an toàn hơn, 3 bộ đầu khác nhau, gợi ý món còn thiếu

- **Ngày:** 2026-12-02 (chưa chạy, chờ Minh chạy trên Colab)
- **Trụ cột:** Outfit engine (mốc 6).
- **Vì sao:** ở EXP-006, bộ lọc để lọt 15% bộ sai quy tắc ở "nóng đi làm" và 26% ở "tiệc tối". Lý do chính là đồ thể thao bị đoán là casual. Ba bộ đầu thường trùng 2 đến 3 món.
- **Minh đã duyệt (2026-12-02):** lọc chặt hơn, chấp nhận nhiều tủ không còn bộ nào cho vài dịp. Minh coi đó là giá trị: thiếu món nào thì gợi ý mua món đó (cơ hội cho đối tác, quảng cáo).
- **Code:** `src/xiemy/outfit/engine.py` (bộ lọc, bảng quy tắc, đa dạng, báo món thiếu), `src/xiemy/experiments/exp007.py`. Chạy bằng `scripts/run_exp007_safer_filters.py` hoặc notebook `notebooks/07-exp007-safer-filters-colab.ipynb`.

## Ba thay đổi (đều là nguyên tắc chung, không vá theo lỗi cụ thể)

1. **Lọc theo mức nghi ngờ.** Trước: chỉ bỏ món khi nhãn máy cho là chắc nhất bị cấm. Giờ: bỏ món khi tổng khả năng các nhãn bị cấm từ ngưỡng t trở lên. **Một t chung** cho mọi quy tắc và mọi tình huống.
2. **Bảng quy tắc dress code v1**, viết theo quy ước mặc phổ thông cho nam, không dựa vào lookbook EXP-006:

| Tình huống | Bỏ loại đồ | Bỏ phong cách | Áo khoác |
|---|---|---|---|
| Không ràng buộc | (không) | (không) | tùy |
| Nóng trên 30°C, đi làm | áo thun, áo nỉ/hoodie, áo len, quần short, sandal, boots | thể thao | không mặc |
| Trời mát, đi chơi cuối tuần | quần short, sandal | (không) | bắt buộc |
| Trời mưa | giày tây, giày lười (da), sandal, blazer | (không) | bắt buộc (jacket hoặc coat) |
| Tiệc tối trang trọng | áo thun, polo, áo nỉ, quần short, jeans, sneaker, sandal, jacket casual | thể thao | tùy, chỉ blazer hoặc coat |
| Đi tập thể thao | sơ mi, áo len, blazer, coat, quần âu, jeans, giày tây, giày lười, boots, sandal | trang trọng | không mặc |

   Bảng cũ (EXP-005, EXP-006) giữ trong code là `SCENARIOS_V0` để so sánh.
3. **3 bộ đầu phải khác nhau ít nhất 2 món** (chọn lần lượt theo điểm, bỏ qua bộ quá giống bộ đã chọn). Khi một tình huống không còn bộ nào, máy ghi rõ thiếu nhóm nào và loại nào thì hợp, ví dụ "Thiếu áo khoác (blazer, coat) không phải đồ thể thao".

## Chống overfit (chốt trước khi chạy)

- **Chọn t trên nhóm riêng:** khoảng 2.000 món đồ nam không nằm trong tủ nào và không nằm trong nhóm onboarding. Quy tắc chọn ghi sẵn trong code: lấy t **ít chặt nhất** mà tỷ lệ món thật sự bị cấm vẫn lọt qua không quá 5% (`MAX_MISS`). Các t thử: 0,1 đến 0,5. Chọn xong là khóa.
- **Tủ đồ mới:** bỏ áo, quần, giày đã nằm trong 20 tủ của EXP-006. Áo khoác quá hiếm (41 cái) nên vẫn dùng lại.
- **Nguồn ảnh khác:** cùng t, kiểm tra trên 100 tủ đồ Polyvore (như EXP-005). Ở Polyvore chỉ đo được lỗi theo loại đồ (Polyvore không có nhãn phong cách), với các tên loại đồ chuyển rõ được sang taxonomy.
- **Đích:** lọt quy tắc dưới 10% ở mọi tình huống trên tủ FPI mới. Hợp gu và hợp nhau của top 10 không giảm quá 0,05 so với cách lọc cũ. Polyvore phải giảm lọt so với cách lọc cũ.
- **Kiểm tra cuối:** ảnh tủ đồ tự chụp của Minh, không dùng để chỉnh gì.

**Giới hạn đã biết:** bản ảnh nhỏ còn rất ít quần và áo khoác nam, nên nhóm chọn ngưỡng chủ yếu là áo và giày. Quần dễ đoán (EXP-006: loại đồ 92%), nên ảnh hưởng nhỏ.

## Kết quả

(Chờ chạy.)
