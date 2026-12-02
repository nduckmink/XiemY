# Demo: gợi ý đồ từ tủ đồ thật

- **Ngày:** 2026-12-02. Minh chọn "Thử thật trên tủ đồ của anh" sau khi chốt thiết kế ở EXP-011.
- **Code:** `src/xiemy/demo/stylist.py` (lõi), `src/xiemy/demo/app.py` (trang Gradio), `src/xiemy/demo/setup.py`, notebook `notebooks/12-demo-real-wardrobe-colab.ipynb`.

## Trang demo làm gì

1. **Tủ đồ:** người dùng tải ảnh từng món. Ảnh được xoay đúng chiều, đệm thành ô vuông nền trắng (gần giống ảnh shop), rồi FashionCLIP và các đầu phân loại của EXP-002 đoán loại, màu, phong cách. Người dùng sửa nhóm (áo, quần, giày, áo khoác, bỏ qua) nếu máy đoán sai.
2. **Gu:** quẹt 20 bộ mẫu lấy từ Fashion Product Images. Vector gu = trung bình món thích trừ trung bình món không thích (EXP-003).
3. **Gợi ý:** thiết kế chốt ở EXP-011:
   - Lớp lọc EXP-007 (ngưỡng 0,5).
   - Điểm = hợp nhau (EXP-004) + hợp gu + hợp dịp (+ nhu cầu nếu chọn).
   - Điểm hợp dịp khởi đầu từ model học từ tên bộ đồ (đi làm, cuối tuần, đi tập) hoặc câu mô tả (mưa, tiệc tối), rồi dịch theo các lượt 👍 / 👎 của người dùng cho dịp đó.
   - Hiện 3 bộ khác nhau và gợi ý món còn thiếu.

Ảnh, tủ đồ (`wardrobe.csv`, `wardrobe_emb.npy`) và lượt quẹt (`swipes.jsonl`) được lưu trong `My Drive/XiemY/demo`.

## Minh xem gì (ghi trước khi dùng)

- Máy nhận đúng nhóm đồ (áo, quần, giày, áo khoác) bao nhiêu phần trăm số món, trước khi sửa.
- Với mỗi dịp, trong 3 bộ đầu: bao nhiêu bộ anh thấy mặc được cho dịp đó.
- Gợi ý "còn thiếu" có đúng với tủ đồ không.
- Sau vài lượt 👍 / 👎 ở một dịp, gợi ý có đổi theo hướng anh muốn không.

Đây là kiểm tra cuối với người thật, không chỉnh model theo kết quả của một người. Lượt quẹt được giữ làm dữ liệu.

## Giới hạn đã biết

- Đầu phân loại học trên ảnh shop (nền trắng), nên ảnh chụp ở nhà có thể bị nhận sai loại hoặc màu; vì vậy có bước sửa tay.
- Mô hình hợp nhau học từ Polyvore, phần lớn là đồ nữ.
- Tiệc tối và trời mưa chưa có model học, vẫn dùng câu mô tả.
