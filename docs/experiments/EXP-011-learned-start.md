# EXP-011: Lớp lọc + điểm khởi đầu học từ tên bộ + lượt quẹt

- **Ngày:** 2026-12-02 (chờ Minh chạy trên Colab)
- **Trụ cột:** Outfit engine (mốc 6).
- **Vì sao:** theo quy tắc ghi trước ở EXP-010, model học từ tên bộ Polyvore hơn câu mô tả ở các dịp đo được, nên thay nó làm điểm khởi đầu trong thiết kế EXP-009b.
- **Code:** `exp009.run(..., titles_path=...)`, `scripts/run_exp009_swipe_learning.py --titles`, notebook `notebooks/11-exp011-learned-start-colab.ipynb`.

## Cách làm

Giống hệt EXP-009b (cùng tủ đồ, cùng người giả lập, cùng công thức quẹt n / (n + 5)). Chỉ đổi điểm khởi đầu cho đi làm, cuối tuần và đi tập: hướng của model hồi quy logistic học từ tên bộ (EXP-010) thay cho câu mô tả. Mưa và tiệc tối không có model nên không chạy lại. Kết quả mới có thêm chữ "(learned start)" trong tên cách.

## Dự đoán và quy tắc quyết định (ghi trước khi chạy)

- Ở 0 lượt quẹt, điểm khởi đầu học cho điểm gu ẩn cao hơn câu mô tả ở đi làm (EXP-010 thấy rõ nhất ở đây).
- Ở 20 lượt quẹt, hai điểm khởi đầu gần nhau (lượt quẹt chiếm 80% trọng số).
- Nếu điểm khởi đầu học không kém câu mô tả ở dịp nào: dùng nó trong thiết kế chính thức. Nếu kém ở một dịp: dịp đó giữ câu mô tả.
- Không chỉnh gì khác. Đây là bước cuối trên dữ liệu giả lập.

## Kết quả

Chờ Minh chạy notebook 11.
