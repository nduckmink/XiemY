# EXP-011: Lớp lọc + điểm khởi đầu học từ tên bộ + lượt quẹt

- **Ngày:** 2026-12-02 (Minh đã chạy trên Colab; 16 tủ đồ)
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

Chi tiết: `docs/experiments/results/exp011/`. Điểm gu ẩn (0,5 = trung bình), có lớp lọc. Sai số chuẩn khoảng 0,016 với 5 đến 20 lượt và 0,03 đến 0,05 với 0 lượt.

| Dịp | Khởi đầu | 0 lượt | 5 lượt | 10 lượt | 20 lượt |
|---|---|---|---|---|---|
| Đi làm | câu mô tả | 0,56 | 0,50 | 0,56 | 0,60 |
| Đi làm | **học từ tên bộ** | **0,61** | **0,58** | **0,60** | 0,60 |
| Cuối tuần | câu mô tả | 0,54 | 0,64 | 0,54 | 0,64 |
| Cuối tuần | học từ tên bộ | 0,55 | 0,63 | 0,53 | 0,64 |
| Đi tập | câu mô tả | 0,47 | 0,48 | 0,43 | 0,46 |
| Đi tập | học từ tên bộ | 0,47 | 0,48 | 0,43 | 0,46 |

"Chỉ lọc" là 0,49 / 0,51 / 0,41 cho ba dịp. Đi làm, 0 lượt: tỷ lệ Formal 51% (câu mô tả 45%, chỉ lọc 41%). Đi tập, 0 lượt: Sports 32% (câu mô tả 30%, chỉ lọc 26%).

So với dự đoán ghi trước:

- 0 lượt, khởi đầu học cao hơn câu mô tả ở đi làm: **đạt** (+0,05). Cuối tuần và đi tập gần như bằng nhau.
- 20 lượt, hai cách gần nhau: **đạt** (chênh không quá 0,01).
- Khởi đầu học không kém câu mô tả ở dịp nào: **dùng nó trong thiết kế chính thức** cho đi làm, cuối tuần, đi tập.
- Chỗ trũng ở 10 lượt (và 5 lượt ở đi làm) lặp lại y hệt ở cả hai cách, vì hai cách dùng cùng các lượt quẹt giả lập. Đó là do các lượt quẹt được bốc ngẫu nhiên, không phải do cách học.

**Kết luận phần mô phỏng (EXP-009 đến EXP-011):** thiết kế chốt là lớp lọc EXP-007, rồi điểm hợp dịp khởi đầu từ model học từ tên bộ (đi làm, cuối tuần, đi tập) hoặc câu mô tả (mưa, tiệc tối), rồi dịch theo lượt quẹt của người dùng, và lưu mọi lượt quẹt. Lợi ích lớn nhất của điểm khởi đầu tốt là ở lúc người dùng mới, chưa quẹt gì. Bước tiếp theo cần người thật trên tủ đồ thật.
