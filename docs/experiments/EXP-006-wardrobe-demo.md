# EXP-006: Outfit engine thử trên tủ đồ nam mẫu (ảnh sản phẩm thật)

- **Ngày:** 2026-12-02 (chưa chạy, chờ Minh chạy trên Colab)
- **Trụ cột:** Outfit engine (mốc 6, bước 3).
- **Câu hỏi:** bộ máy v0 (EXP-005) có chọn được bộ đồ hợp lý từ một tủ đồ nam **mới**, chỉ nhìn ảnh, không gán nhãn tay không? Ở EXP-005, tủ đồ lấy từ chính Polyvore (cùng nguồn với dữ liệu học). Lần này ảnh đến từ nguồn khác.
- **Dữ liệu:**
  - Mô hình hợp nhau: `pair-lr` học lại từ kết quả EXP-004 lưu trong Drive (không cần tải lại Polyvore).
  - Tủ đồ: ảnh đồ nam của Fashion Product Images, bản nhỏ trên Kaggle (`paramaggarwal/fashion-product-images-small`, khoảng 600 MB). Đã bỏ các món EXP-002 dùng để dạy lớp đoán nhãn (giữ lại các món EXP-002 chỉ dùng để chấm), để việc đoán nhãn là trên ảnh mới thật sự.
- **Code:** `src/xiemy/experiments/exp006.py`, chạy bằng `scripts/run_exp006_wardrobe_demo.py`, notebook `notebooks/06-exp006-wardrobe-demo-colab.ipynb`.

## Cách làm

1. **Tủ đồ mẫu:** tối đa 20 tủ, mỗi tủ 8 áo, 5 quần, 5 đôi giày, tối đa 4 áo khoác, rải đều các loại (không phải 8 áo thun). Các tủ không trùng món. Bộ ảnh có rất ít quần và áo khoác nam chưa bị EXP-002 dùng (lần chạy đầu 2026-12-02 lỗi vì chỉ còn 26 quần, 0 áo khoác khi bỏ cả các món dùng để chấm), nên máy tự giảm số tủ hoặc số áo khoác mỗi tủ cho vừa, và ghi lại trong `meta.json`.
2. **Máy chỉ nhìn ảnh:** loại đồ, màu, phong cách do lớp phân loại EXP-002 đoán. Nhóm đồ (áo/quần/giày/khoác) cũng suy ra từ loại đồ đoán được, như khi người dùng tự chụp tủ đồ. Nhãn của shop chỉ dùng để chấm.
3. **Onboarding (giả lập):** người dùng quẹt thích/không thích 20 bộ mẫu (ghép từ một nhóm món riêng, không nằm trong tủ). 5 bộ thích nhất và 5 bộ ghét nhất theo gu ẩn của họ tạo "vector gu". Dùng 5 gu có tên của EXP-003 (thanh lịch, năng động, tối giản, đường phố, tông đất) và 10 gu ngẫu nhiên.
4. **Gợi ý:** như EXP-005: lọc theo hoàn cảnh (6 tình huống), rồi điểm = hợp nhau + 1 × hợp gu.

**Lưu ý:** bản nhỏ có ảnh chỉ 60×80 điểm ảnh, còn lớp đoán nhãn được dạy trên ảnh lớn. Nếu đoán nhãn kém hẳn EXP-002, nguyên nhân có thể là ảnh nhỏ chứ chưa chắc là model; khi đó thử lại với bản ảnh lớn.

## Chấm gì

| Câu hỏi | Cách đo |
|---|---|
| A. Máy đoán nhãn ảnh mới đúng không? | Tỷ lệ trùng với nhãn shop: nhóm đồ, loại đồ, màu, phong cách |
| B. Bộ lọc có để lọt món sai không? | Trong 3 bộ đầu, bao nhiêu bộ vẫn sai quy tắc theo nhãn shop (ví dụ sandal lọt vào "trời mưa" vì máy tưởng là sneaker) |
| C. Onboarding có giúp hợp gu hơn không? | Vị trí hợp gu của top 10 trước và sau onboarding (0,5 = trung bình, 1 = hợp nhất) |
| D. Nhìn có ổn không? | Ảnh lookbook cho 3 gu × 6 tình huống, Minh xem bằng mắt. Không có "đáp án" cho bộ đẹp, nên phần này cần người xem |

**Đích tạm (để có mốc so):** B: lọt quy tắc dưới 10%. C: top 10 sau onboarding hợp gu từ 0,75 trở lên. D: Minh thấy đa số bộ đầu mỗi tình huống "mặc được".

## Kết quả

(Chờ chạy.)
