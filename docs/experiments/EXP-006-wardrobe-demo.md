# EXP-006: Outfit engine thử trên tủ đồ nam mẫu (ảnh sản phẩm thật)

- **Ngày:** 2026-12-02 (đã chạy trên Colab, khoảng 40 giây sau khi có ảnh)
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

20 tủ đồ, mỗi tủ 20 món (8 áo, 5 quần, 5 giày, 2 áo khoác: bộ ảnh chỉ còn 41 áo khoác nam chưa bị EXP-002 dùng). Số liệu đầy đủ: [results/exp006/summary.md](results/exp006/summary.md).

**A. Máy đoán nhãn ảnh mới (598 ảnh, ảnh chỉ 60×80):** nhóm đồ 98,5%, loại đồ 92%, màu 82%, phong cách 83%. Gần bằng EXP-002 trên ảnh lớn, nên ảnh nhỏ không phải vấn đề.

**B và C. Theo tình huống**

| Tình huống | Số bộ còn lại sau lọc | Hợp gu top 10: trước → sau onboarding | Bộ lọt quy tắc (top 3) |
|---|---|---|---|
| Không ràng buộc | 560 | 0,49 → **0,76** | 2% |
| Trời mát, đi chơi | 159 | 0,48 → 0,70 | 5% |
| Trời mưa | 121 | 0,49 → 0,67 | 6% |
| Đi tập thể thao | 36 | 0,45 → 0,53 | 4% |
| Nóng, đi làm | 32 | 0,45 → 0,57 | **15%** |
| Tiệc tối trang trọng | 23 | 0,45 → 0,54 | **26%** |

- **Onboarding có tác dụng rõ:** chỉ 20 lần quẹt mà top 10 từ mức trung bình (0,49) lên nhóm 24% hợp gu nhất khi tủ còn nhiều lựa chọn. Khi bộ lọc chỉ để lại vài chục bộ thì gu ít chỗ để phát huy (0,53 đến 0,57).
- **Lọt quy tắc ở "nóng đi làm" và "tiệc tối" vượt đích 10%.** Nguyên nhân chính: đồ shop ghi là thể thao nhưng máy đoán là casual (10 trên 60 món thể thao), nên lọt qua quy tắc "không đồ thể thao". Ngoài ra có 3 đôi sneaker bị đoán là giày tây. Hai tình huống này còn ít bộ, nên một món lọt là lên top ngay.
- Hai tình huống bắt buộc áo khoác: 5% đến 10% tủ không còn bộ nào, vì mỗi tủ chỉ có 2 áo khoác.

**D. Xem lookbook bằng mắt (nhận xét của Claude, chờ Minh xem thêm):**
- Gu thanh lịch ra đúng chất: sơ mi xám + quần âu đen + giày tây, blazer + polo. Đi mưa thì đổi sang sneaker trắng vì quy tắc bỏ giày tây.
- Gu năng động: hoodie + quần short + sneaker cho đi tập và không ràng buộc là hợp lý. "Tiệc tối" của gu này lại chọn áo khoác caro casual với giày tây, hơi lệch: gu kéo về casual, còn quy tắc tiệc tối chưa cấm áo khoác casual.
- Đi tập của gu thanh lịch chọn dép sandal: quy tắc "đi tập" chưa cấm sandal.
- 3 bộ đầu thường trùng 2 đến 3 món (cùng một quần âu đen), nên gợi ý thiếu đa dạng.

## Kết luận và bước tiếp theo

1. **Đi từ ảnh tới gợi ý trên đồ mới chạy được:** máy tự đoán nhãn đủ tốt (loại đồ 92%), onboarding 20 lần quẹt đẩy gợi ý về đúng gu, mô hình hợp nhau học từ Polyvore dùng được cho ảnh sản phẩm khác nguồn.
2. **Cần sửa trước khi làm demo:**
   - Lọc an toàn hơn: loại món nếu khả năng là đồ thể thao (hoặc giày thể thao) vượt khoảng 30%, thay vì chỉ khi đó là nhãn có khả năng cao nhất.
   - Bổ sung quy tắc: đi tập bỏ sandal; tiệc tối chỉ nhận áo khoác là blazer.
   - Đa dạng hóa top 3: không cho hai bộ đầu trùng quá 1 món.
3. Sau đó thử với ảnh tủ đồ tự chụp của Minh, và nên thử thêm bản ảnh lớn nếu muốn đủ áo khoác.
