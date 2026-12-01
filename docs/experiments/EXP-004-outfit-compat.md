# EXP-004: Outfit engine, món nào hợp với món nào

- **Ngày:** 2026-12-01 (chuẩn bị xong, chờ chạy trên Kaggle)
- **Trụ cột:** Outfit engine (xem [ROADMAP](../../ROADMAP.md), mốc 6). Trả lời câu hỏi Q5 trong [research-plan](../research-plan.md): hai món đồ có phối được với nhau không.
- **Câu hỏi:** chỉ dùng FashionCLIP và vài lớp rất nhỏ, máy có học được "gu phối đồ" từ các bộ đồ người thật đã phối không? Thông tin màu (từ Vision model) có giúp không?
- **Giả thuyết (đích, trên các bộ kiểu đồ nam):**
  - Hợp đôi: AUC ≥ 0,70 (0,5 là đoán bừa).
  - Điền món còn thiếu (FITB): chọn đúng ≥ 50% trong 4 lựa chọn cùng loại (đoán bừa 25%).
  - Cả bộ: AUC ≥ 0,70.
- **Dữ liệu:** Polyvore (xem [datasets](../datasets.md)). Code nhận được cả hai bản phổ biến: **Polyvore Outfits** (Vasileva 2018, bản `nondisjoint`) và **Maryland Polyvore** (Han 2017), tùy bản nào có ảnh trên Kaggle. Bản dataset Kaggle gốc định dùng (`dnepozitek/maryland-polyvore-images`) đã không còn, nên notebook gắn hai dataset cộng đồng và tự chọn bản dùng được; log ghi rõ đã dùng bản nào. Chỉ giữ áo, quần, áo khoác, giày; bộ đồ phải còn ít nhất 3 món thuộc ít nhất 2 loại. Học trên tối đa 3.000 bộ của phần train, chấm điểm trên tối đa 3.000 bộ của phần valid + test; cả hai đều lấy hết các bộ kiểu đồ nam trước, phần còn lại chọn ngẫu nhiên. Seed 42.
- **Model / cấu hình:** `configs/exp-004-outfit-compat.yaml`, FashionCLIP (chọn ở EXP-002), lớp phân loại thuộc tính lấy nguyên từ EXP-002 (`results/exp002/heads_fashion-clip.json`). Chạy bằng `notebooks/04-exp004-outfit-kaggle.ipynb` (Kaggle) hoặc `notebooks/04b-exp004-outfit-colab.ipynb` (Google Colab, tải dữ liệu từ Kaggle bằng khóa API, lưu kết quả vào Google Drive), khoảng 20 đến 40 phút với GPU T4 (1 đến 1,5 tiếng trên CPU).

## Vì sao Polyvore

Đây là bộ dữ liệu phối đồ công khai được dùng nhiều nhất trong nghiên cứu: người dùng trang Polyvore tự ghép áo, quần, giày thành bộ. Ảnh có sẵn trên Kaggle nên anh chỉ cần "Add Input". Điểm yếu: phần lớn là đồ nữ. Với bản Maryland, chỉ khoảng 1.600 trong 13.500 bộ đủ điều kiện là kiểu đồ nam. Vì vậy:

- **Bộ kiểu đồ nam** (`menswear`) = bộ có ít nhất một món "Men's ...", hoặc không có món nào rõ là đồ nữ (váy, giày cao gót, trang điểm, khuyên tai...).
- Máy học trên mọi bộ (cách phối áo với quần, giày với quần khá giống nhau giữa nam và nữ), nhưng **điểm chính đọc trên các bộ kiểu đồ nam**.

## So sánh

**4 loại "dấu vân tay" cho mỗi món** (đều từ FashionCLIP):

| Tên | Là gì |
|---|---|
| `image` | Dấu vân tay ảnh gốc (512 số) |
| `attr` | Xác suất loại đồ, màu, họa tiết, phong cách từ lớp phân loại EXP-002 (khoảng 30 số). Dễ hiểu, có màu rõ ràng |
| `hybrid` | `image` + `attr`, đúng loại Style model đã chọn ở EXP-003 |
| `hybrid+text` | `hybrid` + dấu vân tay của tên sản phẩm (ví dụ "slim fit navy chinos") |

So `hybrid` với `image` cho biết **thêm nhãn màu có giúp phối đồ không** (EXP-003 thấy dấu vân tay gốc không nhạy với màu).

**3 cách chấm "hợp nhau" cho một cặp món**, đều rất nhẹ:

| Tên | Là gì |
|---|---|
| `cosine` | Không học gì: hai món "hợp" khi dấu vân tay giống nhau |
| `pair-lr` | Hồi quy logistic: học xem phần nào của dấu vân tay quan trọng khi phối, có tính loại cặp (áo-quần, quần-giày...) |
| `pair-mlp` | Như trên nhưng qua một mạng nơ-ron rất nhỏ (1 lớp ẩn 256) |

Điểm cả bộ = trung bình điểm của mọi cặp trong bộ.

## Ba bài kiểm tra

1. **Hợp đôi (pair AUC):** cặp thật (cùng một bộ) so với cặp đã đổi một món bằng món ngẫu nhiên.
2. **Điền món còn thiếu (FITB):** giấu một món, cho 4 lựa chọn, máy chọn món hợp nhất với phần còn lại.
3. **Cả bộ (outfit AUC):** bộ thật so với bộ đã đổi hết các món.

Món "giả" luôn **cùng loại** với món bị thay (thay quần bằng quần khác), và với bộ kiểu đồ nam thì lấy từ các bộ kiểu đồ nam. Như vậy máy không thể đoán đúng chỉ nhờ biết "bộ này thiếu quần" hay "món này là đồ nữ". Bài này khó hơn bài FITB gốc của Polyvore (lựa chọn sai ở đó có thể khác loại), nên **không so trực tiếp** với con số trong bài báo gốc (Bi-LSTM 68,6%).

## Kiểm tra quy trình trước khi chạy

Chạy thử trên máy của Claude với dữ liệu Polyvore thật nhưng chỉ dùng **tên sản phẩm** (TF-IDF, không ảnh, không FashionCLIP): FITB khoảng 0,39 trên toàn bộ và 0,44 trên bộ kiểu đồ nam (đoán bừa 0,25), cả bộ AUC khoảng 0,62 đến 0,69. Nghĩa là quy trình chấm hoạt động và có tín hiệu để học. Với dấu vân tay giả ngẫu nhiên thì mọi điểm về mức đoán bừa, đúng như mong đợi.

## Đầu ra

Trong `results/exp004/`: `summary.md` (bảng tổng hợp), `results.csv` (mọi điểm theo dấu vân tay × cách chấm × nhóm), `fitb_runs.csv` (từng câu hỏi điền món: món đúng, 4 lựa chọn, đúng/sai theo từng cách, để vẽ biểu đồ hoặc xem ví dụ), `fitb_by_group.csv` (FITB theo loại món bị giấu), `items.csv` (các món đã dùng), `meta.json`. File `emb_image.npy`, `emb_text.npy` không đưa lên git.

## Hạn chế đã biết

- Polyvore phần lớn là đồ nữ và là gu của cộng đồng Polyvore khoảng 2010 đến 2017; bộ kiểu đồ nam chỉ khoảng 300 bộ để chấm, nên điểm trên nhóm này dao động vài điểm phần trăm.
- Ảnh Polyvore là ảnh sản phẩm nền trắng, giống Fashion Product Images, nên lớp phân loại EXP-002 dùng lại được; nhưng nhãn màu, phong cách của chúng chưa được kiểm tra trên Polyvore.
- "Hợp nhau" ở đây là "đã từng được ai đó phối chung". Một cặp ghép ngẫu nhiên đôi khi cũng hợp, nên điểm tối đa thực tế thấp hơn 100%.
- Chưa dùng hoàn cảnh (thời tiết, dịp) và gu cá nhân; hai phần đó ghép vào ở bước sau của Outfit engine.

## Kết quả

Chưa chạy.

## Kết luận và bước tiếp theo

Chưa có.
