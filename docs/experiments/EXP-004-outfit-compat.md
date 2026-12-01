# EXP-004: Outfit engine, món nào hợp với món nào

- **Ngày:** 2026-12-01 (đã chạy trên Google Colab GPU, đạt đích)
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

Chạy ngày 2026-12-01 trên Google Colab (GPU T4, đọc ảnh khoảng 200 ảnh/giây, cả lần chạy vài phút). Dữ liệu: bản sao Polyvore Outfits trên Kaggle (định dạng `polyvore_item_metadata.json` + `images/<item_id>.jpg`), tên loại đồ trong bản này đã được đặt lại (ví dụ `jeans`, `heels`, `male jeans`). Học trên 3.000 bộ, chấm trên 3.000 bộ chưa thấy, trong đó **727 bộ kiểu đồ nam** (không có món nào rõ là đồ nữ; chỉ 82 bộ có món ghi rõ "male").

**Sửa lỗi trước khi đọc kết quả:** bản chạy trên Colab đếm nhầm 1.143 bộ kiểu đồ nam, vì cách nhận diện cũ chỉ biết tên loại kiểu "Men's ..." và bỏ sót `heels`, `booties`... của bản Kaggle này. Đã sửa cách nhận diện và chấm lại toàn bộ từ chính dấu vân tay đã tính trên Colab (không cần chạy lại). Số liệu dưới đây là bản đã sửa; chênh lệch so với bản cũ chỉ khoảng 1 điểm phần trăm.

**Bộ kiểu đồ nam (727 bộ), đích: hợp đôi ≥ 0,70, điền món ≥ 0,50, cả bộ ≥ 0,70**

| Dấu vân tay / cách chấm | Hợp đôi (AUC) | Điền món (FITB) | Cả bộ (AUC) |
|---|---|---|---|
| `image` / `cosine` (không học) | 0,62 | 0,50 | 0,72 |
| `image` / `pair-lr` | 0,70 | 0,56 | 0,82 |
| `attr` / `pair-lr` | 0,61 | 0,42 | 0,69 |
| **`hybrid` / `pair-lr`** | **0,70** | **0,57** | **0,83** |
| `hybrid` / `pair-mlp` | 0,69 | 0,54 | 0,81 |
| `hybrid+text` / `pair-lr` | 0,71 | 0,58 | 0,83 |

Đoán bừa: 0,50 / 0,25 / 0,50. Toàn bộ 3.000 bộ cho kết quả gần như giống hệt (ví dụ `hybrid` / `pair-lr`: 0,70 / 0,56 / 0,81). Bảng đủ 12 cách trong [results/exp004/summary.md](results/exp004/summary.md).

**Độ chắc chắn (điền món, bộ kiểu đồ nam, khoảng tin cậy 95% bằng bootstrap):**
- `hybrid` / `pair-lr`: 0,57 (0,53 đến 0,61), chắc chắn trên đích 0,50.
- Có học (`pair-lr`) hơn không học (`cosine`): +6,5 điểm (+2 đến +10), **có thật**.
- Thêm nhãn màu/thuộc tính vào ảnh (`hybrid` so với `image`): +0,6 điểm (−1,8 đến +2,6), **không rõ**.
- Thêm tên sản phẩm (`hybrid+text` so với `hybrid`): +1 điểm (−2 đến +4), **không rõ**.
- Mạng nơ-ron nhỏ (`pair-mlp`) so với hồi quy logistic (`pair-lr`): kém hơn 2,8 điểm (−0,7 đến +6,1), không hơn.
- 82 bộ có món ghi rõ "male": điền món 0,70 (`hybrid` / `pair-lr`), nhưng mẫu quá nhỏ để kết luận riêng.

Theo loại món bị giấu: đoán giày dễ nhất (0,57 đến 0,59), quần khó nhất (0,53).

## Kết luận và bước tiếp theo

1. **Đạt cả ba đích.** Model nhỏ (FashionCLIP + một lớp hồi quy logistic, huấn luyện vài giây) đoán được món nào hợp nhau tốt hơn hẳn đoán bừa: giấu một món, chọn đúng 57% trong 4 món cùng loại (đoán bừa 25%); phân biệt bộ thật với bộ ghép bừa đạt AUC 0,83. Riêng "hợp đôi" vừa chạm đích (0,70), là chỗ yếu nhất.
2. **"Giống nhau" không phải "hợp nhau".** Chỉ so độ giống (`cosine`) kém hơn rõ so với cách có học. Outfit engine cần một model học cặp, không dùng thẳng dấu vân tay tìm đồ giống.
3. **Nhãn màu và tên sản phẩm chưa giúp rõ ràng** ở bước này. Nhãn thuộc tính đứng riêng (`attr`) kém nhất; FashionCLIP đã tự chứa phần lớn thông tin cần cho phối đồ. Không cần thêm bước phân tích màu riêng cho phần "hợp nhau".
4. **Chọn cho Outfit engine:** dấu vân tay `hybrid` (giống Style model, một loại dấu vân tay dùng chung cho cả hai trụ cột) + cách chấm `pair-lr` (nhỏ, nhanh, dễ giải thích, không kém mạng nơ-ron).
5. **Hạn chế:** bộ kiểu đồ nam phần lớn là bộ "trung tính" (jeans, áo thun, giày) chứ không phải đồ nam thật; chỉ 82 bộ ghi rõ đồ nam. Gu Polyvore là gu cộng đồng mạng khoảng 2010 đến 2017.

**Bước tiếp theo đề xuất:**
- Học trên nhiều bộ hơn (bản Kaggle có hàng chục nghìn bộ; với GPU, đọc ảnh chỉ mất vài phút) để kéo "hợp đôi" lên rõ trên 0,70.
- Ghép thành bộ chấm điểm đầy đủ: điểm bộ đồ = hợp nhau (EXP-004) + hợp gu ("vector gu" của EXP-003) + hợp hoàn cảnh (quy tắc thời tiết/dịp, mốc 5), rồi thử chọn bộ đồ từ một tủ đồ nam mẫu (ảnh Fashion Product Images).
