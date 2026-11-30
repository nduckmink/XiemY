# Bước 0: các quyết định cần chốt

- **Ngày:** 2026-11-30
- **Trạng thái:** Đã duyệt (2026-11-30). Bản 2, cập nhật theo phản hồi của Minh: máy không có GPU NVIDIA; chỉ dùng model nhỏ gọn, không dùng LLM hay model vision lớn.
- **Phạm vi:** Phase 1 (nghiên cứu cá nhân, chưa xét thương mại)

Mỗi mục có: đề xuất, lý do ngắn, phương án khác. Minh chỉ cần trả lời "đồng ý" hoặc chọn phương án khác cho từng mục.

---

## Quyết định 1: Phạm vi taxonomy menswear v0

**Đề xuất:** Thu hẹp v0 còn **4 nhóm đồ, 4 thuộc tính**.

| Nhóm | Loại cụ thể |
|---|---|
| Áo (top) | t-shirt, polo, shirt, sweater, hoodie |
| Áo khoác (outerwear) | jacket, blazer, coat |
| Quần (bottom) | jeans, chinos, trousers, shorts |
| Giày (footwear) | sneakers, loafers, boots, formal shoes, sandals |

| Thuộc tính | Giá trị |
|---|---|
| Màu (color) | black, white, grey, navy, blue, beige, brown, olive, other |
| Họa tiết (pattern) | solid, striped, checked, printed/graphic |
| Phong cách (style) | casual, smart-casual, formal, sporty |
| Nhóm và loại (category) | như bảng trên |

> **Cập nhật 2026-11-30 sau EXP-001:** bỏ smart-casual (chỉ 4 ảnh trong dữ liệu), gộp chinos vào trousers (nhãn chinos không đáng tin). Xem [EXP-001](../experiments/EXP-001-attr-zeroshot.md).

**Lý do:**
- Đây là những thứ **nhìn thấy được từ ảnh** và **đã có nhãn sẵn** trong dataset công khai, nên đo được ngay mà không phải tự gán nhãn nhiều.
- 4 nhóm này đủ để dựng một bộ outfit cơ bản (áo, khoác, quần, giày), phục vụ luôn câu hỏi phối đồ ở Q5 sau này.

**Tạm hoãn sang v1:**
- **Phụ kiện** (thắt lưng, đồng hồ, mũ, túi): ít ảnh, nhãn lộn xộn.
- **Chất liệu** và **dáng (fit)**: khó nhận ra từ ảnh catalog, dataset công khai gần như không có nhãn. Muốn đo thì phải tự gán nhãn.
- Các style khó định nghĩa như streetwear, minimal: dễ gây tranh cãi khi gán nhãn.

**Phương án khác:**
- *Giữ nguyên bản hiện tại trong `src/xiemy/taxonomy.py`* (5 nhóm, 5 thuộc tính): đầy đủ hơn nhưng chất liệu, fit, phụ kiện sẽ không có cách đo, kết quả bị "lủng".
- *Hẹp hơn nữa, chỉ áo và quần*: nhanh nhất, nhưng không đủ cho bài phối đồ.

---

## Nguyên tắc chung về model (Minh đã chốt)

- Ưu tiên **model nhỏ, gọn, dễ bảo trì**. Không dùng model ngôn ngữ lớn (LLM) hay model vision lớn cho tác vụ hiểu sản phẩm.
- Được phép **tinh chỉnh (fine-tune) hoặc LoRA** trên model vision/thời trang có sẵn.
- Mức trần đề xuất: **khoảng 400 triệu tham số trở xuống**, file model dưới khoảng 1,5 GB, và **chạy được trên CPU** (máy không cần card đồ họa) khi dùng. Để so sánh: một LLM đa phương thức phổ biến có 4 đến 8 tỷ tham số, tức lớn hơn 10 đến 50 lần.

---

## Quyết định 2: Câu hỏi nghiên cứu đầu tiên

**Đề xuất:** Bắt đầu bằng **trích thuộc tính** (Q2 trong research plan), đi theo 3 nấc từ rẻ đến tốn công, chỉ lên nấc sau khi nấc trước chưa đủ tốt.

Câu hỏi cụ thể: *"Một model nhỏ, chạy được trên CPU, nhìn ảnh sản phẩm menswear và đoán đúng loại đồ, màu, họa tiết, phong cách được tới đâu, và cần dạy thêm bao nhiêu để đạt mức dùng được?"*

| Nấc | Làm gì (nói đơn giản) | Chạy ở đâu | Thí nghiệm |
|---|---|---|---|
| A. Zero-shot | Dùng model nguyên trạng, chỉ đưa ảnh và danh sách nhãn bằng chữ, không dạy gì thêm | CPU hoặc GPU miễn phí, vài phút | EXP-001 |
| B. Linear probe | Giữ nguyên model, chỉ gắn thêm một "lớp phân loại" rất nhỏ (vài nghìn tham số) và dạy riêng lớp đó bằng ảnh có nhãn | CPU được, vài phút | EXP-002 |
| C. LoRA / fine-tune | Dạy thêm một phần nhỏ bên trong model để nó "quen mắt" với đồ nam hơn | GPU miễn phí (Kaggle/Colab), vài giờ | EXP-003, chỉ khi B chưa đạt |

**Model đem so** (đều nhỏ, xem bảng ở Quyết định 4): 2 model tổng quát (CLIP, SigLIP 2) và 2 model chuyên thời trang (FashionCLIP, Marqo-FashionSigLIP).

**Thế nào là thành công:**
- Nấc A cho một **bảng điểm** trên khoảng **1.000 ảnh menswear** có nhãn sẵn: điểm Macro F1 (điểm đúng trung bình đều cho mọi nhãn, kể cả nhãn hiếm) cho từng model, từng thuộc tính. Đây là **mốc so sánh (baseline)**.
- Trả lời được: model chuyên thời trang có hơn model tổng quát không, hơn bao nhiêu; thuộc tính nào còn yếu.
- **Đích cuối của Q2** (sau nấc B hoặc C, giả thuyết, sẽ chỉnh khi có số đầu tiên): loại đồ ≥ 0,90; màu ≥ 0,75; họa tiết và phong cách ≥ 0,65; **vẫn chạy được trên CPU** ở tốc độ khoảng 10 ảnh/giây trở lên.
- Ra được **một model nhỏ duy nhất** (model gốc cộng lớp phân loại hoặc phần LoRA kèm theo) mà đội nhỏ bảo trì được.

**Lý do:**
- Rẻ nhất trước: nấc A và B không cần GPU, làm trong một buổi.
- Có baseline thì mới biết fine-tune ở nấc C có tiến bộ thật hay không.
- Nấc B thường đã tăng điểm đáng kể mà gần như không làm model nặng thêm, rất hợp tiêu chí "gọn, dễ bảo trì".
- Kết quả cũng kiểm tra luôn taxonomy ở Quyết định 1: nhãn nào model hay nhầm thường là nhãn định nghĩa chưa rõ.

**Phương án khác:**
- *Bỏ qua zero-shot, fine-tune ngay*: nhanh tới kết quả tốt hơn, nhưng không có mốc để biết công fine-tune đáng bao nhiêu.
- *Huấn luyện một model phân loại ảnh thuần (ví dụ EfficientNet, MobileNet) từ đầu cho từng thuộc tính*: rất nhẹ, nhưng mỗi thuộc tính một model, khó bảo trì hơn và không tái dùng được cho tìm kiếm bằng chữ (Q3).
- *Bắt đầu bằng tìm kiếm (Q3) hoặc phối đồ (Q5)*: để sau, vì đều dựa trên việc hiểu sản phẩm đã tốt.

---

## Quyết định 3: Phần cứng

**Tình hình:** Máy của Minh không có GPU NVIDIA phù hợp. Không sao: với model nhỏ như trên, Phase 1 không cần mua hay thuê GPU.

**Đề xuất:** Dùng **Kaggle Notebooks** làm nơi làm việc chính.
- Miễn phí, chạy trên trình duyệt, không cài gì lên máy.
- Có GPU miễn phí khoảng **30 giờ mỗi tuần** (theo Kaggle công bố, có thể thay đổi), dư sức cho cả nấc C (LoRA).
- Bộ dữ liệu chính (Fashion Product Images) **nằm sẵn trên Kaggle**, gắn vào notebook là dùng, không phải tải về.
- Notebook và kết quả lưu lại trong tài khoản Kaggle, mở lại lúc nào cũng được.

**Vai trò của máy Minh:** đọc kết quả, xem tài liệu. Nếu muốn, máy vẫn chạy được nấc A và B bằng CPU (chỉ cần cài Python), nhưng không bắt buộc.

**Phương án khác:**
- *Google Colab bản miễn phí*: tương tự, GPU T4 miễn phí nhưng hay bị ngắt giữa chừng và phải tự tải dữ liệu vào Google Drive. Dùng làm dự phòng.
- *Chạy hoàn toàn trên CPU của máy Minh*: được cho nấc A, B; nấc C sẽ rất chậm (có thể cả ngày).
- *Thuê GPU cloud theo giờ* (RunPod, Vast.ai, Lambda...): khoảng 0,2 đến 0,5 USD/giờ cho GPU nhỏ, nhưng phải tự cài đặt. Chỉ cân nhắc nếu hết quota miễn phí.

---

## Quyết định 4: Quy tắc dữ liệu và danh sách ứng viên

**Đề xuất quy tắc:**
1. Chỉ dùng dataset và model có **giấy phép cho phép nghiên cứu**; ghi giấy phép vào `docs/datasets.md` **trước khi tải**.
2. **Không cào (scrape) ảnh** từ web bán hàng, mạng xã hội.
3. Dữ liệu không đưa lên git (đã cấu hình sẵn thư mục `data/`). Không chia sẻ lại dataset cho người khác.
4. Dataset "chỉ phi thương mại" được dùng trong Phase 1, nhưng **đánh dấu rõ**, vì nếu sau này làm sản phẩm thì phải thay.

**Dataset ứng viên** (giấy phép ghi theo hiểu biết hiện tại, sẽ kiểm tra lại trên trang gốc trước khi tải):

| Dataset | Nội dung | Giấy phép (cần xác nhận) | Dùng cho | Ưu tiên |
|---|---|---|---|---|
| **Fashion Product Images** (Kaggle, có bản nhỏ trên Hugging Face) | ~44k ảnh sản phẩm nền trắng, có giới tính (lọc được đồ nam), loại đồ, màu, mục đích (casual/formal/sports) | Trang Kaggle ghi MIT | EXP-001 (chính) | **1** |
| **Fashionpedia** | ~48k ảnh người mặc đồ, 46 loại, ~290 thuộc tính chi tiết | Nhãn CC BY 4.0; ảnh từ Flickr, giấy phép riêng từng ảnh | Họa tiết, chi tiết; kiểm tra trên ảnh "đời thực" | 2 |
| **DeepFashion (In-Shop / Category & Attribute)** | Ảnh sản phẩm và người mẫu, ~1.000 thuộc tính | Chỉ nghiên cứu phi thương mại, phải đăng ký | Tìm kiếm (Q3), thuộc tính | 3 |
| **Polyvore Outfits** | Bộ outfit do người dùng phối | Chỉ nghiên cứu | Phối đồ (Q5), để sau | Sau |
| **H&M Personalized Fashion Recommendations** (Kaggle) | Ảnh và thuộc tính sản phẩm H&M, lịch sử mua | Theo luật cuộc thi Kaggle, cần đọc kỹ | Tham khảo, để sau | Sau |

**Model ứng viên** (đều nhỏ, có trên Hugging Face, chạy được trên CPU; số tham số là xấp xỉ):

| Model | Loại | Kích thước | Giấy phép (cần xác nhận) |
|---|---|---|---|
| OpenAI CLIP ViT-B/32 | Ghép ảnh với chữ, tổng quát (mốc so sánh) | ~150 triệu | MIT |
| Google SigLIP 2 (bản base) | Ghép ảnh với chữ, tổng quát, mới hơn | ~375 triệu | Apache 2.0 |
| FashionCLIP (patrickjohncyh/fashion-clip) | Ghép ảnh với chữ, chuyên thời trang | ~150 triệu | MIT |
| Marqo-FashionSigLIP | Ghép ảnh với chữ, chuyên thời trang | ~200 triệu | Apache 2.0 |

"Ghép ảnh với chữ" nghĩa là model biến ảnh và câu chữ thành cùng một dạng số để so khớp. Nhờ vậy một model dùng được cho cả trích thuộc tính (Q2) lẫn tìm kiếm bằng ảnh và chữ (Q3), đỡ phải bảo trì nhiều model.

**Không dùng:** LLM đa phương thức (Qwen-VL, LLaVA...) và model vision cỡ lớn (ViT-L trở lên), theo nguyên tắc chung ở trên.

**Phương án khác:**
- *Chỉ dùng dữ liệu giấy phép mở hoàn toàn (MIT, Apache, CC BY)*: an toàn hơn cho tương lai, nhưng mất DeepFashion và Polyvore, hai bộ chuẩn để so với các bài báo.
- *Tự chụp/tự gán nhãn ảnh*: sạch giấy phép tuyệt đối nhưng rất tốn công; chỉ nên làm một tập nhỏ (~200 ảnh) khi cần đo chất liệu và fit ở v1.

---

## Minh cần chuẩn bị

| # | Việc | Bắt buộc? | Ghi chú |
|---|---|---|---|
| 1 | Tạo tài khoản **Kaggle** và **xác minh số điện thoại** trong phần Settings | Có | Kaggle chỉ bật GPU và Internet cho notebook sau khi xác minh điện thoại |
| 2 | Tạo tài khoản **Hugging Face** và một **access token** loại "Read" | Nên có | huggingface.co/settings/tokens. Các model trên đều công khai, token giúp tải ổn định hơn. Token là bí mật: **không** dán vào chat hay repo, chỉ dán vào mục Secrets của Kaggle (Add-ons > Secrets) |
| 3 | Tài khoản Google cho Colab | Không | Chỉ khi cần dự phòng |
| 4 | Đăng ký DeepFashion | Chưa cần | Chỉ khi tới Q3 |

## Sau khi Minh duyệt, bước tiếp theo

1. Cập nhật `src/xiemy/taxonomy.py` theo Quyết định 1.
2. Ghi các dataset và model đã chọn vào `docs/datasets.md`.
3. Viết `docs/experiments/EXP-001-attr-zeroshot.md` và một notebook mở được trên Kaggle (nấc A), sau đó EXP-002 (nấc B).
