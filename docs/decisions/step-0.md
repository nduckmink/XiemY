# Bước 0: các quyết định cần chốt

- **Ngày:** 2026-11-30
- **Trạng thái:** Đề xuất, chờ Minh duyệt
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

## Quyết định 2: Câu hỏi nghiên cứu đầu tiên

**Đề xuất:** Bắt đầu bằng **trích thuộc tính zero-shot** (Q2 trong research plan).

Câu hỏi cụ thể: *"Model có sẵn, không huấn luyện thêm gì, nhìn ảnh sản phẩm menswear và đoán đúng category, màu, họa tiết, phong cách được bao nhiêu phần trăm?"*

"Zero-shot" nghĩa là dùng model nguyên trạng, chỉ đưa ảnh và danh sách nhãn, không dạy thêm.

**So sánh 2 họ model:**
1. **Model "ghép ảnh với chữ"** (CLIP, FashionCLIP, Marqo-FashionSigLIP): nhanh, nhẹ, chạy được cả trên máy yếu.
2. **Model đa phương thức hỏi đáp** (ví dụ Qwen3-VL): chậm và nặng hơn nhưng "hiểu" ảnh sâu hơn.

**Thế nào là thành công (cho thí nghiệm EXP-001):**
- Chạy trọn vẹn trên khoảng **1.000 ảnh menswear** có nhãn sẵn, ra được một **bảng điểm** (Macro F1, tức điểm đúng trung bình đều cho mọi nhãn, kể cả nhãn hiếm) cho từng model và từng thuộc tính.
- Trả lời được 2 câu: (a) model chuyên thời trang có hơn model tổng quát không, hơn bao nhiêu; (b) thuộc tính nào model đã làm tốt, thuộc tính nào còn yếu và cần làm tiếp.
- **Ngưỡng tham khảo** (giả thuyết, sẽ chỉnh sau khi có số đầu tiên): category ≥ 0,85; màu ≥ 0,70; họa tiết và phong cách ≥ 0,60. Thuộc tính nào dưới ngưỡng là ứng viên cho bước fine-tune.

**Lý do:**
- Rẻ và nhanh nhất: không cần huấn luyện, chạy được trong vài giờ.
- Cho ngay một **mốc so sánh (baseline)**, thiếu nó thì mọi việc fine-tune sau này không biết là có tiến bộ thật hay không.
- Kết quả cũng kiểm tra luôn taxonomy ở Quyết định 1: nhãn nào model hay nhầm thường là nhãn định nghĩa chưa rõ.

**Phương án khác:**
- *Bắt đầu bằng tìm kiếm bằng ảnh/chữ (Q3)*: cũng nhanh, nhưng khó "cảm nhận" kết quả hơn với PO.
- *Bắt đầu bằng phối đồ (Q5)*: thú vị nhất, nhưng phụ thuộc vào việc hiểu sản phẩm đã tốt, nên để sau.

---

## Quyết định 3: Phần cứng

**Cần Minh trả lời:** Máy của Minh có card đồ họa NVIDIA không, loại gì và bao nhiêu GB VRAM? (Windows: mở Task Manager, tab Performance, mục GPU; hoặc gõ `nvidia-smi` trong Command Prompt.)

**Đề xuất mặc định (nếu chưa biết hoặc máy không có GPU NVIDIA mạnh):** Dùng **Google Colab**.
- Bản miễn phí có GPU T4 16 GB, đủ cho toàn bộ EXP-001 (CLIP chạy rất nhẹ; Qwen3-VL bản 4B chạy được).
- Nếu bản miễn phí hay bị ngắt, nâng lên Colab Pro (khoảng 10 USD/tháng), chỉ khi thật cần.

**Theo GPU của Minh:**

| Máy của Minh | Đề xuất |
|---|---|
| Không có GPU NVIDIA, hoặc dưới 8 GB VRAM | Colab. Máy chỉ dùng để đọc kết quả, sửa tài liệu. |
| NVIDIA 8 đến 12 GB (ví dụ RTX 3060, 4060) | Chạy CLIP/SigLIP trên máy; Qwen3-VL lớn dùng Colab. |
| NVIDIA 16 GB trở lên (ví dụ RTX 4080, 4090) | Chạy toàn bộ trên máy, không cần Colab. |

**Lý do:** Phase 1 chủ yếu là chạy model có sẵn và đánh giá, chưa huấn luyện nặng. Không cần trả tiền thuê GPU ngay.

**Phương án khác:**
- *Thuê GPU cloud theo giờ* (RunPod, Lambda, Vast.ai...): mạnh nhất, nhưng tốn tiền và phải tự cài đặt. Chỉ cân nhắc khi bắt đầu fine-tune.
- *Gọi API model thương mại* (Claude, GPT, Gemini) làm "mốc trần" để so sánh: hữu ích, tốn ít tiền cho 1.000 ảnh, nhưng là tùy chọn, không bắt buộc.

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

**Model ứng viên** (đều có trên Hugging Face):

| Model | Loại | Giấy phép (cần xác nhận) |
|---|---|---|
| OpenAI CLIP ViT-B/32 | Ghép ảnh với chữ, tổng quát (mốc so sánh) | MIT |
| Google SigLIP 2 | Ghép ảnh với chữ, tổng quát, mới hơn | Apache 2.0 |
| FashionCLIP (patrickjohncyh/fashion-clip) | Ghép ảnh với chữ, chuyên thời trang | MIT |
| Marqo-FashionSigLIP | Ghép ảnh với chữ, chuyên thời trang | Apache 2.0 |
| Qwen3-VL (bản 4B hoặc 8B Instruct) | Đa phương thức hỏi đáp | Apache 2.0 |

**Lưu ý:** Một số model đời trước (ví dụ Qwen2.5-VL bản 3B) có giấy phép "chỉ nghiên cứu", khác với bản 7B. Luôn xem đúng trang của từng bản.

**Phương án khác:**
- *Chỉ dùng dữ liệu giấy phép mở hoàn toàn (MIT, Apache, CC BY)*: an toàn hơn cho tương lai, nhưng mất DeepFashion và Polyvore, hai bộ chuẩn để so với các bài báo.
- *Tự chụp/tự gán nhãn ảnh*: sạch giấy phép tuyệt đối nhưng rất tốn công; chỉ nên làm một tập nhỏ (~200 ảnh) khi cần đo chất liệu và fit ở v1.

---

## Minh cần chuẩn bị

| # | Việc | Bắt buộc? | Ghi chú |
|---|---|---|---|
| 1 | Trả lời câu hỏi GPU ở Quyết định 3 | Có | Quyết định chạy ở đâu |
| 2 | Tạo tài khoản **Hugging Face** và một **access token** loại "Read" | Có | huggingface.co/settings/tokens. Token là bí mật: **không** dán vào chat hay repo, chỉ dán vào Colab Secrets hoặc biến môi trường trên máy |
| 3 | Tài khoản **Kaggle** (và API token nếu tải từ Kaggle) | Có | Để tải Fashion Product Images bản đầy đủ |
| 4 | Tài khoản **Google** dùng cho Colab, và một thư mục Google Drive trống khoảng 5 GB | Nếu dùng Colab | Lưu dữ liệu và kết quả giữa các phiên |
| 5 | Đăng ký DeepFashion | Chưa cần | Chỉ khi tới Q3 |
| 6 | API key Claude/GPT/Gemini | Không | Chỉ nếu muốn có "mốc trần" để so |

## Sau khi Minh duyệt, bước tiếp theo

1. Cập nhật `src/xiemy/taxonomy.py` theo Quyết định 1.
2. Ghi các dataset đã chọn vào `docs/datasets.md`.
3. Viết `docs/experiments/EXP-001-attr-zeroshot.md` và notebook chạy được trên Colab hoặc máy Minh.
