# XiemY Roadmap

Lộ trình nghiên cứu của XiemY. Mỗi mốc có ô đánh dấu: `[x]` là xong, `[ ]` là chưa. GitHub hiển thị thành ô tick, xem trực tiếp trên trang repo.

**Trạng thái:** ✅ xong · 🔄 đang làm · ⏳ chưa bắt đầu · ⏸️ tạm hoãn

**Cập nhật lần cuối:** 2026-12-02 (EXP-006 có kết quả)

---

## 4 trụ cột của sản phẩm

| Trụ cột | Làm gì | Trạng thái |
|---|---|---|
| **Vision model** | Nhận diện quần áo, thuộc tính, màu sắc | ✅ (mốc 1, 2) |
| **Style model** | Dấu vân tay (embedding), phân loại phong cách, sở thích | ✅ (mốc 2, 4) |
| **Context engine** | Thời tiết, lịch trình, địa điểm, dịp | ⏳ |
| **Outfit engine** | Chấm điểm, lọc, phối trang phục | 🔄 (mốc 6) |

Thứ tự làm: Vision model là nền cho Style model. Outfit engine cần dấu vân tay và hồ sơ sở thích của Style model để chọn đồ trong tủ, và cần Context engine để biết hôm nay mặc cho dịp gì.

## Tổng quan các mốc

| Giai đoạn | Trụ cột | Mục tiêu | Trạng thái |
|---|---|---|---|
| [Bước 0](#bước-0-chuẩn-bị) | | Chốt phạm vi, quy tắc, công cụ | ✅ |
| [Mốc 1](#mốc-1-baseline-zero-shot-exp-001) | Vision | Đo model nhỏ có sẵn đoán thuộc tính tốt tới đâu | ✅ |
| [Mốc 2](#mốc-2-dạy-thêm-lớp-phân-loại-nhỏ-exp-002) | Vision | Dạy thêm một lớp phân loại rất nhỏ | ✅ |
| [Mốc 3](#mốc-3-lora-chỉ-khi-cần) | Vision | LoRA, chỉ khi mốc 2 chưa đạt | ⏸️ |
| [Mốc 4](#mốc-4-dấu-vân-tay-phong-cách-và-học-sở-thích-exp-003) | Style | Dấu vân tay có gom đúng phong cách không, học sở thích từ vài lượt thích/chê | ✅ |
| [Mốc 5](#mốc-5-context-engine) | Context | Gắn thời tiết, dịp với thuộc tính đồ | ⏳ |
| [Mốc 6](#mốc-6-outfit-engine) | Outfit | Chấm điểm và phối đồ | 🔄 |

Nguyên tắc xuyên suốt (đã chốt ở [Bước 0](docs/decisions/step-0.md)): chỉ dùng model nhỏ (khoảng 400 triệu tham số trở xuống, chạy được trên CPU), không dùng LLM hay model vision lớn, chạy trên Kaggle Notebooks miễn phí, chỉ dùng dữ liệu có giấy phép nghiên cứu.

---

## Bước 0: Chuẩn bị

✅ Xong ngày 2026-11-30

- [x] Viết tầm nhìn sản phẩm ([vision v0.2](docs/vision/v02.md))
- [x] Dựng khung repo nghiên cứu
- [x] Chốt 4 quyết định: taxonomy, câu hỏi đầu tiên, phần cứng, quy tắc dữ liệu ([step-0.md](docs/decisions/step-0.md))
- [x] Minh tạo tài khoản Kaggle
- [ ] Minh tạo token Hugging Face (nên có, không bắt buộc)

## Mốc 1: Baseline zero-shot (EXP-001)

Trụ cột: Vision model.

✅ Xong ngày 2026-11-30

**Kết quả chính:** model chuyên thời trang hơn rõ model tổng quát cùng cỡ (FashionCLIP hơn CLIP: màu +0,22, phong cách +0,24). Chưa model nào đạt đích ở loại đồ (cao nhất 0,83) và màu (0,65), nên cần mốc 2. Chi tiết: [EXP-001](docs/experiments/EXP-001-attr-zeroshot.md).

**Câu hỏi:** 4 model nhỏ, dùng nguyên trạng, đoán đúng loại đồ, màu, họa tiết, phong cách của ảnh đồ nam được bao nhiêu?

**Xong khi:** có bảng điểm cho 4 model × 4 thuộc tính trên khoảng 1.000 ảnh, và kết luận ghi trong [EXP-001](docs/experiments/EXP-001-attr-zeroshot.md).

- [x] Cập nhật taxonomy v0 trong code
- [x] Code đọc dữ liệu Fashion Product Images và quy đổi nhãn về taxonomy
- [x] Code chạy zero-shot cho 4 model và chấm điểm (Macro F1)
- [x] Notebook chạy trên Kaggle
- [x] Chạy notebook trên Kaggle (CPU), lấy bảng điểm
- [x] Ghi kết quả và kết luận vào EXP-001
- [x] Minh duyệt chỉnh taxonomy: bỏ smart-casual, gộp chinos vào trousers

## Mốc 2: Dạy thêm lớp phân loại nhỏ (EXP-002)

Trụ cột: Vision model.

✅ Xong ngày 2026-11-30

**Kết quả chính:** FashionCLIP + lớp phân loại nhỏ đạt đích loại đồ 0,90, họa tiết 0,90, phong cách 0,87; màu gần đạt 0,74. Chọn FashionCLIP làm model chính. Chi tiết: [EXP-002](docs/experiments/EXP-002-linear-probe.md).

**Model:** FashionCLIP (chính), Marqo-FashionSigLIP (đối chứng). **Dữ liệu:** khoảng 6.000 ảnh đồ nam, 80% dạy, 20% kiểm tra. Chi tiết: [EXP-002](docs/experiments/EXP-002-linear-probe.md).

**Câu hỏi:** giữ nguyên model, chỉ gắn thêm một lớp phân loại rất nhỏ, điểm tăng được bao nhiêu?

**Xong khi:** biết model nào cộng lớp phân loại đạt đích: loại đồ ≥ 0,90; màu ≥ 0,75; họa tiết và phong cách ≥ 0,65; vẫn chạy trên CPU khoảng 10 ảnh/giây trở lên.

- [x] Code và notebook Kaggle cho EXP-002
- [x] Chạy notebook trên Kaggle
- [x] Dạy lớp phân loại cho từng thuộc tính, chấm điểm trên tập kiểm tra riêng
- [x] So với baseline mốc 1, ghi vào EXP-002
- [x] Minh duyệt: coi màu 0,74 là đủ, bỏ qua mốc 3, sang Style model

## Mốc 3: LoRA (chỉ khi cần)

Trụ cột: Vision model. ⏸️ Tạm hoãn: mốc 2 đã gần đạt đích, chưa cần

- [ ] Chọn 1 model tốt nhất từ mốc 2
- [ ] LoRA trên GPU miễn phí của Kaggle
- [ ] So điểm và tốc độ với mốc 2

## Mốc 4: Dấu vân tay phong cách và học sở thích (EXP-003)

Trụ cột: Style model. ✅ Xong ngày 2026-12-01

**Kết quả chính:** đạt cả hai đích. 8,7/10 món giống nhất cùng phong cách; với 5 thích + 5 chê, 6 đến 8 món trong 10 món gợi ý đúng gu (chọn bừa 1,5). Chọn dấu vân tay `hybrid` và "vector gu" (`centroid`). Điểm yếu: màu. Chi tiết: [EXP-003](docs/experiments/EXP-003-style-model.md).

**Câu hỏi:** (A) dấu vân tay ảnh của FashionCLIP có đặt các món cùng phong cách, cùng loại, cùng màu gần nhau không? (B) chỉ từ vài lượt thích/chê, máy có đoán được gu của một người không? Chi tiết: [EXP-003](docs/experiments/EXP-003-style-model.md).

**Xong khi:** (A) trong 10 món giống nhất, ít nhất 8 món cùng phong cách; (B) với 5 thích + 5 chê, ít nhất 5 trong 10 món gợi ý đúng gu (người dùng giả lập). Nếu chưa đạt thì biết vì sao và cách sửa.

Phân loại phong cách (casual, formal, sporty) đã có từ mốc 2 (0,87), nên mốc này tập trung vào dấu vân tay và sở thích.

- [x] Code và notebook Kaggle cho EXP-003
- [x] Chạy notebook trên Kaggle
- [x] Ghi kết quả và kết luận vào EXP-003
- [x] Chọn loại dấu vân tay và cách học sở thích dùng cho Outfit engine: `hybrid` + `centroid`

## Mốc 5: Context engine

Trụ cột: Context engine. ⏳ Chưa bắt đầu

- [ ] Quy tắc nối thời tiết (nhiệt độ, mưa) và dịp (đi làm, dự tiệc, thể thao) với thuộc tính đồ
- [ ] Nguồn dữ liệu thời tiết miễn phí, lịch trình và địa điểm giả lập

## Mốc 6: Outfit engine

Trụ cột: Outfit engine. 🔄 Đang làm (EXP-004 xong, đạt đích; EXP-005 bộ máy v0 xong)

**Kết quả bước 1:** trên 727 bộ kiểu đồ nam, giấu một món và cho 4 lựa chọn cùng loại thì chọn đúng 57% (đoán bừa 25%); hợp đôi AUC 0,70; cả bộ AUC 0,83. Chọn dấu vân tay `hybrid` + hồi quy logistic theo cặp (`pair-lr`). Nhãn màu và tên sản phẩm chưa giúp rõ. Chi tiết: [EXP-004](docs/experiments/EXP-004-outfit-compat.md).

**Câu hỏi bước 1:** chỉ dùng FashionCLIP và vài lớp rất nhỏ, máy có đoán được hai món đồ có phối được với nhau không? Học từ khoảng 2 vạn bộ đồ người dùng Polyvore tự phối. Chi tiết: [EXP-004](docs/experiments/EXP-004-outfit-compat.md).

**Xong bước 1 khi:** trên các bộ kiểu đồ nam, phân biệt cặp đồ thật với cặp ghép bừa đạt AUC ≥ 0,70; giấu một món và cho 4 lựa chọn cùng loại thì chọn đúng ≥ 50% (đoán bừa 25%).

- [x] Chọn dữ liệu phối đồ công khai, ghi giấy phép ([datasets](docs/datasets.md))
- [x] Code và notebook Kaggle cho EXP-004
- [x] Chạy notebook (Google Colab GPU)
- [x] Ghi kết quả và kết luận vào EXP-004, chọn cách chấm "hợp nhau": `hybrid` + `pair-lr`
- [x] Chấm điểm bộ đồ = hợp nhau + hợp gu, quy tắc hoàn cảnh chỉ để lọc, chọn từ tủ đồ mẫu ([EXP-005](docs/experiments/EXP-005-outfit-engine-v0.md)): bộ thật vào top 10 gấp 16 lần chọn bừa; w = 1 cho top 10 hợp gu nhóm 17% đầu mà vẫn hợp nhau nhóm 5% đầu
- [x] Thử trên tủ đồ nam mẫu từ ảnh sản phẩm thật, có onboarding quẹt thích/không thích ([EXP-006](docs/experiments/EXP-006-wardrobe-demo.md)): đoán loại đồ 92% trên ảnh mới; 20 lần quẹt đưa top 10 từ hợp gu trung bình lên nhóm 24% đầu; bộ lọc còn lọt 15 đến 26% ở "nóng đi làm" và "tiệc tối"
- [x] Sửa bộ lọc (ngưỡng an toàn, bảng dress code v1), đa dạng hóa top 3, gợi ý món còn thiếu ([EXP-007](docs/experiments/EXP-007-safer-filters.md)): chạy trong EXP-008, lọt quy tắc "nóng đi làm" 15% → 3,5%, "tiệc tối" 26% → 13%
- [x] Model chấm "hợp dịp" + "nhu cầu" thay bảng quy tắc ([EXP-008](docs/experiments/EXP-008-occasion-model.md)): zero-shot kém quy tắc EXP-007 ở cả 3 dịp đo được; nhu cầu "ra dáng sếp", "lịch lãm" đi đúng hướng, "trẻ trung", "thoải mái", "đơn giản" chưa; bản Kaggle không có tên bộ để học
- [ ] Lớp lọc EXP-007 + model xếp hạng, học "hợp dịp" từ lượt quẹt theo dịp ([EXP-009](docs/experiments/EXP-009-swipe-learning.md)): lớp lọc cần giữ; câu mô tả giúp +0,04, quẹt 20 lượt thêm +0,03 (yếu, nhiễu); chốt thiết kế, cần thử với người thật
- [x] Học "hợp dịp" từ dữ liệu có nhãn dịp: tên bộ Polyvore + kiểm tra độc lập trên FashionStylist ([EXP-010](docs/experiments/EXP-010-occasion-data.md)): học từ tên bộ hơn câu mô tả (đi làm AUC 0,53 → 0,80), chưa thay được lớp lọc; tiệc tối, mưa thiếu dữ liệu
- [x] Điểm khởi đầu học từ tên bộ + lớp lọc + lượt quẹt ([EXP-011](docs/experiments/EXP-011-learned-start.md)): đi làm 0 lượt 0,56 → 0,61, các dịp khác bằng nhau; chốt thiết kế, hết phần mô phỏng
- [ ] Demo trên tủ đồ thật của Minh ([demo](docs/demo-real-wardrobe.md), notebook 12): chờ Minh dùng thử
- [ ] Chọn hướng tiếp cho "hợp dịp": kết hợp lọc + điểm model, hoặc tìm dữ liệu có nhãn dịp để học
- [ ] Thử trên ảnh tủ đồ tự chụp của Minh

## Tạm hoãn

⏸️ Để sau Phase 1

- Phụ kiện, chất liệu, dáng (fit) trong taxonomy (cần tự gán nhãn)
- Mọi việc liên quan thương mại

---

## Cách cập nhật file này

Khi xong một việc: đổi `[ ]` thành `[x]`, đổi biểu tượng trạng thái của mốc nếu cần, sửa ngày "Cập nhật lần cuối".
