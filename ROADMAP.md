# XiemY Roadmap

Lộ trình nghiên cứu của XiemY. Mỗi mốc có ô đánh dấu: `[x]` là xong, `[ ]` là chưa. GitHub hiển thị thành ô tick, xem trực tiếp trên trang repo.

**Trạng thái:** ✅ xong · 🔄 đang làm · ⏳ chưa bắt đầu · ⏸️ tạm hoãn

**Cập nhật lần cuối:** 2026-11-30 (xong mốc 2)

---

## Tổng quan

| Giai đoạn | Mục tiêu | Trạng thái |
|---|---|---|
| [Bước 0](#bước-0-chuẩn-bị) | Chốt phạm vi, quy tắc, công cụ | ✅ |
| [Mốc 1](#mốc-1-baseline-zero-shot-exp-001) | Đo model nhỏ có sẵn đoán thuộc tính tốt tới đâu | ✅ |
| [Mốc 2](#mốc-2-dạy-thêm-lớp-phân-loại-nhỏ-exp-002) | Dạy thêm một lớp phân loại rất nhỏ | ✅ |
| [Mốc 3](#mốc-3-lora-exp-003-chỉ-khi-cần) | LoRA, chỉ khi mốc 2 chưa đạt | ⏸️ |
| [Mốc 4](#mốc-4-tìm-kiếm-bằng-ảnh-và-chữ-q3) | Tìm kiếm sản phẩm bằng ảnh và chữ | ⏳ (tiếp theo) |
| [Mốc 5](#mốc-5-phong-cách-và-phối-đồ-q4-q5) | Phong cách và phối đồ | ⏳ |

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

✅ Xong ngày 2026-11-30

**Kết quả chính:** FashionCLIP + lớp phân loại nhỏ đạt đích loại đồ 0,90, họa tiết 0,90, phong cách 0,87; màu gần đạt 0,74. Chọn FashionCLIP làm model chính. Chi tiết: [EXP-002](docs/experiments/EXP-002-linear-probe.md).

**Model:** FashionCLIP (chính), Marqo-FashionSigLIP (đối chứng). **Dữ liệu:** khoảng 6.000 ảnh đồ nam, 80% dạy, 20% kiểm tra. Chi tiết: [EXP-002](docs/experiments/EXP-002-linear-probe.md).

**Câu hỏi:** giữ nguyên model, chỉ gắn thêm một lớp phân loại rất nhỏ, điểm tăng được bao nhiêu?

**Xong khi:** biết model nào cộng lớp phân loại đạt đích: loại đồ ≥ 0,90; màu ≥ 0,75; họa tiết và phong cách ≥ 0,65; vẫn chạy trên CPU khoảng 10 ảnh/giây trở lên.

- [x] Code và notebook Kaggle cho EXP-002
- [x] Chạy notebook trên Kaggle
- [x] Dạy lớp phân loại cho từng thuộc tính, chấm điểm trên tập kiểm tra riêng
- [x] So với baseline mốc 1, ghi vào EXP-002
- [x] Minh duyệt: coi màu 0,74 là đủ, bỏ qua mốc 3, sang mốc 4

## Mốc 3: LoRA (EXP-003, chỉ khi cần)

⏸️ Tạm hoãn: mốc 2 đã gần đạt đích, chưa cần

- [ ] Chọn 1 model tốt nhất từ mốc 2
- [ ] LoRA trên GPU miễn phí của Kaggle
- [ ] So điểm và tốc độ với mốc 2

## Mốc 4: Tìm kiếm bằng ảnh và chữ (Q3)

⏳ Chưa bắt đầu

- [ ] Tìm sản phẩm giống ảnh, tìm sản phẩm bằng câu mô tả
- [ ] Chấm điểm Recall@K (trong K kết quả đầu có món đúng không)

## Mốc 5: Phong cách và phối đồ (Q4, Q5)

⏳ Chưa bắt đầu

- [ ] Phân loại phong cách tổng thể
- [ ] Dự đoán hai món đồ có phối được với nhau không

## Tạm hoãn

⏸️ Để sau Phase 1

- Phụ kiện, chất liệu, dáng (fit) trong taxonomy (cần tự gán nhãn)
- Mọi việc liên quan thương mại

---

## Cách cập nhật file này

Khi xong một việc: đổi `[ ]` thành `[x]`, đổi biểu tượng trạng thái của mốc nếu cần, sửa ngày "Cập nhật lần cuối".
