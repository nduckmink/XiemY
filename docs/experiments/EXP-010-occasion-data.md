# EXP-010: Học "hợp dịp" từ dữ liệu có nhãn dịp

- **Ngày:** 2026-12-02 (Minh đã chạy trên Colab, khoảng 65 giây; 16 tủ đồ)
- **Trụ cột:** Outfit engine (mốc 6).
- **Vì sao:** sau EXP-009b, Minh chọn (2026-12-02) "Tìm dữ liệu có nhãn dịp" thay vì chỉnh tiếp trên người dùng giả lập.
- **Code:** `src/xiemy/experiments/exp010.py` (dùng lại phần học của EXP-008), `scripts/run_exp010_occasion_data.py`, notebook `notebooks/10-exp010-occasion-data-colab.ipynb`. `scripts/fetch_polyvore_kaggle.py --titles-only` giờ tải file tên bộ từ Hugging Face trước, rồi mới thử Kaggle.

## Đã tìm những gì

| Nguồn | Có gì | Dùng được không |
|---|---|---|
| Polyvore Outfits, tên bộ (`polyvore_outfit_titles.json`, bản sao trên Hugging Face `Stylique/Polyvore`, khoảng 7 MB) | Khoảng 68.000 bộ, người dùng tự đặt tên ("office look", "gym day"...). Cùng mã món với dữ liệu EXP-004. Khoảng 90% đồ nữ. | **Có**, dùng để học. Nhãn yếu (lấy từ từ khóa trong tên). |
| FashionStylist V1 (2026, GitHub `recsys-benchmark/FashionStylist`) | 300 bộ đồ nam, stylist ghi dịp: Home 108, Travel 86, Social 58, School 38, Sports 10 (và Business khi ghép). Chỉ có chữ, không có ảnh. Chỉ dành cho nghiên cứu. | **Có**, dùng để kiểm tra độc lập (thô, vì là chữ). |
| Shoplook-Occasion (2023) | 4.752 bộ, 8 dịp (đi làm, hẹn hò, dự cưới, tiệc...) | Không công bố để tải. |
| FashionKE (2019, Instagram) | Ảnh có nhãn dịp | Tác giả không công bố. |
| Street Fashion Style (Zenodo), Paperdoll/Chictopia | Ảnh đường phố có thẻ dịp | Chưa kiểm tra, ảnh cả người chứ không phải từng món, phần lớn đồ nữ. |
| Fashion Product Images (đang dùng) | Nhãn mục đích của shop (Casual, Formal, Sports, Party...) | Đang dùng làm thước đo, nên không dùng để học. |

## Cách làm

1. **Học:** như phần "learned" của EXP-008. Bộ có tên chứa từ khóa của dịp (ví dụ "office", "work" cho đi làm) là ví dụ dương. Mỗi dịp một hồi quy logistic nhỏ trên ảnh món đồ (cần ít nhất 30 bộ có từ khóa). Từ khóa giữ nguyên như EXP-008.
2. **So sánh trên 20 tủ đồ mới** (giống EXP-008): quy tắc EXP-007, zero-shot, và học từ tên bộ. Đo tỷ lệ đồ Sports / Formal trong 3 bộ đầu theo nhãn shop.
3. **Kiểm tra trên Polyvore:** AUC trên các bộ để riêng, học so với zero-shot.
4. **Kiểm tra độc lập trên FashionStylist (đồ nam):** mỗi món được mã hóa từ mô tả chữ (màu, tên, phong cách) bằng phần chữ của FashionCLIP. Điểm bộ = trung bình các món. AUC: các bộ stylist ghi Business / Social / Sports có được xếp trên các bộ khác cho dịp đi làm / tiệc tối / đi tập không. Model học trên ảnh nhưng ở đây áp lên chữ, nên chỉ là kiểm tra thô.

## Dự đoán và quy tắc quyết định (ghi trước khi chạy)

- Ít nhất 50% bộ của EXP-004 tìm được tên. Nếu không, mã bộ không khớp và kết quả không dùng được.
- Trên Polyvore, AUC của model học cao hơn zero-shot ở các dịp có model.
- Trên tủ đồ: model học đạt ít nhất mức quy tắc EXP-007 (đi tập Sports ≥ 28%, tiệc tối Formal ≥ 50%).
- FashionStylist: AUC của model học ≥ 0,6 ở Business và Sports (Sports chỉ có khoảng 10 bộ, nên rất nhiễu).
- Nếu model học hơn zero-shot cả trên Polyvore lẫn FashionStylist: thay câu mô tả bằng model học làm điểm khởi đầu trong thiết kế EXP-009 (vẫn giữ lớp lọc và lượt quẹt).
- Nếu không hơn: giữ thiết kế EXP-009. Dữ liệu dịp thật sẽ đến từ lượt quẹt của người dùng.

## Kết quả

Chi tiết: `docs/experiments/results/exp010/`.

**Tên bộ:** 100% bộ của EXP-004 tìm được tên (mã khớp). Số bộ huấn luyện có từ khóa: đi làm 92, cuối tuần 121, đi tập 60, mưa 18, tiệc tối 17. Mưa và tiệc tối dưới mốc 30 nên không có model, vẫn dùng zero-shot.

**Polyvore, bộ để riêng (AUC, 0,5 = đoán bừa):**

| Dịp | Zero-shot | Học từ tên bộ |
|---|---|---|
| Đi làm | 0,53 | **0,80** |
| Cuối tuần | 0,59 | 0,61 |
| Đi tập | 0,88 | **0,91** |

**FashionStylist, đồ nam do stylist ghi dịp (AUC):**

| Nhãn stylist | Số bộ | Zero-shot | Học |
|---|---|---|---|
| Sports → đi tập | 10 | 0,61 | **0,83** |
| Social → tiệc tối | 58 | 0,64 | (không có model) |
| Business → đi làm | 0 | | |

Phần đồ nam của FashionStylist không có bộ nào ghi Business (chỉ có Home, Travel, Social, School, Sports), nên không kiểm tra được dịp đi làm. Ghi chú "Business khi ghép" trong phần dự đoán là sai.

**Trên 20 tủ đồ mới (nhãn shop, 3 bộ đầu, không có lớp lọc trừ quy tắc thời tiết):**

| Dịp | Quy tắc EXP-007 | Zero-shot | Học |
|---|---|---|---|
| Đi làm: tỷ lệ Formal | 32% | 27% | **40%** |
| Đi làm: tỷ lệ Sports | 0,6% | 5% | 4% |
| Đi tập: tỷ lệ Sports | **28%** | 17% | 15% |
| Tiệc tối: tỷ lệ Formal | **50%** | 39% | 39% (zero-shot) |

So với dự đoán ghi trước:

- Mã bộ khớp (100% ≥ 50%): **đạt**.
- Học hơn zero-shot trên Polyvore ở cả 3 dịp có model: **đạt** (rõ nhất ở đi làm).
- Học đạt mức quy tắc trên tủ đồ: **không đạt** ở đi tập (15% so với 28%). Tiệc tối không có model.
- FashionStylist ≥ 0,6: **đạt** ở Sports (0,83, nhưng chỉ 10 bộ); Business không kiểm tra được.
- Theo quy tắc quyết định: model học hơn zero-shot ở những chỗ đo được, nên **dùng model học làm điểm khởi đầu** cho đi làm, cuối tuần, đi tập, và vẫn giữ lớp lọc. Mưa và tiệc tối giữ câu mô tả.

Nhận xét: model học từ tên bộ hiểu "đi làm" tốt hơn hẳn câu mô tả (đi làm: Formal 40%, cao nhất trong ba cách). Nhưng một mình nó chưa thay được lớp lọc: đi tập vẫn lẫn đồ Formal, có lẽ vì "gym" trên Polyvore chủ yếu là đồ tập nữ. Ít dữ liệu cho tiệc tối và mưa là chỗ trống cần lượt quẹt thật bù vào.

Tiếp theo: EXP-011, chạy lại thiết kế EXP-009b (lớp lọc + lượt quẹt) với điểm khởi đầu là model học, so trên cùng tủ đồ.
