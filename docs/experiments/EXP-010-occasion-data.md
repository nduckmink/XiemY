# EXP-010: Học "hợp dịp" từ dữ liệu có nhãn dịp

- **Ngày:** 2026-12-02 (chờ Minh chạy trên Colab)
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

Chờ Minh chạy notebook 10.
