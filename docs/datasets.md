# Datasets

Ghi lại mọi dataset trước khi dùng. Nhiều dataset thời trang công khai chỉ cho phép dùng cho nghiên cứu, phi thương mại. Quy tắc: xem [step-0](decisions/step-0.md), Quyết định 4.

| Dataset | Nội dung | Giấy phép | Link | Dùng cho | Trạng thái |
|---|---|---|---|---|---|
| Fashion Product Images | ~44k ảnh sản phẩm nền trắng, nhãn loại đồ, màu, mục đích dùng | Trang Kaggle ghi MIT (cần xác nhận lại trên trang khi tải) | kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset (bản nhỏ, ảnh 60×80: paramaggarwal/fashion-product-images-small) | EXP-001, EXP-002, EXP-006 (bản nhỏ) | Đang dùng |
| Fashionpedia | ~48k ảnh người mặc, 46 loại, ~290 thuộc tính | Nhãn CC BY 4.0; ảnh Flickr giấy phép riêng | fashionpedia.github.io | Họa tiết, ảnh đời thực | Dự kiến |
| DeepFashion | Ảnh sản phẩm/người mẫu, ~1.000 thuộc tính | Chỉ nghiên cứu phi thương mại, phải đăng ký | mmlab.ie.cuhk.edu.hk/projects/DeepFashion.html | Q3 | Dự kiến |
| Maryland Polyvore (Han et al. 2017) | 21.889 bộ đồ người dùng Polyvore tự phối (~142k món), có tên sản phẩm và loại đồ; phần lớn đồ nữ, khoảng 1.600 bộ kiểu đồ nam sau khi lọc | Metadata: repo GitHub ghi Apache-2.0. Ảnh: bản sao không chính thức trên Kaggle, gốc từ trang Polyvore (đã đóng), không có giấy phép riêng. Chỉ dùng cho nghiên cứu phi thương mại, không phát hành lại ảnh | github.com/xthan/polyvore-dataset (metadata), ảnh: bản Kaggle dnepozitek/maryland-polyvore-images đã gỡ (12/2026), có thể dùng dataset Kaggle `Polyvore-Images` (Akshaypujari), chưa kiểm tra | EXP-004 (Q5) | Đang dùng |
| Polyvore Outfits (Vasileva et al. 2018) | ~68k bộ đồ, ~365k món, bản tách "nondisjoint" và "disjoint" | Bản gốc trên Hugging Face (mvasil/polyvore-outfits) ghi CC BY 4.0, chỉ cho nghiên cứu học thuật/phi lợi nhuận, phải xin quyền. Bản sao trên Kaggle (dataset `polyvore` của Yiğitcan Değişme) không ghi giấy phép riêng: coi như chỉ nghiên cứu, không phát hành lại ảnh | github.com/mvasil/fashion-compatibility, huggingface.co/datasets/mvasil/polyvore-outfits | EXP-004 (Q5): đã dùng bản sao trên Kaggle, tên loại đồ đã được đặt lại (`jeans`, `heels`, `male jeans`...) | Đang dùng |

## Model

| Model | Kích thước | Giấy phép | Dùng cho |
|---|---|---|---|
| openai/clip-vit-base-patch32 | ~150M | MIT | EXP-001 |
| google/siglip2-base-patch16-224 | ~375M | Apache 2.0 | EXP-001 |
| patrickjohncyh/fashion-clip | ~150M | MIT | EXP-001 |
| Marqo/marqo-fashionSigLIP | ~200M | Apache 2.0 | EXP-001 |
