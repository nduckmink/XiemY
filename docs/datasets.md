# Datasets

Ghi lại mọi dataset trước khi dùng. Nhiều dataset thời trang công khai chỉ cho phép dùng cho nghiên cứu, phi thương mại. Quy tắc: xem [step-0](decisions/step-0.md), Quyết định 4.

| Dataset | Nội dung | Giấy phép | Link | Dùng cho | Trạng thái |
|---|---|---|---|---|---|
| Fashion Product Images | ~44k ảnh sản phẩm nền trắng, nhãn loại đồ, màu, mục đích dùng | Trang Kaggle ghi MIT (cần xác nhận lại trên trang khi tải) | kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset | EXP-001, EXP-002 | Đang dùng |
| Fashionpedia | ~48k ảnh người mặc, 46 loại, ~290 thuộc tính | Nhãn CC BY 4.0; ảnh Flickr giấy phép riêng | fashionpedia.github.io | Họa tiết, ảnh đời thực | Dự kiến |
| DeepFashion | Ảnh sản phẩm/người mẫu, ~1.000 thuộc tính | Chỉ nghiên cứu phi thương mại, phải đăng ký | mmlab.ie.cuhk.edu.hk/projects/DeepFashion.html | Q3 | Dự kiến |
| Polyvore Outfits | Bộ outfit người dùng phối | Chỉ nghiên cứu | github.com/mvasil/fashion-compatibility | Q5 | Dự kiến |

## Model

| Model | Kích thước | Giấy phép | Dùng cho |
|---|---|---|---|
| openai/clip-vit-base-patch32 | ~150M | MIT | EXP-001 |
| google/siglip2-base-patch16-224 | ~375M | Apache 2.0 | EXP-001 |
| patrickjohncyh/fashion-clip | ~150M | MIT | EXP-001 |
| Marqo/marqo-fashionSigLIP | ~200M | Apache 2.0 | EXP-001 |
