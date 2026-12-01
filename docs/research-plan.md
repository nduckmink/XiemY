# Phase 1 Research Plan

Mục tiêu: có một bộ Fashion Intelligence Core chạy được và **đo được**, đủ để trả lời model chuyên thời trang có thật sự tốt hơn model tổng quát không.

| # | Câu hỏi | Baseline | Metric | Trạng thái |
|---|---|---|---|---|
| Q1 | Taxonomy menswear v0 | Tự định nghĩa, đối chiếu dataset công khai | Độ phủ trên dataset mẫu | Đã chốt v0 |
| Q2 | Trích thuộc tính | CLIP/SigLIP nhỏ: zero-shot, rồi linear probe, rồi LoRA (không dùng LLM) | Macro F1 theo thuộc tính | Xong: FashionCLIP + linear probe (EXP-002) |
| Q3 | Visual / text search | Embedding CLIP, FashionCLIP, FashionSigLIP | Recall@K, MRR | Tìm đồ giống nhau: xong, precision@10 phong cách 0,87, loại đồ 0,91 (EXP-003). Tìm bằng chữ: chưa làm |
| Q4 | Style classification và sở thích | Linear probe trên embedding; hồ sơ gu từ vài lượt thích/chê | Macro F1, precision@10, AUC | Phân loại: 0,87 (EXP-002). Sở thích: 5 thích + 5 chê cho 6 đến 8/10 món đúng gu (EXP-003) |
| Q5 | Outfit compatibility | Cosine similarity của embedding, rồi model học cặp | AUC, FITB accuracy | Chưa bắt đầu |

## Nguyên tắc
- Mỗi thí nghiệm có một file `docs/experiments/EXP-xxx.md`: giả thuyết, setup, kết quả, kết luận.
- Luôn chạy baseline có sẵn trước khi train bất cứ thứ gì.
- Ghi rõ giấy phép của mọi dataset trong `docs/datasets.md`.
