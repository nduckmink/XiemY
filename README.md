# XiemY (Xiêm Y)

*Xiêm y* (衣裳): từ Hán Việt chỉ trang phục.

Dự án nghiên cứu cá nhân về Fashion Intelligence: hiểu sản phẩm, phong cách và phối đồ (outfit). Ưu tiên menswear.

Tầm nhìn dài hạn: [docs/vision/v02.md](docs/vision/v02.md). **Tiến độ: [ROADMAP.md](ROADMAP.md).** Repo này hiện chỉ tập trung vào **Phase 1, Fashion AI Foundation**.

## Phase 1: câu hỏi nghiên cứu

1. **Taxonomy:** bộ thuộc tính menswear nào là đủ dùng (category, color, pattern, material, fit, style)?
2. **Product understanding:** model nhỏ có sẵn (CLIP/SigLIP, chạy được trên CPU) trích thuộc tính tốt tới đâu, và linear probe/LoRA cải thiện bao nhiêu?
3. **Retrieval:** embedding ảnh và text nào cho Recall@K tốt nhất trên catalog thời trang?
4. **Outfit compatibility:** baseline nào dự đoán được hai món đồ có phối được với nhau không?

Chi tiết ở [docs/research-plan.md](docs/research-plan.md). Các quyết định nền tảng: [docs/decisions/step-0.md](docs/decisions/step-0.md).

## Cấu trúc

```
docs/
  vision/          Product vision các phiên bản
  research-plan.md Câu hỏi, giả thuyết, thí nghiệm của Phase 1
  datasets.md      Danh sách dataset và giấy phép sử dụng
  experiments/     Ghi chép từng thí nghiệm (EXP-xxx.md)
configs/           Cấu hình thí nghiệm (YAML)
data/              Dữ liệu cục bộ, không đưa lên git
  raw/ interim/ processed/
notebooks/         Notebook khám phá, đánh số 01-, 02-…
src/xiemy/
  taxonomy.py      Định nghĩa taxonomy
  data/            Load và chuẩn hóa dataset
  models/          Wrapper cho model (embedding, classifier, LLM)
  eval/            Metric: Macro F1, Recall@K, compatibility AUC
scripts/           Script chạy thí nghiệm
tests/
```

## Cài đặt

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```
