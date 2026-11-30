import numpy as np
import pandas as pd
from PIL import Image

from xiemy.data.fashion_product_images import (
    load_menswear,
    map_color,
    map_pattern,
    map_subcategory,
    sample_balanced,
)
from xiemy.eval.metrics import macro_f1, per_class_f1
from xiemy.experiments.exp001 import run
from xiemy.models.zeroshot import predict
from xiemy.taxonomy import EVAL_ATTRIBUTES, labels_for, prompts_for

STYLES = """id,gender,masterCategory,subCategory,articleType,baseColour,season,year,usage,productDisplayName
1,Men,Apparel,Topwear,Tshirts,Navy Blue,Summer,2012,Casual,Men Navy Blue Striped Polo T-shirt
2,Men,Apparel,Topwear,Shirts,White,Summer,2012,Formal,Men White Solid Formal Shirt
3,Men,Footwear,Shoes,Casual Shoes,Brown,Fall,2012,Casual,Men Brown Leather Loafers
4,Women,Apparel,Topwear,Tops,Red,Summer,2012,Casual,Women Red Top
5,Men,Accessories,Watches,Watches,Black,Winter,2016,Casual,Men Black Watch
6,Men,Apparel,Bottomwear,Jeans,Blue,Summer,2012,Casual,Men Blue Jeans,extra,field
7,Men,Apparel,Bottomwear,Trousers,Multi,Summer,2012,Sports,Men Checked Chinos
"""


def make_dataset(tmp_path):
    root = tmp_path / "fashion-dataset"
    (root / "images").mkdir(parents=True)
    (root / "styles.csv").write_text(STYLES)
    for i, colour in [(1, "navy"), (2, "white"), (3, "brown"), (7, "grey")]:
        Image.new("RGB", (8, 8), colour).save(root / "images" / f"{i}.jpg")
    return tmp_path


def test_label_mapping():
    assert map_subcategory("Tshirts", "Men Navy Polo T-shirt") == "polo"
    assert map_subcategory("Tshirts", "Men Navy T-shirt") == "t-shirt"
    assert map_subcategory("Watches", "x") is None
    assert map_color("Navy Blue") == "navy"
    assert map_color("Red") == "other"
    assert map_color("Multi") is None
    assert map_pattern("Men Checked Shirt") == "checked"
    assert map_pattern("Men Blue Shirt") is None


def test_load_menswear(tmp_path):
    df = load_menswear(make_dataset(tmp_path))
    # women's top, watch and the malformed row (id 6) are dropped
    assert list(df["id"]) == [1, 2, 3, 7]
    row = df.set_index("id").loc[7]
    assert (row["category"], row["group"], row["color"], row["pattern"], row["style"]) == (
        "trousers", "bottom", None, "checked", "sporty"
    )
    assert df.set_index("id").loc[3, "category"] == "loafers"


def test_prompts_cover_all_labels():
    for attr in EVAL_ATTRIBUTES:
        prompts = prompts_for(attr)
        assert list(prompts) == labels_for(attr)
        assert all(len(v) >= 2 for v in prompts.values())


def test_macro_f1():
    y_true = ["a", "a", "b", "c"]
    y_pred = ["a", "b", "b", "a"]
    f1 = per_class_f1(y_true, y_pred)
    assert f1 == {"a": 0.5, "b": 2 / 3, "c": 0.0}
    assert abs(macro_f1(y_true, y_pred) - (0.5 + 2 / 3) / 3) < 1e-9


def test_predict_picks_most_similar():
    labels = ["x", "y"]
    lab = np.eye(2, dtype=np.float32)
    img = np.array([[0.9, 0.1], [0.2, 0.8]], dtype=np.float32)
    assert predict(img, labels, lab) == ["x", "y"]


class FakeEncoder:
    """Deterministic stand-in for a real model: hashes text, averages pixels for images."""

    device = "cpu"

    def encode_images(self, images):
        x = np.stack([np.asarray(im, dtype=np.float32).mean(axis=(0, 1)) for im in images])
        x = np.concatenate([x, np.ones((len(x), 5), np.float32)], axis=1)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    def encode_texts(self, texts):
        rng = [np.random.default_rng(abs(hash(t)) % 2**32) for t in texts]
        x = np.stack([r.normal(size=8).astype(np.float32) for r in rng])
        return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_run_end_to_end(tmp_path):
    df = load_menswear(make_dataset(tmp_path))
    df = pd.concat([df, df.assign(image_path="missing.jpg", id=99)])  # one missing image
    sample = sample_balanced(df, 10)
    out = tmp_path / "out"
    table = run(sample, ["fake"], out, encoder_factory=lambda k, d: FakeEncoder(), cpu_speed_images=2)
    assert set(table["attribute"]) == set(EVAL_ATTRIBUTES)
    assert table.loc[table["attribute"] == "category", "n"].item() == 4
    assert table["macro_f1"].between(0, 1).all()
    for f in ["results.csv", "summary.md", "per_class_f1.json", "emb_fake.npy", "pred_fake.csv"]:
        assert (out / f).exists()
    assert "Macro F1" in (out / "summary.md").read_text()


def test_run_survives_broken_model(tmp_path):
    df = load_menswear(make_dataset(tmp_path))

    def factory(key, device):
        if key == "broken":
            raise OSError("no network")
        return FakeEncoder()

    table = run(df, ["broken", "fake"], tmp_path / "o", encoder_factory=factory, cpu_speed_images=0)
    assert set(table["model"]) == {"fake"}
    assert "broken: OSError" in (tmp_path / "o" / "summary.md").read_text()


def test_load_images_shrinks_large_photos(tmp_path):
    from xiemy.experiments.exp001 import load_images

    p = tmp_path / "big.jpg"
    Image.new("RGB", (1800, 2400), "navy").save(p)
    images, ok = load_images([str(p), str(tmp_path / "missing.jpg")], max_side=384)
    assert ok == [0]
    assert max(images[0].size) <= 384
