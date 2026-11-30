import json

import numpy as np
from PIL import Image

from xiemy.data.fashion_product_images import load_menswear
from xiemy.experiments.exp002 import run, split_train_test

ROWS = [
    ("Tshirts", "Black", "Casual", "Men Black Striped T-shirt", "black"),
    ("Tshirts", "White", "Sports", "Men White Printed T-shirt", "white"),
    ("Shirts", "Navy Blue", "Formal", "Men Navy Checked Shirt", "navy"),
    ("Jeans", "Blue", "Casual", "Men Blue Solid Jeans", "blue"),
    ("Casual Shoes", "Brown", "Casual", "Men Brown Loafers", "saddlebrown"),
    ("Formal Shoes", "Black", "Formal", "Men Black Formal Shoes", "black"),
]


def make_dataset(tmp_path, copies=8):
    root = tmp_path / "fashion-dataset"
    (root / "images").mkdir(parents=True)
    lines = ["id,gender,masterCategory,subCategory,articleType,baseColour,season,year,usage,productDisplayName"]
    i = 0
    for _ in range(copies):
        for article, colour, usage, name, pil_colour in ROWS:
            i += 1
            lines.append(f"{i},Men,Apparel,X,{article},{colour},Summer,2012,{usage},{name}")
            Image.new("RGB", (16, 16), pil_colour).save(root / "images" / f"{i}.jpg")
    (root / "styles.csv").write_text("\n".join(lines) + "\n")
    return tmp_path


class FakeEncoder:
    """Image embedding = mean pixel colour plus a constant; text embedding = random but fixed."""

    device = "cpu"

    def encode_images(self, images):
        x = np.stack([np.asarray(im, dtype=np.float32).mean(axis=(0, 1)) / 255 for im in images])
        x = np.concatenate([x, np.full((len(x), 1), 0.5, np.float32)], axis=1)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    def encode_texts(self, texts):
        x = np.stack([np.random.default_rng(abs(hash(t)) % 2**32).normal(size=4) for t in texts])
        return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def test_split_keeps_every_category_in_train_and_test(tmp_path):
    df = load_menswear(make_dataset(tmp_path))
    is_test = split_train_test(df, 0.25)
    for _, g in df.assign(t=is_test).groupby("category"):
        assert g["t"].any() and (~g["t"]).any()


def test_run_probe_beats_random_zero_shot(tmp_path):
    df = load_menswear(make_dataset(tmp_path))
    df.loc[len(df)] = {**df.iloc[0].to_dict(), "id": 999, "image_path": "missing.jpg"}
    out = tmp_path / "out"
    table = run(df, ["fake"], out, encoder_factory=lambda k, d: FakeEncoder(), batch_size=5)
    assert set(table["method"]) == {"zero-shot", "linear-probe"}
    color = table[table["attribute"] == "color"].set_index("method")["macro_f1"]
    # colour is fully determined by the fake image embedding, so the probe should learn it
    assert color["linear-probe"] >= 0.9
    assert color["linear-probe"] > color["zero-shot"]
    heads = json.loads((out / "heads_fake.json").read_text())
    assert set(heads["color"]["classes"]) == {"black", "white", "navy", "blue", "brown"}
    for f in ["results.csv", "summary.md", "per_class_f1.json", "emb_fake.npy", "sample_fake.csv"]:
        assert (out / f).exists()
    assert len(np.load(out / "emb_fake.npy")) == len(df) - 1  # missing image skipped
