import numpy as np
from PIL import Image

from tests.test_exp002 import FakeEncoder
from tests.test_exp004 import make_polyvore
from xiemy.data.polyvore import find_image_root, load_items
from xiemy.experiments import exp004, exp006
from xiemy.outfit.engine import SCENARIO_BY_KEY
from xiemy.taxonomy import ATTRIBUTES, all_subcategories

FPI_ROWS = [
    ("Tshirts", "Black", "Casual", "Men Black T-shirt", "black"),
    ("Shirts", "Navy Blue", "Formal", "Men Navy Shirt", "navy"),
    ("Jeans", "Blue", "Casual", "Men Blue Jeans", "blue"),
    ("Trousers", "Grey", "Formal", "Men Grey Trousers", "grey"),
    ("Casual Shoes", "White", "Casual", "Men White Sneakers", "white"),
    ("Sandals", "Brown", "Casual", "Men Brown Sandals", "saddlebrown"),
    ("Jackets", "Olive", "Casual", "Men Olive Jacket", "olive"),
]


def make_fpi(tmp_path, copies=12):
    root = tmp_path / "fpi"
    (root / "images").mkdir(parents=True)
    header = ("id,gender,masterCategory,subCategory,articleType,baseColour,season,year,usage,"
              "productDisplayName")
    lines = [header]
    rng = np.random.default_rng(0)
    i = 0
    for _ in range(copies):
        for article, colour, usage, name, pil in FPI_ROWS:
            i += 1
            lines.append(f"{i},Men,Apparel,X,{article},{colour},Summer,2012,{usage},{name}")
            im = Image.new("RGB", (12, 16), pil)
            im.putpixel((0, 0), tuple(int(v) for v in rng.integers(0, 255, 3)))
            im.save(root / "images" / f"{i}.jpg")
    (root / "styles.csv").write_text("\n".join(lines) + "\n")
    return root


def fake_heads(dim=4):
    rng = np.random.default_rng(1)
    classes = {"category": all_subcategories(), **{k: v for k, v in ATTRIBUTES.items()}}
    return {a: {"classes": c, "coef": rng.normal(size=(len(c), dim)).tolist(),
                "intercept": [0.0] * len(c)} for a, c in classes.items()}


def test_engine_group_and_wardrobes(tmp_path):
    assert exp006.engine_group("sneakers") == "shoes"
    assert exp006.engine_group("blazer") == "outerwear"
    cat = exp006.load_catalog(make_fpi(tmp_path), exclude_ids=["1"])
    assert "1" not in set(cat["id"].astype(str))
    wardrobes, pool = exp006.sample_wardrobes(cat, 2, 8, slots={"top": 3, "bottom": 2,
                                                                "shoes": 2, "outerwear": 1})
    allrows = np.concatenate([*wardrobes, pool])
    assert len(set(allrows)) == len(allrows)  # disjoint
    w = cat.iloc[wardrobes[0]]
    assert (w["group"] == "top").sum() == 3 and w[w["group"] == "top"]["category"].nunique() == 2


def test_plan_caps_wardrobes_and_shrinks_outerwear():
    counts = {"top": 1000, "bottom": 250, "shoes": 1000, "outerwear": 41}
    n, plan, per_pool = exp006.plan_wardrobes(counts, 20, 200)
    assert per_pool == 66 and n == 20 and plan["outerwear"] == 2 and plan["bottom"] == 5
    n, plan, _ = exp006.plan_wardrobes({"top": 500, "bottom": 116, "shoes": 500}, 20, 200)
    assert n == 10 and plan["outerwear"] == 0
    assert exp006.plan_wardrobes({"top": 500, "bottom": 26, "shoes": 500}, 20, 200)[0] == 0


def test_breaks_rule_uses_shop_labels(tmp_path):
    cat = exp006.load_catalog(make_fpi(tmp_path))
    by = {c: int(cat.index[cat["category"] == c][0]) for c in cat["category"].unique()}
    rain = SCENARIO_BY_KEY["rain"]
    ok = [by["t-shirt"], by["jeans"], by["sneakers"], by["jacket"]]
    assert not exp006.breaks_rule(ok, rain, cat)
    assert exp006.breaks_rule([by["t-shirt"], by["jeans"], by["sandals"], by["jacket"]], rain, cat)
    assert exp006.breaks_rule([by["t-shirt"], by["jeans"], by["sneakers"], -1], rain, cat)


def test_exp006_end_to_end(tmp_path):
    root, meta = make_polyvore(tmp_path, n_per_split=(30, 12, 18))
    items = load_items(meta)
    img_root, ext = find_image_root(root, list(items["set_id"]))
    items["image_path"] = [str(img_root / s / f"{i}.{ext}") for s, i in
                           zip(items["set_id"], items["index"])]
    heads = fake_heads()
    e4 = tmp_path / "exp004"
    exp004.run(items, e4, "fake", encoder_factory=lambda k, d: FakeEncoder(), heads=heads,
               scorers=("cosine",))
    out = tmp_path / "exp006"
    fpi = make_fpi(tmp_path, copies=30)
    res = exp006.run(e4, fpi, heads, out, encoder_factory=lambda k, d: FakeEncoder(),
                     n_wardrobes=3, pool_size=12, n_random_users=2)
    assert {"group", "category", "style"} <= set(res["attributes"].index)
    for f in ["summary.md", "runs.csv", "by_scenario.csv", "attributes.csv", "taste.csv",
              "catalog_items.csv", "meta.json", "wardrobe.png", "emb_fpi.npy",
              *res["files"]]:
        assert (out / f).exists(), f
    # Second run reuses the cached embeddings.
    res2 = exp006.run(e4, fpi, heads, out, encoder_factory=lambda k, d: None,
                      n_wardrobes=3, pool_size=12, n_random_users=2)
    assert res2["attributes"].equals(res["attributes"])
