import json

import numpy as np
import pandas as pd
from PIL import Image

from tests.test_exp002 import FakeEncoder
from xiemy.data.polyvore import (
    category_group,
    find_image_root,
    find_metadata,
    load_items,
    sample_outfits,
)
from xiemy.experiments.exp004 import (
    PairScorer,
    apply_heads,
    fitb_correct,
    make_fitb,
    make_outfit_negatives,
    make_pairs,
    run,
)

CATS = {11: "Tops", 27: "Jeans", 25: "Jackets", 49: "Sneakers", 64: "Earrings", 3: "Dresses",
        272: "Men's Shirts", 279: "Men's Pants", 297: "Men's Sneakers"}
COLOURS = ["red", "green", "blue", "yellow", "purple", "orange", "cyan", "magenta"]


def make_polyvore(tmp_path, n_per_split=(24, 6, 10)):
    """Each outfit has one colour shared by its items, so matching = same colour."""
    meta = tmp_path / "input" / "polyvore-meta"
    imgs = tmp_path / "input" / "maryland-polyvore-images" / "images"
    meta.mkdir(parents=True)
    (meta / "category_id.txt").write_text("\n".join(f"{k} {v}" for k, v in CATS.items()) + "\n")
    sid = 1000
    for split, n in zip(("train", "valid", "test"), n_per_split):
        outfits = []
        for k in range(n):
            sid += 1
            mens = k % 3 == 0
            cats = [272, 279, 297, 25] if mens else [11, 27, 49, 64]
            if k % 5 == 0:
                cats = [3, 49, 64]  # dress outfit: only 1 core item left, dropped
            colour = COLOURS[sid % len(COLOURS)]
            items = []
            (imgs / str(sid)).mkdir(parents=True)
            for idx, c in enumerate(cats, start=1):
                items.append({"index": idx, "name": f"{colour} item {c}", "categoryid": c})
                Image.new("RGB", (8, 8), colour).save(imgs / str(sid) / f"{idx}.jpg")
            outfits.append({"set_id": str(sid), "name": "x", "items": items})
        (meta / f"{split}_no_dup.json").write_text(json.dumps(outfits))
    return tmp_path / "input", meta


def test_category_groups():
    assert category_group("Men's Shirts") == "top"
    assert category_group("Skinny Jeans") == "bottom"
    assert category_group("Men's Sportcoats & Blazers") == "outerwear"
    assert category_group("Men's Dress Shoes") == "shoes"
    assert category_group("Ankle Booties") == "shoes"
    assert category_group("Day Dresses") == "full"
    assert category_group("Earrings") is None


def test_load_items_filters_and_flags(tmp_path):
    root, meta = make_polyvore(tmp_path)
    assert find_metadata(root) == meta
    items = load_items(meta)
    assert set(items["group"]) <= {"top", "bottom", "outerwear", "shoes"}
    assert items.groupby("set_id").size().min() >= 3
    by_outfit = items.drop_duplicates("set_id")
    assert by_outfit["menswear"].any() and not by_outfit["menswear"].all()  # earrings => women
    found = find_image_root(root, list(items["set_id"].unique()[:5]))
    assert found is not None and found[1] == "jpg"
    sub = sample_outfits(items, "train", 3)
    assert sub["set_id"].nunique() == 3 and sub["menswear"].all()


def test_apply_heads_softmax():
    heads = {"color": {"coef": [[1, 0], [0, 1], [0, 0]], "intercept": [0, 0, 0]}}
    p = apply_heads(np.array([[5.0, 0.0]], np.float32), heads)
    assert p.shape == (1, 3) and abs(p.sum() - 1) < 1e-5 and p[0].argmax() == 0


def test_negatives_keep_item_type(tmp_path):
    _, meta = make_polyvore(tmp_path)
    items = load_items(meta)
    i, j, y = make_pairs(items)
    assert set(y) == {0, 1}
    neg = y == 0
    assert (items["set_id"].values[i[neg]] != items["set_id"].values[j[neg]]).all()
    qs = make_fitb(items)
    for q in qs:
        assert len(q["candidates"]) == 4
        assert len({items["group"].values[c] for c in q["candidates"]}) == 1
    outs = make_outfit_negatives(items)
    assert {o[2] for o in outs} == {0, 1}


def test_cosine_solves_colour_matching(tmp_path):
    _, meta = make_polyvore(tmp_path)
    items = load_items(meta)
    x = np.stack([np.eye(len(COLOURS))[COLOURS.index(n.split()[0])] for n in items["name"]])
    groups = items["group"].values
    acc = fitb_correct(PairScorer("cosine"), x.astype(np.float32), groups, make_fitb(items)).mean()
    assert acc > 0.8


def test_run_end_to_end(tmp_path):
    root, meta = make_polyvore(tmp_path)
    items = load_items(meta)
    img_root, ext = find_image_root(root, list(items["set_id"]))
    items["image_path"] = [str(img_root / s / f"{i}.{ext}") for s, i in zip(items["set_id"], items["index"])]
    heads = {"color": {"coef": np.random.default_rng(0).normal(size=(3, 4)).tolist(),
                       "intercept": [0, 0, 0]}}
    out = tmp_path / "out"
    table = run(items, out, "fake", encoder_factory=lambda k, d: FakeEncoder(), heads=heads,
                batch_size=16)
    assert set(table["variant"]) == {"image", "attr", "hybrid", "hybrid+text"}
    assert set(table["scorer"]) == {"cosine", "pair-lr", "pair-mlp"}
    assert set(table["subset"]) == {"all", "menswear"}
    cos = table[(table["variant"] == "image") & (table["scorer"] == "cosine") & (table["subset"] == "all")]
    assert cos["fitb_acc"].iloc[0] > 0.5  # colour decides the match and the fake encoder sees colour
    for f in ["summary.md", "results.csv", "fitb_runs.csv", "fitb_by_group.csv", "items.csv",
              "meta.json", "emb_image.npy", "emb_text.npy"]:
        assert (out / f).exists()
    # reuse path
    prev = pd.read_csv(out / "items.csv", dtype={"set_id": str})
    t2 = run(prev, tmp_path / "out2", "fake", heads=heads, scorers=("cosine",),
             cached=(np.load(out / "emb_image.npy"), np.load(out / "emb_text.npy")))
    assert len(t2) == 8


def make_polyvore_outfits(tmp_path, n_per_split=(24, 6, 10)):
    """Polyvore Outfits layout: metadata json, categories.csv, nondisjoint splits, flat images."""
    root = tmp_path / "input" / "polyvore"
    imgs = root / "images"
    (root / "nondisjoint").mkdir(parents=True)
    imgs.mkdir()
    (root / "categories.csv").write_text(
        "11,Tops,tops\n27,Jeans,bottoms\n25,Jackets,outerwear\n49,Sneakers,shoes\n64,Earrings,jewellery\n"
        "272,Men's Shirts,tops\n279,Men's Pants,bottoms\n297,Men's Sneakers,shoes\n")
    meta, item_id, sid = {}, 500000, 9000
    for split, n in zip(("train", "valid", "test"), n_per_split):
        outfits = []
        for k in range(n):
            sid += 1
            cats = [272, 279, 297, 25] if k % 3 == 0 else [11, 27, 49, 64]
            colour = COLOURS[sid % len(COLOURS)]
            items = []
            for idx, c in enumerate(cats, start=1):
                item_id += 1
                meta[str(item_id)] = {"title": f"{colour} thing", "category_id": str(c)}
                Image.new("RGB", (8, 8), colour).save(imgs / f"{item_id}.jpg")
                items.append({"item_id": str(item_id), "index": idx})
            outfits.append({"set_id": str(sid), "items": items})
        (root / "nondisjoint" / f"{split}.json").write_text(json.dumps(outfits))
    (root / "polyvore_item_metadata.json").write_text(json.dumps(meta))
    return tmp_path / "input"


def _load_script():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_exp004_outfit.py"
    spec = importlib.util.spec_from_file_location("run_exp004_outfit", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_polyvore_outfits_layout(tmp_path):
    from xiemy.data.polyvore import find_flat_image_dir, find_outfits_metadata, load_outfits_items

    root = make_polyvore_outfits(tmp_path)
    meta = find_outfits_metadata(root)
    items = load_outfits_items(meta)
    assert set(items["group"]) == {"top", "bottom", "outerwear", "shoes"}
    assert items.drop_duplicates("set_id")["menswear"].sum() > 0
    found = find_flat_image_dir(root, list(items["image_key"]))
    assert found is not None and found[1] == "jpg"


def test_pick_dataset_handles_both_releases(tmp_path):
    mod = _load_script()
    cfg = {"data_dir": str(make_polyvore_outfits(tmp_path / "a")), "max_train_outfits": 10,
           "max_test_outfits": 5}
    s = mod.pick_dataset(cfg, 42)
    assert s["image_path"].map(lambda p: __import__("os").path.exists(p)).all()
    root, _ = make_polyvore(tmp_path / "b")
    cfg = {"data_dir": str(root), "max_train_outfits": 10, "max_test_outfits": None}
    s = mod.pick_dataset(cfg, 42)
    assert s["image_path"].map(lambda p: __import__("os").path.exists(p)).all()
    assert mod.find_cached(tmp_path) is None


def test_pick_kaggle_refs():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "fetch_polyvore_kaggle.py"
    spec = importlib.util.spec_from_file_location("fetch_polyvore_kaggle", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    listing = pd.DataFrame({
        "ref": ["a/polyvore-outfits-data", "b/polyvore", "c/polyvore", "d/polyvore-images"],
        "title": ["polyvore-outfits-data", "polyvore", "polyvore", "Polyvore-Images"],
        "size": ["40MB", "12GB", "9MB", "3GB"],
    })
    assert mod.pick_refs(listing) == ["d/polyvore-images", "b/polyvore"]
    assert mod.parse_size("1.5 GB") == 1.5e9


def test_parse_kaggle_listing_skips_warning():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "fetch_polyvore_kaggle.py"
    spec = importlib.util.spec_from_file_location("fetch_polyvore_kaggle", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    text = ("Warning: Looks like you're using an outdated `kaggle` version (installed: 2.0.2), "
            "please consider upgrading to the latest version (2.2.5)\n"
            "ref,title,size,lastUpdated,downloadCount,voteCount,usabilityRating\n"
            "d/polyvore-images,Polyvore-Images,3221225472,2025-02-01,10,0,0.25\n"
            "b/polyvore,polyvore,12884901888,2025-05-01,5,0,0.17\n"
            "c/polyvore,polyvore,9437184,2025-05-01,5,0,0.12\n")
    listing = mod.parse_listing(text)
    assert mod.pick_refs(listing) == ["d/polyvore-images", "b/polyvore"]


def test_run_survives_text_failure_and_resumes(tmp_path):
    root, meta = make_polyvore(tmp_path)
    items = load_items(meta)
    img_root, ext = find_image_root(root, list(items["set_id"]))
    items["image_path"] = [str(img_root / s / f"{i}.{ext}") for s, i in zip(items["set_id"], items["index"])]

    class BrokenText(FakeEncoder):
        def encode_texts(self, texts):
            raise ValueError("Sequence length must be less than max_position_embeddings")

    heads = {"color": {"coef": np.random.default_rng(0).normal(size=(3, 4)).tolist(),
                       "intercept": [0, 0, 0]}}
    out = tmp_path / "out"
    table = run(items, out, "fake", encoder_factory=lambda k, d: BrokenText(), heads=heads,
                scorers=("cosine",))
    assert "hybrid+text" not in set(table["variant"]) and "hybrid" in set(table["variant"])
    assert (out / "emb_image.npy").exists() and not (out / "emb_text.npy").exists()
    # resume from the saved image embeddings, now with a working text model
    prev = pd.read_csv(out / "items.csv", dtype={"set_id": str})
    t2 = run(prev, out, "fake", encoder_factory=lambda k, d: FakeEncoder(), heads=heads,
             scorers=("cosine",), cached=(np.load(out / "emb_image.npy"), None))
    assert "hybrid+text" in set(t2["variant"]) and (out / "emb_text.npy").exists()


def test_gender_flags():
    from xiemy.data.polyvore import is_mens_item, is_womens_item, outfit_flags

    assert is_mens_item("Men's Shirts") and is_mens_item("male jeans")
    assert is_mens_item("tshirt", "Slim Fit Men's T-Shirt")
    assert not is_mens_item("heels", "burberry westford rose pink womens")
    assert is_womens_item("heels") and is_womens_item("booties") and is_womens_item("skirt")
    assert not is_womens_item("male shoes") and not is_womens_item("jeans", "Levi's 501")
    f = outfit_flags([("jeans", "x"), ("sandals", "y"), ("tshirt", "z")])
    assert f["menswear"] and not f["has_mens"]
    assert not outfit_flags([("jeans", ""), ("heels", "")])["menswear"]
