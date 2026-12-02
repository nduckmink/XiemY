import numpy as np
from PIL import Image

from tests.test_exp002 import FakeEncoder
from tests.test_exp004 import make_polyvore
from tests.test_exp006 import fake_heads, make_fpi
from xiemy.data.polyvore import find_image_root, load_items
from xiemy.demo import stylist as st
from xiemy.demo.setup import build
from xiemy.experiments import exp004


def _photos(tmp_path, n=12):
    rng = np.random.default_rng(0)
    paths = []
    for i in range(n):
        p = tmp_path / f"item{i}.jpg"
        Image.new("RGB", (30, 50), tuple(int(v) for v in rng.integers(0, 255, 3))).save(p)
        paths.append(str(p))
    return paths


def _setup(tmp_path):
    root, meta = make_polyvore(tmp_path, n_per_split=(30, 12, 18))
    items = load_items(meta)
    img_root, ext = find_image_root(root, list(items["set_id"]))
    items["image_path"] = [str(img_root / s / f"{i}.{ext}") for s, i in
                           zip(items["set_id"], items["index"])]
    heads = fake_heads()
    hp = tmp_path / "heads.json"
    import json
    hp.write_text(json.dumps(heads))
    e4 = tmp_path / "exp004"
    exp004.run(items, e4, "fake", encoder_factory=lambda k, d: FakeEncoder(), heads=heads,
               scorers=("cosine",))
    return build(e4, hp, make_fpi(tmp_path, copies=4), tmp_path / "demo", FakeEncoder(),
                 n_cards=4)


def test_demo_end_to_end(tmp_path):
    stylist, cards, card_emb = _setup(tmp_path)
    assert len(cards) == 4 and card_emb[0].shape[0] == 3
    t = stylist.add_photos(_photos(tmp_path))
    assert len(t) == 12
    groups = ["top", "top", "top", "bottom", "bottom", "bottom", "shoes", "shoes", "outerwear",
              "outerwear", "skip", "top"]
    stylist.set_groups(groups)
    stylist.set_taste(card_emb[0], card_emb[1])
    res = stylist.suggest("gym")
    assert set(res) >= {"outfits", "missing", "hint", "n_swipes"}
    res = stylist.suggest("cool-weekend", need="boss")
    if res["outfits"]:
        stylist.swipe("cool-weekend", res["outfits"][0], True)
        assert stylist.suggest("cool-weekend")["n_swipes"] == 1
    # the wardrobe survives a restart
    s2, _, _ = build(tmp_path / "exp004", tmp_path / "heads.json", tmp_path / "fpi",
                     tmp_path / "demo", FakeEncoder(), n_cards=2)
    assert len(s2.wardrobe.paths) == 12 and (s2.wardrobe.attrs["group"] == "skip").sum() == 1


def test_missing_group_is_reported(tmp_path):
    stylist, _, _ = _setup(tmp_path)
    stylist.add_photos(_photos(tmp_path, 4))
    stylist.set_groups(["top", "bottom", "bottom", "top"])
    res = stylist.suggest("hot-office")
    assert res["outfits"] == [] and "shoes" in res["missing"] and res["hint"]


def test_load_photo_pads_to_square(tmp_path):
    p = _photos(tmp_path, 1)[0]
    im = st.load_photo(p, size=100)
    assert im.size[0] == im.size[1]
    assert st.outfit_strip([p, p]).size[0] > st.outfit_strip([p]).size[0]


def test_background_removal_path(tmp_path, monkeypatch):
    stylist, _, _ = _setup(tmp_path)
    monkeypatch.setattr(st, "remove_background", lambda im: im.convert("RGB").crop((5, 5, 25, 45)))
    t = stylist.add_photos(_photos(tmp_path, 3), remove_bg=True)
    assert all(p.endswith("_nobg.png") for p in stylist.wardrobe.paths)
    assert "category_original" in stylist.wardrobe.attrs
    assert len(t) == 3
