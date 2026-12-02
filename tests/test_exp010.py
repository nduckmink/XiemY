import json

import numpy as np
import pandas as pd

from tests.test_exp002 import FakeEncoder
from tests.test_exp004 import make_polyvore
from tests.test_exp006 import fake_heads, make_fpi
from xiemy.data.polyvore import find_image_root, load_items
from xiemy.experiments import exp004, exp008, exp010


def write_fs(root):
    root.mkdir(parents=True)
    pd.DataFrame({"outfitID": ["b1", "b2", "b3", "b4"],
                  "items": ["p1,p2", "p3，p4", "p1,p4", "p2,p3"],
                  "look": ["x"] * 4, "season": ["Spring"] * 4,
                  "occasion": ["Business", "Sports", "Social/Travel", "Home"]}
                 ).to_csv(root / "look_en.csv", index=False)
    pd.DataFrame({"itemID": ["p1", "p2", "p3", "p4"], "title": ["shirt", "chinos", "tee", "shorts"],
                  "style": ["formal", "smart", "sporty", "sporty"],
                  "color": ["white", "beige", "red", "black"]}).to_csv(root / "label_en.csv",
                                                                      index=False)
    return root


def test_fashionstylist_check_separates_with_perfect_scores(tmp_path):
    looks, labels = exp010.load_fashionstylist(write_fs(tmp_path / "fs"))
    assert looks.loc[1, "item_ids"] == ["p3", "p4"]
    k = [o.key for o in exp008.OCCASIONS].index("gym")
    text_emb = np.zeros((len(exp008.OCCASIONS), 2))
    text_emb[k] = [0, 1]
    emb = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], float)
    fs = exp010.fashionstylist_check(looks, labels, emb, text_emb, {})
    assert fs.loc["Sports", "zero_shot_auc"] == 1.0
    assert fs.loc["Social", "outfits"] == 1


def test_exp010_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(exp008, "MIN_POS_OUTFITS", 1)
    root, meta = make_polyvore(tmp_path, n_per_split=(30, 12, 18))
    items = load_items(meta)
    img_root, ext = find_image_root(root, list(items["set_id"]))
    items["image_path"] = [str(img_root / s / f"{i}.{ext}") for s, i in
                           zip(items["set_id"], items["index"])]
    words = ["office look", "gym day", "rainy day", "wedding guest", "fall weekend", "untitled"]
    titles = {sid: {"title": words[n % len(words)]}
              for n, sid in enumerate(items["set_id"].unique())}
    tdir = tmp_path / "titles"
    tdir.mkdir()
    (tdir / "polyvore_outfit_titles.json").write_text(json.dumps(titles))
    heads = fake_heads()
    e4 = tmp_path / "exp004"
    exp004.run(items, e4, "fake", encoder_factory=lambda k, d: FakeEncoder(), heads=heads,
               scorers=("cosine",))
    out = tmp_path / "exp010"
    res = exp010.run(e4, make_fpi(tmp_path, copies=40), heads, out,
                     encoder_factory=lambda k, d: FakeEncoder(), titles_path=tdir,
                     fs_root=write_fs(tmp_path / "fs"), avoid_ids=["1"], n_wardrobes=2,
                     pool_size=12, n_tune=40, n_random_users=1)
    assert "learned" in res["methods"]
    assert "learned_auc" in res["fashionstylist"].columns
    assert (out / "fashionstylist_check.csv").exists()
    assert "FashionStylist" in (out / "summary.md").read_text()
    assert json.loads((out / "meta.json").read_text())["title_coverage"] == 1.0
