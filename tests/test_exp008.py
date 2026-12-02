import json

import numpy as np

from tests.test_exp002 import FakeEncoder
from tests.test_exp004 import make_polyvore
from tests.test_exp006 import fake_heads, make_fpi
from xiemy.data.polyvore import find_image_root, load_items
from xiemy.experiments import exp004, exp008


def test_title_labels_and_percentiles():
    lab = exp008.title_labels(["1", "2", "3"], {"1": "Office look", "2": "gym-day", "3": ""})
    assert lab.loc[0, "hot-office"] and not lab.loc[0, "gym"]
    assert lab.loc[1, "gym"] and not lab.loc[2, "titled"]
    ref = np.array([[0.0], [1.0], [2.0], [3.0]])
    assert exp008.percentile_vs(ref, np.array([[2.5]]))[0, 0] == 0.75


def test_percentile_is_within_group():
    ref = np.array([[0.9], [0.8], [0.1], [0.2]])
    rg = np.array(["top", "top", "shoes", "shoes"])
    pct = exp008.percentile_by_group(ref, rg, np.array([[0.25], [0.85]]),
                                     np.array(["shoes", "top"]))
    assert pct[0, 0] == 1.0 and pct[1, 0] == 0.5


def test_missing_and_hint():
    o = exp008.OCCASION_BY_KEY["rain"]
    k = exp008.OCCASIONS.index(o)
    groups = np.array(["top", "bottom", "shoes", "outerwear"])
    pct = np.zeros((4, len(exp008.OCCASIONS)))
    pct[:3, k] = 0.9
    assert exp008.missing_for(o, k, groups, pct) == ["outerwear"]


def test_exp008_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(exp008, "MIN_POS_OUTFITS", 1)
    root, meta = make_polyvore(tmp_path, n_per_split=(30, 12, 18))
    items = load_items(meta)
    img_root, ext = find_image_root(root, list(items["set_id"]))
    items["image_path"] = [str(img_root / s / f"{i}.{ext}") for s, i in
                           zip(items["set_id"], items["index"])]
    words = ["office look", "gym day", "rainy day", "wedding guest", "fall weekend", "untitled"]
    titles = {sid: {"title": words[n % len(words)]}
              for n, sid in enumerate(items["set_id"].unique())}
    tfile = tmp_path / "titles" / "polyvore_outfit_titles.json"
    tfile.parent.mkdir()
    tfile.write_text(json.dumps(titles))
    heads = fake_heads()
    e4 = tmp_path / "exp004"
    exp004.run(items, e4, "fake", encoder_factory=lambda k, d: FakeEncoder(), heads=heads,
               scorers=("cosine",))
    out = tmp_path / "exp008"
    fpi = make_fpi(tmp_path, copies=40)
    res = exp008.run(e4, fpi, heads, out,
                     encoder_factory=lambda k, d: FakeEncoder(), titles_path=tfile.parent,
                     avoid_ids=["1"], n_wardrobes=2, pool_size=12, n_tune=40, n_random_users=1)
    assert "learned" in res["methods"]
    assert "lookbook_needs.png" in res["files"]  # fake heads may leave no outfit to compare
    for f in ["summary.md", "runs.csv", "by_occasion.csv", "missing.csv", "polyvore_auc.csv",
              "needs.csv", "meta.json", *res["files"]]:
        assert (out / f).exists(), f
    res2 = exp008.run(e4, fpi, heads, tmp_path / "zs",
                      encoder_factory=lambda k, d: FakeEncoder(), titles_path=None,
                      n_wardrobes=2, pool_size=12, n_tune=40, n_random_users=1)
    assert res2["methods"] == ["rules (EXP-007)", "zero-shot"]


def test_evaluate_needs_runs_on_a_tiny_wardrobe():
    import pandas as pd

    from xiemy.experiments.exp004 import PairScorer

    rng = np.random.default_rng(0)
    groups = ["top", "top", "bottom", "bottom", "shoes", "shoes", "outerwear"]
    cats = ["shirt", "t-shirt", "trousers", "shorts", "formal shoes", "sneakers", "jacket"]
    sub = pd.DataFrame({"group": groups, "category": cats, "pattern": ["solid"] * 7,
                        "style": ["formal", "sporty", "formal", "casual", "formal", "sporty",
                                  "casual"],
                        "color": ["white", "other", "navy", "beige", "black", "white", "olive"]})
    pred = sub[["group", "category", "style", "color"]].copy()
    x = rng.normal(size=(7, 8)).astype(np.float32)
    cards = np.array([[0, 2, 4, -1], [1, 3, 5, -1]] * 6)
    occ = rng.random((7, len(exp008.OCCASIONS)))
    need = rng.random((7, len(exp008.NEEDS)))
    nv = exp008.evaluate_needs(sub, x, pred, [np.arange(7)], cards, PairScorer("cosine"), occ,
                               need)
    assert set(nv["need"]) == {"none", *[n.key for n in exp008.NEEDS]}
    assert (nv.loc[nv["need"] == "none", "top3_changed"] == 0).all()
