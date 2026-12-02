import numpy as np
import pandas as pd

from tests.test_exp002 import FakeEncoder
from tests.test_exp004 import make_polyvore
from tests.test_exp006 import fake_heads, make_fpi
from xiemy.data.polyvore import find_image_root, load_items
from xiemy.experiments import exp004, exp009


def test_hidden_utility_and_swipes():
    sub = pd.DataFrame({"style": ["sporty", "formal", "casual"],
                        "season": ["summer", "winter", None]})
    u = exp009.hidden_utility(sub, "gym")
    assert u[0] > u[2] > u[1]
    cards = np.array([[0, 0, 0, -1], [1, 1, 1, -1]])
    exp009.NOISE, old = 0.0, exp009.NOISE
    try:
        lk, dk = exp009.simulate_swipes(cards, u, 2, np.random.default_rng(0))
    finally:
        exp009.NOISE = old
    assert set(lk.tolist()) == {0} and set(dk.tolist()) == {1}


def test_exp009_end_to_end(tmp_path):
    root, meta = make_polyvore(tmp_path, n_per_split=(30, 12, 18))
    items = load_items(meta)
    img_root, ext = find_image_root(root, list(items["set_id"]))
    items["image_path"] = [str(img_root / s / f"{i}.{ext}") for s, i in
                           zip(items["set_id"], items["index"])]
    heads = fake_heads()
    e4 = tmp_path / "exp004"
    exp004.run(items, e4, "fake", encoder_factory=lambda k, d: FakeEncoder(), heads=heads,
               scorers=("cosine",))
    out = tmp_path / "exp009"
    res = exp009.run(e4, make_fpi(tmp_path, copies=40), heads, out,
                     encoder_factory=lambda k, d: FakeEncoder(), avoid_ids=["1"],
                     n_wardrobes=2, pool_size=12, n_tune=40)
    methods = list(res["overall"].index)
    assert methods[0] == "rules only" and "rules + 20 swipes" in methods
    assert "no rules + 20 swipes" in methods
    for f in ["summary.md", "runs.csv", "by_occasion.csv", "overall.csv", "meta.json",
              *res["files"]]:
        assert (out / f).exists(), f


def test_exp009_with_learned_start(tmp_path, monkeypatch):
    import json

    from xiemy.experiments import exp008

    monkeypatch.setattr(exp008, "MIN_POS_OUTFITS", 1)
    root, meta = make_polyvore(tmp_path, n_per_split=(30, 12, 18))
    items = load_items(meta)
    img_root, ext = find_image_root(root, list(items["set_id"]))
    items["image_path"] = [str(img_root / s / f"{i}.{ext}") for s, i in
                           zip(items["set_id"], items["index"])]
    words = ["office look", "gym day", "fall weekend", "untitled"]
    titles = {sid: {"title": words[n % len(words)]}
              for n, sid in enumerate(items["set_id"].unique())}
    tdir = tmp_path / "titles"
    tdir.mkdir()
    (tdir / "polyvore_outfit_titles.json").write_text(json.dumps(titles))
    heads = fake_heads()
    e4 = tmp_path / "exp004"
    exp004.run(items, e4, "fake", encoder_factory=lambda k, d: FakeEncoder(), heads=heads,
               scorers=("cosine",))
    res = exp009.run(e4, make_fpi(tmp_path, copies=40), heads, tmp_path / "out",
                     encoder_factory=lambda k, d: FakeEncoder(), avoid_ids=["1"],
                     n_wardrobes=2, pool_size=12, n_tune=40, titles_path=tdir)
    methods = list(res["overall"].index)
    assert "rules + 0 swipes (learned start)" in methods
    occs = {o for o, m in res["by_occasion"].index if "learned start" in m}
    assert occs and occs <= {"hot-office", "gym", "cool-weekend"}
