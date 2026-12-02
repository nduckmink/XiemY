import numpy as np
import pandas as pd

from tests.test_exp002 import FakeEncoder
from tests.test_exp004 import make_polyvore
from tests.test_exp006 import fake_heads, make_fpi
from xiemy.data.polyvore import find_image_root, load_items
from xiemy.experiments import exp004, exp007
from xiemy.outfit.engine import (
    SCENARIO_BY_KEY,
    diverse_top,
    missing_groups,
    shopping_hint,
)


def test_threshold_filter_is_safer_than_argmax():
    sc = SCENARIO_BY_KEY["formal-dinner"]
    attrs = pd.DataFrame({"category": ["shirt", "shirt"], "style": ["casual", "casual"]})
    probs = {"style": pd.DataFrame({"casual": [0.55, 0.9], "formal": [0.05, 0.1],
                                    "sporty": [0.40, 0.0]}),
             "category": pd.DataFrame({"shirt": [1.0, 1.0], "t-shirt": [0.0, 0.0]})}
    assert sc.item_allowed(attrs).tolist() == [True, True]
    assert sc.item_allowed(attrs, probs, 0.3).tolist() == [False, True]


def test_diverse_top_and_missing():
    r = pd.DataFrame({"top": [0, 0, 1, 2], "bottom": [3, 3, 3, 4], "shoes": [5, 6, 6, 7],
                      "outerwear": [-1] * 4})
    d = diverse_top(r, 3, min_diff=2)
    assert d["top"].tolist() == [0, 1, 2]
    sc = SCENARIO_BY_KEY["rain"]
    g = np.array(["top", "bottom", "shoes"])
    assert missing_groups(g, np.ones(3, bool), sc) == ["outerwear"]
    hint = shopping_hint(["outerwear"], sc)
    assert "jacket" in hint and "blazer" not in hint


def test_tune_threshold_picks_least_strict_safe_value():
    truth = pd.DataFrame({"category": ["shirt"] * 4, "style": ["sporty", "sporty", "casual",
                                                              "casual"]})
    pred = pd.DataFrame({"category": ["shirt"] * 4, "style": ["casual"] * 4})
    probs = {"style": pd.DataFrame({"casual": [0.7, 0.8, 0.9, 0.95], "formal": [0.0] * 4,
                                    "sporty": [0.3, 0.2, 0.1, 0.05]}),
             "category": pd.DataFrame({"shirt": [1.0] * 4})}
    t, table = exp007.tune_threshold(truth, pred, probs, thresholds=(0.15, 0.25, 0.35))
    assert t == 0.15
    miss = dict(zip(table["threshold"].astype(str), table["miss"]))
    assert miss["0.15"] == 0 and miss["argmax"] > miss["0.25"] > 0


def test_exp007_end_to_end(tmp_path):
    root, meta = make_polyvore(tmp_path, n_per_split=(30, 12, 18))
    items = load_items(meta)
    img_root, ext = find_image_root(root, list(items["set_id"]))
    items["image_path"] = [str(img_root / s / f"{i}.{ext}") for s, i in
                           zip(items["set_id"], items["index"])]
    heads = fake_heads()
    e4 = tmp_path / "exp004"
    exp004.run(items, e4, "fake", encoder_factory=lambda k, d: FakeEncoder(), heads=heads,
               scorers=("cosine",))
    out = tmp_path / "exp007"
    res = exp007.run(e4, make_fpi(tmp_path, copies=40), heads, out,
                     encoder_factory=lambda k, d: FakeEncoder(), avoid_ids=["1", "2"],
                     n_wardrobes=2, pool_size=12, n_tune=40, n_random_users=1,
                     polyvore_wardrobes=3)
    assert res["threshold"] in exp007.THRESHOLDS
    for f in ["summary.md", "tuning.csv", "runs.csv", "by_scenario.csv", "missing.csv",
              "polyvore.csv", "meta.json", "wardrobe.png", *res["files"]]:
        assert (out / f).exists(), f
