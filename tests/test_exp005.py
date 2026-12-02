import numpy as np
import pandas as pd

from tests.test_exp002 import FakeEncoder
from tests.test_exp004 import make_polyvore
from xiemy.data.polyvore import find_image_root, load_items
from xiemy.experiments import exp004, exp005
from xiemy.experiments.exp004 import PairScorer
from xiemy.outfit.engine import (
    SCENARIO_BY_KEY,
    generate_outfits,
    outfit_compat,
    rank_outfits,
    taste_vector,
)

GROUPS = np.array(["top", "top", "bottom", "bottom", "shoes", "outerwear"])


def test_generate_outfits_respects_outerwear_rule():
    assert len(generate_outfits(GROUPS, outerwear="forbidden")) == 4
    assert len(generate_outfits(GROUPS, outerwear="required")) == 4
    assert len(generate_outfits(GROUPS, outerwear="optional")) == 8
    none = generate_outfits(GROUPS, np.array([1, 1, 0, 0, 1, 1], bool))
    assert len(none) == 0


def test_outfit_compat_is_mean_of_pairs():
    pm = np.array([[0, 1, 2], [1, 0, 3], [2, 3, 0]], np.float32)
    assert outfit_compat(np.array([[0, 1, 2, -1]]), pm)[0] == 2.0


def test_rank_filters_then_scores():
    x = np.eye(6, dtype=np.float32)
    attrs = pd.DataFrame({"category": ["t-shirt", "shirt", "shorts", "trousers", "sandals",
                                       "jacket"],
                          "style": ["casual", "formal", "sporty", "formal", "casual", "casual"]})
    rain = rank_outfits(x, GROUPS, attrs, PairScorer("cosine"), scenario=SCENARIO_BY_KEY["rain"])
    assert rain.empty  # the only shoes are sandals
    attrs.loc[4, "category"] = "sneakers"
    gym = rank_outfits(x, GROUPS, attrs, PairScorer("cosine"), scenario=SCENARIO_BY_KEY["gym"])
    assert set(gym["bottom"]) == {2} and (gym["outerwear"] == -1).all()
    tv = taste_vector(x[[1]], x[[0]])  # likes the shirt, dislikes the t-shirt
    r = rank_outfits(x, GROUPS, attrs, PairScorer("cosine"), taste=tv,
                     scenario=SCENARIO_BY_KEY["any"])
    assert r.iloc[0]["top"] == 1


def test_exp005_end_to_end(tmp_path):
    root, meta = make_polyvore(tmp_path, n_per_split=(30, 12, 18))
    items = load_items(meta)
    img_root, ext = find_image_root(root, list(items["set_id"]))
    items["image_path"] = [str(img_root / s / f"{i}.{ext}") for s, i in
                           zip(items["set_id"], items["index"])]
    rng = np.random.default_rng(0)
    heads = {a: {"classes": c, "coef": rng.normal(size=(len(c), 4)).tolist(),
                 "intercept": [0.0] * len(c)}
             for a, c in {"category": ["t-shirt", "jeans", "sneakers", "jacket"],
                          "color": ["navy", "black", "white"],
                          "pattern": ["solid", "printed", "checked"],
                          "style": ["casual", "formal", "sporty"]}.items()}
    e4 = tmp_path / "exp004"
    exp004.run(items, e4, "fake", encoder_factory=lambda k, d: FakeEncoder(), heads=heads,
               scorers=("cosine",))
    out = tmp_path / "exp005"
    tables = exp005.run(e4, heads, out, n_wardrobes=3, outfits_per_wardrobe=3, n_random_users=2)
    assert set(tables) == {"compat", "taste", "context"}
    assert "pair-lr" in tables["compat"].index
    for f in ["summary.md", "lookbook.md", "compat.csv", "taste.csv", "context.csv",
              "compat_runs.csv", "taste_runs.csv", "context_runs.csv", "meta.json"]:
        assert (out / f).exists()
