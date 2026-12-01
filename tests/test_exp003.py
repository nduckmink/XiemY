import json

import numpy as np
import pandas as pd

from tests.test_exp002 import FakeEncoder, make_dataset
from xiemy.data.fashion_product_images import load_menswear
from xiemy.experiments.exp003 import (
    PERSONAS,
    Persona,
    chance_precision,
    fit_profile,
    precision_at_k,
    run,
    true_utility,
)


def test_precision_at_k_perfect_and_chance():
    x = np.array([[1, 0], [0.99, 0.1], [0, 1], [0.1, 0.99]], dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    assert precision_at_k(x, ["a", "a", "b", "b"], ks=(1,))[1] == 1.0
    assert chance_precision(["a", "a", "b", "b"]) == 0.5


def test_true_utility_follows_persona():
    df = pd.DataFrame({"style": ["formal", "sporty", None], "color": ["navy", "other", "navy"]})
    p = Persona("x", {"style": {"formal": 2, "sporty": -2}, "color": {"navy": 1}})
    u = true_utility(df, p, noise=0.0, rng=np.random.default_rng(0))
    assert list(u) == [3.0, -2.0, 1.0]


def test_centroid_profile_ranks_similar_items_first():
    like, dislike = np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])
    for method in ("centroid", "logreg"):
        score = fit_profile(like, dislike, method)
        s = score(np.array([[0.9, 0.1], [0.1, 0.9]]))
        assert s[0] > s[1]


def test_run_end_to_end(tmp_path):
    df = load_menswear(make_dataset(tmp_path, copies=15))
    assert "season" in df and set(df["season"]) == {"summer"}
    out = tmp_path / "out"
    tables = run(df, "fake", out, encoder_factory=lambda k, d: FakeEncoder(), batch_size=16,
                 n_random_users=3, reps=2)
    ret = tables["retrieval"].set_index("label")
    # colour is fully determined by the fake embedding; only ~4 test items share each colour,
    # so precision@5 cannot reach 1, but it should beat chance by far
    assert ret.loc["color", "base@5"] >= 0.7
    assert ret.loc["color", "base@5"] > ret.loc["color", "chance"]
    pref = tables["preference"]
    assert set(pref["variant"]) == {"base", "attr", "hybrid"}
    assert set(pref["method"]) == {"centroid", "logreg"}
    for f in ["summary.md", "retrieval.csv", "clustering.csv", "preference.csv",
              "preference_runs.csv", "personas.json", "meta.json", "emb_fake.npy", "sample_fake.csv"]:
        assert (out / f).exists()
    personas = json.loads((out / "personas.json").read_text())
    assert len(personas) == len(PERSONAS) + 3
