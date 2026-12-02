import numpy as np

from xiemy.outfit.feedback import (
    Swipe,
    append_swipes,
    context_vector,
    item_scores,
    load_swipes,
    vectors_from_swipes,
)


def test_swipes_round_trip(tmp_path):
    p = tmp_path / "swipes.jsonl"
    append_swipes(p, [Swipe("u1", "gym", ["a", "b"], True), Swipe("u1", "gym", ["c"], False)])
    s = load_swipes(p)
    assert len(s) == 2 and s[0].items == ["a", "b"] and not s[1].liked


def test_vector_moves_towards_likes():
    prior = np.array([1.0, 0.0, 0.0])
    sporty, formal = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
    v = context_vector(prior, np.array([sporty]), np.array([formal]))
    s = item_scores(np.stack([sporty, formal]), v)
    assert s[0] > s[1]
    assert np.allclose(context_vector(prior, np.zeros((0, 3)), np.zeros((0, 3))), prior)
    emb = {"a": sporty, "b": formal}
    vs = vectors_from_swipes([Swipe("u", "gym", ["a"], True), Swipe("u", "gym", ["b"], False)],
                             emb, {"gym": prior, "rain": prior})
    assert vs["gym"] @ sporty > vs["rain"] @ sporty
