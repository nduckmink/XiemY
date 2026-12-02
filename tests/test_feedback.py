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


def test_swipes_win_over_a_shared_component():
    # Every photo shares a big common direction (like CLIP); the swipe signal must still move
    # the vector once there are many swipes.
    common = np.array([1.0, 0.0, 0.0, 0.0])
    sporty = common + 0.3 * np.array([0, 1.0, 0, 0])
    formal = common + 0.3 * np.array([0, 0, 1.0, 0])
    prior = np.array([0.0, 0.0, 0.0, 1.0])
    liked, disliked = np.stack([sporty] * 30), np.stack([formal] * 30)
    few = context_vector(prior, liked[:3], disliked[:3], n_swipes=2)
    many = context_vector(prior, liked, disliked, n_swipes=20)
    gap = lambda v: float(item_scores(np.stack([sporty, formal]), v) @ [1, -1])
    assert gap(many) > gap(few) > 0
    assert many @ prior < few @ prior
