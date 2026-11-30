from xiemy.eval.metrics import recall_at_k
from xiemy.taxonomy import all_subcategories


def test_taxonomy_not_empty():
    assert "trousers" in all_subcategories()
    assert "chinos" not in all_subcategories()


def test_recall_at_k():
    ranked = [["a", "b", "c"], ["x", "y", "z"]]
    relevant = [{"b"}, {"q"}]
    assert recall_at_k(ranked, relevant, k=2) == 0.5
