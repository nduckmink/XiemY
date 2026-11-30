"""Evaluation metrics for Phase 1."""

from collections.abc import Sequence


def recall_at_k(ranked_ids: Sequence[Sequence[str]], relevant_ids: Sequence[set[str]], k: int) -> float:
    """Fraction of queries with at least one relevant item in the top k."""
    if not ranked_ids:
        return 0.0
    hits = sum(1 for ranked, rel in zip(ranked_ids, relevant_ids) if rel & set(ranked[:k]))
    return hits / len(ranked_ids)
