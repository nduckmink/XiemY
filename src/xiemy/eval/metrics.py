"""Evaluation metrics for Phase 1."""

from collections.abc import Sequence


def recall_at_k(ranked_ids: Sequence[Sequence[str]], relevant_ids: Sequence[set[str]], k: int) -> float:
    """Fraction of queries with at least one relevant item in the top k."""
    if not ranked_ids:
        return 0.0
    hits = sum(1 for ranked, rel in zip(ranked_ids, relevant_ids) if rel & set(ranked[:k]))
    return hits / len(ranked_ids)


def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    if not y_true:
        return 0.0
    return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)


def per_class_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> dict[str, float]:
    """F1 for every class that appears in y_true (classes absent from the ground truth are skipped)."""
    out = {}
    for c in sorted(set(y_true)):
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        denom = 2 * tp + fp + fn
        out[c] = 2 * tp / denom if denom else 0.0
    return out


def macro_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """Unweighted mean of per-class F1, so rare classes count as much as common ones."""
    f1 = per_class_f1(y_true, y_pred)
    return sum(f1.values()) / len(f1) if f1 else 0.0
