"""Learning "fits this occasion" (or "meets this need") from swipes, starting from a sentence.

Each occasion keeps a direction in the FashionCLIP space. It starts as the embedding of a
sentence describing the occasion (zero-shot prior) and moves towards outfits the user liked for
that occasion and away from those they disliked:

    vector = prior_weight * prior + (mean of liked items - mean of disliked items)

An item's occasion score is its similarity to the vector. With no swipes it is pure zero-shot;
with many swipes the user's own choices dominate. The swipes are stored as JSON lines so the
demo can collect them and later train a shared model for all users.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


@dataclass
class Swipe:
    user: str
    context: str  # occasion key, e.g. "formal-dinner"
    items: list[str]  # item ids of the outfit shown
    liked: bool
    need: str = ""  # optional need key, e.g. "youthful"
    ts: float = field(default_factory=time.time)


def append_swipes(path: str | Path, swipes: list[Swipe]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.writelines(json.dumps(asdict(s), ensure_ascii=False) + "\n" for s in swipes)


def load_swipes(path: str | Path) -> list[Swipe]:
    p = Path(path)
    if not p.exists():
        return []
    return [Swipe(**json.loads(line)) for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def context_vector(prior: np.ndarray, liked: np.ndarray, disliked: np.ndarray,
                   prior_weight: float = 1.0) -> np.ndarray:
    """Occasion direction from the sentence prior plus liked / disliked item embeddings.

    liked / disliked: (n, d) item embeddings (each item of each swiped outfit)."""
    v = prior_weight * _unit(np.asarray(prior, float))
    if len(liked):
        v = v + _unit(np.mean([_unit(x) for x in liked], axis=0))
    if len(disliked):
        v = v - _unit(np.mean([_unit(x) for x in disliked], axis=0))
    return _unit(v)


def vectors_from_swipes(swipes: list[Swipe], emb_by_id: dict[str, np.ndarray],
                        priors: dict[str, np.ndarray], user: str | None = None,
                        prior_weight: float = 1.0, by: str = "context") -> dict[str, np.ndarray]:
    """One vector per occasion (by="context") or per need (by="need")."""
    out = {}
    for key, prior in priors.items():
        sel = [s for s in swipes if getattr(s, by) == key and (user is None or s.user == user)]
        like = [emb_by_id[i] for s in sel if s.liked for i in s.items if i in emb_by_id]
        dis = [emb_by_id[i] for s in sel if not s.liked for i in s.items if i in emb_by_id]
        out[key] = context_vector(prior, np.array(like), np.array(dis), prior_weight)
    return out


def item_scores(img: np.ndarray, vector: np.ndarray) -> np.ndarray:
    x = img / np.clip(np.linalg.norm(img, axis=1, keepdims=True), 1e-12, None)
    return x @ vector
