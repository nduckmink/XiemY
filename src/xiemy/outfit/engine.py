"""Outfit engine v0.

score(outfit) = z(compatibility) + taste_weight * z(taste), computed only over the outfits
that pass the context rules. Rules never add points: they only remove items or outfits
(e.g. no shorts at a formal dinner, no sandals in the rain). The models decide the ranking.

- Compatibility: mean pair score of every item pair in the outfit (pair-lr model, EXP-004).
- Taste: mean of item · taste vector (centroid of likes minus dislikes, EXP-003).
- Item attributes for the rules come from the EXP-002 heads applied to the image embedding,
  so a real wardrobe photo needs no manual labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations, product

import numpy as np
import pandas as pd

from xiemy.experiments.exp004 import apply_heads

OUTFIT_GROUPS = ("top", "bottom", "shoes")  # always one of each; outerwear depends on context
ATTRS = ("category", "color", "pattern", "style")


def predict_attributes(img_emb: np.ndarray, heads: dict) -> pd.DataFrame:
    """Most likely label and its probability for each EXP-002 head (category, colour, ...)."""
    x = img_emb / np.clip(np.linalg.norm(img_emb, axis=1, keepdims=True), 1e-12, None)
    out = {}
    for attr in ATTRS:
        if attr not in heads:
            continue
        p = apply_heads(x, heads, attrs=(attr,))
        classes = np.asarray(heads[attr]["classes"])
        out[attr] = classes[p.argmax(axis=1)]
        out[f"{attr}_p"] = p.max(axis=1).round(3)
    return pd.DataFrame(out)


@dataclass(frozen=True)
class Scenario:
    """A context (weather + occasion) expressed only as filters."""

    key: str
    label: str
    exclude_category: frozenset = field(default_factory=frozenset)
    exclude_style: frozenset = field(default_factory=frozenset)
    outerwear: str = "optional"  # "required", "forbidden" or "optional"

    def item_allowed(self, attrs: pd.DataFrame) -> np.ndarray:
        ok = ~attrs["category"].isin(self.exclude_category).values
        if "style" in attrs:
            ok &= ~attrs["style"].isin(self.exclude_style).values
        return ok


SCENARIOS = [
    Scenario("any", "Không ràng buộc"),
    Scenario("hot-office", "Nóng trên 30°C, đi làm",
             frozenset({"shorts", "sandals", "sweater", "sweatshirt", "boots"}),
             frozenset({"sporty"}), outerwear="forbidden"),
    Scenario("cool-weekend", "Trời mát 15 đến 20°C, đi chơi cuối tuần",
             frozenset({"shorts", "sandals"}), frozenset(), outerwear="required"),
    Scenario("rain", "Trời mưa", frozenset({"sandals", "loafers", "formal shoes"}), frozenset(),
             outerwear="required"),
    Scenario("formal-dinner", "Tiệc tối trang trọng",
             frozenset({"t-shirt", "shorts", "sandals", "sneakers", "sweatshirt", "jeans"}),
             frozenset({"sporty"})),
    Scenario("gym", "Đi tập thể thao",
             frozenset({"shirt", "blazer", "trousers", "jeans", "formal shoes", "loafers", "boots"}),
             frozenset({"formal"}), outerwear="forbidden"),
]
SCENARIO_BY_KEY = {s.key: s for s in SCENARIOS}


def generate_outfits(groups: np.ndarray, allowed: np.ndarray | None = None,
                     outerwear: str = "optional") -> np.ndarray:
    """All (top, bottom, shoes, outerwear) index tuples; outerwear = -1 means none."""
    allowed = np.ones(len(groups), bool) if allowed is None else allowed
    pools = [np.where((groups == g) & allowed)[0] for g in OUTFIT_GROUPS]
    outer = np.where((groups == "outerwear") & allowed)[0]
    if outerwear == "forbidden":
        outer_opts = [-1]
    elif outerwear == "required":
        outer_opts = list(outer)
    else:
        outer_opts = [-1, *outer]
    if any(len(p) == 0 for p in pools) or not outer_opts:
        return np.zeros((0, 4), int)
    return np.array([(*t, o) for t in product(*pools) for o in outer_opts], dtype=int)


def pair_matrix(scorer, x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Compatibility of every item pair in a wardrobe (symmetric, diagonal unused)."""
    n = len(x)
    i, j = np.triu_indices(n, 1)
    s = scorer.score(x, groups, i, j)
    m = np.zeros((n, n), np.float32)
    m[i, j] = s
    m[j, i] = s
    return m


def outfit_compat(outfits: np.ndarray, pm: np.ndarray) -> np.ndarray:
    """Mean pair score over all pairs of items in each outfit (outerwear included if any)."""
    if len(outfits) == 0:
        return np.zeros(0)
    total = np.zeros(len(outfits))
    count = np.zeros(len(outfits))
    for a, b in combinations(range(outfits.shape[1]), 2):
        ia, ib = outfits[:, a], outfits[:, b]
        valid = (ia >= 0) & (ib >= 0)
        total[valid] += pm[ia[valid], ib[valid]]
        count[valid] += 1
    return total / np.clip(count, 1, None)


def outfit_mean(outfits: np.ndarray, item_values: np.ndarray) -> np.ndarray:
    v = np.where(outfits >= 0, item_values[np.clip(outfits, 0, None)], np.nan)
    return np.nanmean(v, axis=1)


def _z(v: np.ndarray) -> np.ndarray:
    sd = v.std()
    return (v - v.mean()) / sd if sd > 1e-9 else np.zeros_like(v)


def rank_outfits(x: np.ndarray, groups: np.ndarray, attrs: pd.DataFrame, scorer,
                 taste: np.ndarray | None = None, scenario: Scenario | None = None,
                 taste_weight: float = 1.0, pm: np.ndarray | None = None) -> pd.DataFrame:
    """Candidate outfits from a wardrobe, best first, with their compat / taste / total."""
    scenario = scenario or SCENARIO_BY_KEY["any"]
    allowed = scenario.item_allowed(attrs)
    outfits = generate_outfits(groups, allowed, scenario.outerwear)
    cols = ["top", "bottom", "shoes", "outerwear", "compat", "taste", "score"]
    if len(outfits) == 0:
        return pd.DataFrame(columns=cols)
    pm = pair_matrix(scorer, x, groups) if pm is None else pm
    compat = outfit_compat(outfits, pm)
    score = _z(compat)
    tv = np.zeros(len(outfits))
    if taste is not None:
        tv = outfit_mean(outfits, x @ taste)
        score = score + taste_weight * _z(tv)
    df = pd.DataFrame(outfits, columns=cols[:4]).assign(compat=compat, taste=tv, score=score)
    return df.sort_values("score", ascending=False).reset_index(drop=True)


def taste_vector(x_like: np.ndarray, x_dislike: np.ndarray) -> np.ndarray:
    """EXP-003 "centroid": mean of liked items minus mean of disliked items."""
    return x_like.mean(axis=0) - (x_dislike.mean(axis=0) if len(x_dislike) else 0)
