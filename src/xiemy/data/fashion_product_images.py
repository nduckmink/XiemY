"""Fashion Product Images (Kaggle: paramaggarwal/fashion-product-images-dataset).

Reads styles.csv, keeps men's items and maps the source labels onto taxonomy v0.
Pattern is not a column in the source: it is derived from keywords in the product name
(weak labels; rows without a pattern keyword get no pattern label).
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from xiemy.taxonomy import group_of

ARTICLE_TYPE_MAP = {
    "Tshirts": "t-shirt",
    "Shirts": "shirt",
    "Sweaters": "sweater",
    "Sweatshirts": "sweatshirt",
    "Jackets": "jacket",
    "Rain Jacket": "jacket",
    "Blazers": "blazer",
    "Jeans": "jeans",
    "Trousers": "trousers",
    "Shorts": "shorts",
    "Casual Shoes": "sneakers",
    "Sports Shoes": "sneakers",
    "Formal Shoes": "formal shoes",
    "Sandals": "sandals",
    "Sports Sandals": "sandals",
}

# Name keywords that refine the subcategory: (article types it applies to, keyword, subcategory).
NAME_REFINEMENTS = [
    ({"Tshirts"}, "polo", "polo"),
    ({"Casual Shoes", "Formal Shoes"}, "loafer", "loafers"),
    ({"Casual Shoes", "Formal Shoes", "Sports Shoes"}, "boot", "boots"),
    ({"Jackets"}, "coat", "coat"),
]

COLOR_MAP = {
    "Black": "black",
    "White": "white",
    "Off White": "white",
    "Grey": "grey",
    "Grey Melange": "grey",
    "Charcoal": "grey",
    "Steel": "grey",
    "Navy Blue": "navy",
    "Blue": "blue",
    "Turquoise Blue": "blue",
    "Beige": "beige",
    "Cream": "beige",
    "Khaki": "beige",
    "Brown": "brown",
    "Tan": "brown",
    "Coffee Brown": "brown",
    "Mushroom Brown": "brown",
    "Taupe": "brown",
    "Olive": "olive",
}
# Source colours that are ambiguous for a single-colour label; rows get no colour label.
COLOR_DROP = {"Multi", "Silver", "Gold", "Metallic", "Bronze", "Copper", "Skin", "Nude", "Fluorescent Green"}

STYLE_MAP = {
    "Casual": "casual",
    "Formal": "formal",
    "Sports": "sporty",
}

PATTERN_KEYWORDS = [
    ("striped", re.compile(r"\bstripe[sd]?\b", re.IGNORECASE)),
    ("checked", re.compile(r"\bcheck(ed|s)?\b|\bplaid\b", re.IGNORECASE)),
    ("printed", re.compile(r"\bprint(ed)?\b|\bgraphic\b", re.IGNORECASE)),
    ("solid", re.compile(r"\bsolid\b|\bplain\b", re.IGNORECASE)),
]


def map_subcategory(article_type: str, name: str) -> str | None:
    sub = ARTICLE_TYPE_MAP.get(article_type)
    if sub is None:
        return None
    lname = (name or "").lower()
    for types, keyword, refined in NAME_REFINEMENTS:
        if article_type in types and keyword in lname:
            return refined
    return sub


def map_color(base_colour: str) -> str | None:
    if not isinstance(base_colour, str) or base_colour in COLOR_DROP:
        return None
    return COLOR_MAP.get(base_colour, "other")


def map_pattern(name: str) -> str | None:
    for label, rx in PATTERN_KEYWORDS:
        if isinstance(name, str) and rx.search(name):
            return label
    return None


def find_styles_csv(root: str | Path) -> Path:
    """Locate styles.csv anywhere under root (Kaggle input folder layouts vary)."""
    root = Path(root)
    if root.is_file():
        return root
    # Look a few levels deep first: rglob over a 44k-image dataset is slow.
    hits = []
    for depth in range(4):
        hits = sorted(root.glob("/".join(["*"] * depth + ["styles.csv"])))
        if hits:
            break
    if not hits:
        hits = sorted(root.rglob("styles.csv"), key=lambda p: len(p.parts))
    if not hits:
        raise FileNotFoundError(f"styles.csv not found under {root}")
    return hits[0]


def load_menswear(root: str | Path) -> pd.DataFrame:
    """Return men's items mapped to taxonomy v0.

    Columns: id, image_path, name, group, category, color, pattern, style, season.
    season is not part of the taxonomy; EXP-003 uses it as a label no model was trained on.
    Missing labels are None and are skipped when scoring that attribute.
    """
    csv_path = find_styles_csv(root)
    df = pd.read_csv(csv_path, on_bad_lines="skip")
    df = df[df["gender"] == "Men"].copy()
    names = df["productDisplayName"].fillna("")
    df["category"] = [map_subcategory(a, n) for a, n in zip(df["articleType"], names)]
    df = df[df["category"].notna()].copy()
    names = df["productDisplayName"].fillna("")
    df["group"] = df["category"].map(group_of)
    df["color"] = df["baseColour"].map(map_color)
    df["pattern"] = names.map(map_pattern)
    df["style"] = df["usage"].map(STYLE_MAP)
    df["season"] = df["season"].str.lower() if "season" in df else None

    image_dir = csv_path.parent / "images"
    df["image_path"] = [str(image_dir / f"{i}.jpg") for i in df["id"]]
    df["name"] = names
    cols = ["id", "image_path", "name", "group", "category", "color", "pattern", "style", "season"]
    out = df[cols].reset_index(drop=True)
    return out.astype(object).where(out.notna(), None)


def sample_balanced(df: pd.DataFrame, n: int, seed: int = 42, by: str = "category") -> pd.DataFrame:
    """Sample about n rows, spreading evenly over `by` so rare classes are represented."""
    if n >= len(df):
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    groups = df.groupby(by)
    per_class = max(1, n // groups.ngroups)
    picked = groups.apply(lambda g: g.sample(min(len(g), per_class), random_state=seed))
    picked = picked.reset_index(drop=True)
    if len(picked) < n:
        rest = df[~df["id"].isin(picked["id"])]
        picked = pd.concat([picked, rest.sample(n - len(picked), random_state=seed)])
    return picked.sample(frac=1.0, random_state=seed).reset_index(drop=True)
