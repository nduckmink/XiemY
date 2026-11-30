"""Menswear taxonomy v0. A starting point, expected to change."""

CATEGORIES = {
    "top": ["t-shirt", "polo", "shirt", "sweater", "hoodie"],
    "outerwear": ["jacket", "blazer", "coat", "bomber"],
    "bottom": ["jeans", "chinos", "trousers", "shorts", "joggers"],
    "footwear": ["sneakers", "loafers", "boots", "derby", "sandals"],
    "accessory": ["belt", "watch", "cap", "bag"],
}

ATTRIBUTES = {
    "color": ["black", "white", "grey", "navy", "beige", "brown", "olive", "blue", "other"],
    "pattern": ["solid", "striped", "checked", "printed", "graphic"],
    "material": ["cotton", "linen", "denim", "wool", "polyester", "leather", "knit"],
    "fit": ["slim", "regular", "relaxed", "oversized"],
    "style": ["casual", "smart-casual", "formal", "streetwear", "sporty", "minimal"],
}


def all_subcategories() -> list[str]:
    return [sub for subs in CATEGORIES.values() for sub in subs]
