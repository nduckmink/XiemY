"""Menswear taxonomy v0 (agreed in docs/decisions/step-0.md).

Scope: 4 garment groups, 4 attributes. Accessories, material and fit are deferred to v1.
Revised after EXP-001 (2026-11-30): smart-casual removed (4 examples in the data) and chinos
merged into trousers (chinos labels came from product names and were unreliable).
"""

CATEGORIES: dict[str, list[str]] = {
    "top": ["t-shirt", "polo", "shirt", "sweater", "sweatshirt"],
    "outerwear": ["jacket", "blazer", "coat"],
    "bottom": ["jeans", "trousers", "shorts"],
    "footwear": ["sneakers", "loafers", "boots", "formal shoes", "sandals"],
}

ATTRIBUTES: dict[str, list[str]] = {
    "color": ["black", "white", "grey", "navy", "blue", "beige", "brown", "olive", "other"],
    "pattern": ["solid", "striped", "checked", "printed"],
    "style": ["casual", "formal", "sporty"],
}

# Attributes evaluated in EXP-001, in report order.
EVAL_ATTRIBUTES = ["group", "category", "color", "pattern", "style"]

# Natural-language label used in prompts when it differs from the label id.
PROMPT_NAMES: dict[str, str] = {
    "sweatshirt": "sweatshirt or hoodie",
    "formal shoes": "formal leather shoes",
    "sporty": "sporty athletic",
    "printed": "printed graphic",
    "other": "brightly colored",
    "top": "top such as a shirt or t-shirt",
    "outerwear": "jacket or coat",
    "bottom": "pair of trousers, jeans or shorts",
    "footwear": "pair of shoes",
}

# Prompt templates per attribute. Scores are averaged over templates (prompt ensembling).
PROMPT_TEMPLATES: dict[str, list[str]] = {
    "group": ["a product photo of a men's {}.", "a photo of a {}."],
    "category": ["a product photo of a men's {}.", "a photo of a {}."],
    "color": ["a product photo of a {} men's clothing item.", "a photo of something {} in color."],
    "pattern": ["a product photo of a {} men's clothing item.", "a photo of clothing with a {} pattern."],
    "style": ["a product photo of a {} men's clothing item.", "a photo of {} menswear."],
}


def all_subcategories() -> list[str]:
    return [sub for subs in CATEGORIES.values() for sub in subs]


def group_of(subcategory: str) -> str:
    for group, subs in CATEGORIES.items():
        if subcategory in subs:
            return group
    raise KeyError(subcategory)


def labels_for(attribute: str) -> list[str]:
    if attribute == "group":
        return list(CATEGORIES)
    if attribute == "category":
        return all_subcategories()
    return list(ATTRIBUTES[attribute])


def prompts_for(attribute: str) -> dict[str, list[str]]:
    """Map each label of an attribute to its prompt texts."""
    templates = PROMPT_TEMPLATES[attribute]
    return {
        label: [t.format(PROMPT_NAMES.get(label, label)) for t in templates]
        for label in labels_for(attribute)
    }
