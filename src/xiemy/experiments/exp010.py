"""EXP-010: occasion learned from data with occasion labels.

Minh chose (2026-12-02, after EXP-009b) to look for data that says which occasion an outfit is
for, instead of tuning on simulated users. Two public sources, used for different jobs:

1. Train: Polyvore Outfits titles (polyvore_outfit_titles.json, from a Hugging Face mirror of
   the original release). Outfit titles such as "office look" or "gym day" are weak occasion
   labels; EXP-008's learned path fits one small logistic regression per occasion on the item
   photos. Same comparison as EXP-008 on the new FPI wardrobes: EXP-007 rules vs zero-shot vs
   learned.
2. Independent check: FashionStylist V1 (2026, recsys-benchmark/FashionStylist), 300 men's
   outfits whose occasion was labelled by stylists (Business, Social, Sports, Travel, Daily,
   School, Home). It has no photos in the repository, only item texts, so items are embedded
   with FashionCLIP's text side. The check is rough (text instead of photos), but its labels
   were written by people for occasions, not by a shop for usage.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from xiemy.experiments import exp008
from xiemy.experiments.exp008 import OCCASIONS

FS_URL = "https://raw.githubusercontent.com/recsys-benchmark/FashionStylist/main/Dataset/Male/"
# FashionStylist occasion -> our occasion (written before any run).
FS_MAP = {"Business": "hot-office", "Social": "formal-dinner", "Sports": "gym"}


def fetch_fashionstylist(out: Path) -> Path:
    import urllib.request

    out.mkdir(parents=True, exist_ok=True)
    for f in ("look_en.csv", "label_en.csv"):
        if not (out / f).exists():
            urllib.request.urlretrieve(FS_URL + f, out / f)
    return out


def load_fashionstylist(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    looks = pd.read_csv(root / "look_en.csv")
    labels = pd.read_csv(root / "label_en.csv")
    looks["item_ids"] = looks["items"].astype(str).map(
        lambda s: [t.strip() for t in re.split(r"[,，]", s) if t.strip()])
    return looks, labels


def item_texts(labels: pd.DataFrame) -> list[str]:
    cols = [c for c in ("color", "title", "style") if c in labels]
    return [("men's " + " ".join(str(r[c]) for c in cols if pd.notna(r[c]))).strip()
            for _, r in labels.iterrows()]


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    pos, neg = s[y], s[~y]
    if not len(pos) or not len(neg):
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def fashionstylist_check(looks, labels, item_emb, text_emb, models) -> pd.DataFrame:
    """Outfit-level AUC: does the score put the stylist-labelled outfits of an occasion first?"""
    idx = {str(i): k for k, i in enumerate(labels["itemID"].astype(str))}
    x = item_emb / np.clip(np.linalg.norm(item_emb, axis=1, keepdims=True), 1e-12, None)
    rows_items = [[idx[i] for i in ids if i in idx] for ids in looks["item_ids"]]
    keep = np.array([len(r) > 0 for r in rows_items])
    occ = looks["occasion"].astype(str).values
    rows = []
    for fs_label, key in FS_MAP.items():
        k = [o.key for o in OCCASIONS].index(key)
        y = np.array([fs_label in o.split("/") for o in occ])[keep]
        zs = np.array([np.mean(x[r] @ text_emb[k]) for r, ok in zip(rows_items, keep) if ok])
        row = {"stylist_label": fs_label, "occasion": key, "outfits": int(y.sum()),
               "others": int((~y).sum()), "zero_shot_auc": round(_auc(y, zs), 3)}
        if key in models:
            lr = np.array([np.mean(models[key].decision_function(x[r]))
                           for r, ok in zip(rows_items, keep) if ok])
            row["learned_auc"] = round(_auc(y, lr), 3)
        rows.append(row)
    return pd.DataFrame(rows).set_index("stylist_label")


def run(exp004_dir, fpi_root, heads: dict, out_dir, encoder_factory, titles_path=None,
        fs_root=None, **kw) -> dict:
    out = Path(out_dir)
    cache = {}

    def factory(k, d):
        if (k, d) not in cache:
            cache[(k, d)] = encoder_factory(k, d)
        return cache[(k, d)]

    res = exp008.run(exp004_dir, fpi_root, heads, out, factory, titles_path=titles_path, **kw)
    fs = pd.DataFrame()
    if fs_root is not None and (Path(fs_root) / "look_en.csv").exists():
        print("== Independent check on FashionStylist men's outfits (stylist labels)", flush=True)
        looks, labels = load_fashionstylist(Path(fs_root))
        enc = factory(kw.get("model_key", "fashion-clip"), kw.get("device", "auto"))
        item_emb = np.asarray(enc.encode_texts(item_texts(labels)), np.float32)
        fs = fashionstylist_check(looks, labels, item_emb, res["text_emb"], res["models"])
        print(fs.to_string(), flush=True)
        fs.to_csv(out / "fashionstylist_check.csv")
        counts = looks["occasion"].value_counts().to_dict()
        with open(out / "summary.md", "a", encoding="utf-8") as f:
            f.write("\n## Independent check: FashionStylist men's outfits (stylist labels)\n\n"
                    f"{fs.to_markdown()}\n\nOccasion counts: {json.dumps(counts)}. Items are "
                    "embedded from their text (no photos in the release), so this is a rough "
                    "check. AUC 0.5 = no better than chance.\n")
    res["fashionstylist"] = fs
    return res
