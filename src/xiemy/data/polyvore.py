"""Maryland Polyvore outfits (Han et al., ACM MM 2017).

Metadata: github.com/xthan/polyvore-dataset (polyvore.tar.gz + category_id.txt, Apache-2.0 repo).
Images: Kaggle dataset dnepozitek/maryland-polyvore-images (unofficial mirror), one folder per
outfit: <root>/<set_id>/<index>.jpg.

We keep only the clothing items that the Vision model knows how to read (tops, bottoms,
outerwear, shoes) and flag outfits that look like menswear. Polyvore is mostly womenswear, so
"menswear-friendly" = the outfit has at least one "Men's ..." item, or none of its items (before
filtering) is clearly womenswear (dresses, skirts, heels, make-up, earrings...).
"""

from __future__ import annotations

import io
import json
import os
import re
import tarfile
import urllib.request
from pathlib import Path

import pandas as pd

META_URL = "https://raw.githubusercontent.com/xthan/polyvore-dataset/master/polyvore.tar.gz"
CATEGORY_URL = "https://raw.githubusercontent.com/xthan/polyvore-dataset/master/category_id.txt"
SPLIT_FILES = {"train": "train_no_dup.json", "valid": "valid_no_dup.json", "test": "test_no_dup.json"}
CORE_GROUPS = ("top", "bottom", "outerwear", "shoes")

_GROUP_RULES = [  # checked in order on the lower-case category name without "Men's "
    ("top", (r"activewear (tops|tank)|^tops$|tunic|blouse|cardigan|sweater|t-shirt|tank top|"
             r"sweatshirt|hoodie|shirts$|polos|camisole")),
    ("bottom", r"skirt|jeans|pants|shorts|legging|capri"),
    ("outerwear", r"outerwear|coats|jackets|vests|blazer|sportcoat"),
    ("shoes", (r"^shoes$|boot|pumps|sandal|flats|flip flop|sneaker|loafer|oxford|clog|"
               r"athletic shoes|dress shoes|slipper")),
    ("full", r"dress|gown|jumpsuit|romper|suits$"),
]
_WOMEN = re.compile(
    r"dress|skirt|pumps|blouse|legging|earring|necklace|bracelet|clutch|handbag|shoulder bag|tote|"
    r"lip|eye|mascara|makeup|nail|bra|bikini|tunic|camisole|booties|over-the-knee|hosiery|tights|"
    r"hair acc|jumpsuit|romper|flats$|wedding|maternity|intimates|panties", re.IGNORECASE)


def category_group(name: str) -> str | None:
    s = name.replace("Men's ", "").lower().strip()
    for group, pattern in _GROUP_RULES:
        if re.search(pattern, s):
            if group == "full" and "shoe" in s:
                continue
            return group
    return None


def is_womenswear_category(name: str) -> bool:
    return not name.startswith("Men's") and bool(_WOMEN.search(name))


# ---------------------------------------------------------------------------------------------
# Finding files
# ---------------------------------------------------------------------------------------------


def find_metadata(root: str | Path) -> Path | None:
    """Folder holding train_no_dup.json and category_id.txt (or cat.txt), searched shallowly."""
    root = Path(root)
    if not root.exists():
        return None
    for dirpath, dirnames, filenames in os.walk(root):
        if "train_no_dup.json" in filenames:
            return Path(dirpath)
        dirnames[:] = [d for d in dirnames if not d.isdigit() and not d.startswith(".")]
        if len(Path(dirpath).relative_to(root).parts) >= 4:
            dirnames[:] = []
    return None


def download_metadata(cache_dir: str | Path) -> Path:
    """Fetch the outfit JSON files and category names from GitHub (about 8 MB)."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    if not (cache / "train_no_dup.json").exists():
        print(f"Downloading Polyvore metadata from {META_URL}", flush=True)
        with urllib.request.urlopen(META_URL, timeout=120) as r:
            data = r.read()
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            for member in tar.getmembers():
                name = Path(member.name).name
                if member.isfile() and name.endswith((".json", ".txt")):
                    (cache / name).write_bytes(tar.extractfile(member).read())
    if not (cache / "category_id.txt").exists():
        with urllib.request.urlopen(CATEGORY_URL, timeout=60) as r:
            (cache / "category_id.txt").write_bytes(r.read())
    return cache


def find_image_root(root: str | Path, probe_set_ids: list[str]) -> tuple[Path, str] | None:
    """Folder whose sub-folders are outfit ids (nested layout), plus the image file extension.

    Walks the tree without descending into outfit folders, so it stays fast on ~200k images.
    """
    root = Path(root)
    probes = set(probe_set_ids)
    for dirpath, dirnames, _ in os.walk(root):
        hit = probes.intersection(dirnames)
        if hit:
            sid = min(hit)
            for f in sorted(os.listdir(Path(dirpath) / sid)):
                if "." in f:
                    return Path(dirpath), f.rsplit(".", 1)[1]
            return Path(dirpath), "jpg"
        dirnames[:] = [d for d in dirnames if not d.isdigit() and not d.startswith(".")]
    return None


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------


def read_categories(meta_dir: Path) -> dict[int, str]:
    path = next(meta_dir / n for n in ("category_id.txt", "cat.txt") if (meta_dir / n).exists())
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cid, name = line.strip().split(" ", 1)
            out[int(cid)] = name.strip()
    return out


def load_items(meta_dir: str | Path, splits=("train", "valid", "test"),
               groups=CORE_GROUPS, min_items: int = 3, min_groups: int = 2) -> pd.DataFrame:
    """One row per kept item: item_id (set_id_index), set_id, split, group, category, name,
    and outfit-level flags has_mens / has_womens / menswear (menswear-friendly)."""
    meta_dir = Path(meta_dir)
    cats = read_categories(meta_dir)
    rows = []
    for split in splits:
        outfits = json.loads((meta_dir / SPLIT_FILES[split]).read_text(encoding="utf-8"))
        for o in outfits:
            sid = str(o["set_id"])
            names = [cats.get(int(it["categoryid"]), "") for it in o["items"]]
            has_mens = any(n.startswith("Men's") for n in names)
            has_womens = any(is_womenswear_category(n) for n in names)
            kept = []
            for it, cname in zip(o["items"], names):
                g = category_group(cname)
                if g in groups:
                    kept.append({"item_id": f"{sid}_{it['index']}", "set_id": sid,
                                 "index": int(it["index"]), "split": split, "group": g,
                                 "category": cname, "name": str(it.get("name") or "").strip()})
            if len(kept) >= min_items and len({k["group"] for k in kept}) >= min_groups:
                for k in kept:
                    k.update(has_mens=has_mens, has_womens=has_womens,
                             menswear=has_mens or not has_womens)
                rows += kept
    return pd.DataFrame(rows)


def drop_small_outfits(items: pd.DataFrame, min_items: int = 3, min_groups: int = 2):
    """After some images failed to load: keep outfits that still have enough items."""
    g = items.groupby("set_id")
    ok = (g["item_id"].transform("size") >= min_items) & (g["group"].transform("nunique") >= min_groups)
    return items[ok].reset_index(drop=True)


def sample_outfits(items: pd.DataFrame, split: str | tuple, max_outfits: int | None,
                   seed: int = 42, keep_menswear: bool = True) -> pd.DataFrame:
    """Pick outfits from the given split(s): all menswear-friendly ones first, then random others."""
    splits = (split,) if isinstance(split, str) else tuple(split)
    sub = items[items["split"].isin(splits)]
    outfits = sub.drop_duplicates("set_id")[["set_id", "menswear"]]
    if max_outfits is not None and len(outfits) > max_outfits:
        men = outfits[outfits["menswear"]] if keep_menswear else outfits.iloc[:0]
        men = men.sample(min(len(men), max_outfits), random_state=seed)
        rest = outfits[~outfits["set_id"].isin(men["set_id"])]
        rest = rest.sample(max_outfits - len(men), random_state=seed)
        outfits = pd.concat([men, rest])
    return sub[sub["set_id"].isin(set(outfits["set_id"]))].reset_index(drop=True)
