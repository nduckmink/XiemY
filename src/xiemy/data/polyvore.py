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
    r"dress|skirt|pumps|heels?\b|heeled|blouse|legging|earring|necklace|bracelet|clutch|handbag|"
    r"shoulder bag|tote|lip|eye|mascara|makeup|nail|bra\b|bras\b|sports bra|bikini|swimsuit|tunic|"
    r"camisole|bootie|over-the-knee|hosiery|tights|hair acc|jumpsuit|romper|flats$|wedding|"
    r"maternity|intimates|panties|bodie|bodysuit|kimono|platform|coverup", re.IGNORECASE)
_MEN_NAME = re.compile(r"\bmen'?s\b|\bmens\b|\bfor men\b|\bmale\b", re.IGNORECASE)
_WOMEN_NAME = re.compile(r"women|ladies|\bheels?\b|\bpumps?\b", re.IGNORECASE)


def category_group(name: str) -> str | None:
    s = name.replace("Men's ", "").lower().strip()
    s = s.removeprefix("male ")
    for group, pattern in _GROUP_RULES:
        if re.search(pattern, s):
            if group == "full" and "shoe" in s:
                continue
            return group
    return None


def is_mens_item(category: str, name: str = "") -> bool:
    """Men's Polyvore category ("Men's Shirts", or "male jeans" in relabelled copies),
    or a product name that says men's and not women's."""
    c = (category or "").strip()
    if c.startswith("Men's") or c.lower().startswith("male "):
        return True
    n = name if isinstance(name, str) else ""
    return bool(_MEN_NAME.search(n)) and not _WOMEN_NAME.search(n)


def is_womens_item(category: str, name: str = "") -> bool:
    c = (category or "").strip()
    if c.startswith("Men's") or c.lower().startswith("male "):
        return False
    n = name if isinstance(name, str) else ""
    return bool(_WOMEN.search(c)) or bool(_WOMEN_NAME.search(n))


def is_womenswear_category(name: str) -> bool:
    return is_womens_item(name)


def outfit_flags(pairs) -> dict:
    """pairs = [(category, name), ...] for every item of one outfit."""
    pairs = list(pairs)
    has_mens = any(is_mens_item(c, n) for c, n in pairs)
    has_womens = any(is_womens_item(c, n) for c, n in pairs)
    return {"has_mens": has_mens, "has_womens": has_womens, "menswear": has_mens or not has_womens}


def relabel_menswear(items: pd.DataFrame) -> pd.DataFrame:
    """Recompute outfit flags from the kept items (for results saved by an older version)."""
    flags = {sid: outfit_flags(zip(g["category"].fillna(""), g["name"].fillna("")))
             for sid, g in items.groupby("set_id")}
    out = items.copy()
    for col in ("has_mens", "has_womens", "menswear"):
        out[col] = out["set_id"].map(lambda s, col=col: flags[s][col])
    return out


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
            flags = outfit_flags(zip(names, [str(it.get("name") or "") for it in o["items"]]))
            kept = []
            for it, cname in zip(o["items"], names):
                g = category_group(cname)
                if g in groups:
                    kept.append({"item_id": f"{sid}_{it['index']}", "set_id": sid,
                                 "index": int(it["index"]), "split": split, "group": g,
                                 "category": cname, "name": str(it.get("name") or "").strip()})
            if len(kept) >= min_items and len({k["group"] for k in kept}) >= min_groups:
                for k in kept:
                    k.update(flags)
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


# ---------------------------------------------------------------------------------------------
# Polyvore Outfits (Vasileva et al., ECCV 2018): the other common Polyvore release.
# Layout: polyvore_item_metadata.json, categories.csv, {nondisjoint,disjoint}/{train,valid,test}.json
# and images/<item_id>.jpg. Outfits: [{"set_id": ..., "items": [{"item_id": ..., "index": 1}]}].
# ---------------------------------------------------------------------------------------------

_SEMANTIC_GROUP = {"tops": "top", "bottoms": "bottom", "outerwear": "outerwear", "shoes": "shoes",
                   "all-body": "full"}


def find_outfits_metadata(root: str | Path, version: str = "nondisjoint") -> Path | None:
    """Folder holding polyvore_item_metadata.json and <version>/train.json (or train.json)."""
    root = Path(root)
    if not root.exists():
        return None
    for dirpath, dirnames, filenames in os.walk(root):
        if "polyvore_item_metadata.json" in filenames:
            d = Path(dirpath)
            if (d / version / "train.json").exists() or (d / "train.json").exists():
                return d
        dirnames[:] = [d for d in dirnames if d != "images" and not d.startswith(".")]
        if len(Path(dirpath).relative_to(root).parts) >= 4:
            dirnames[:] = []
    return None


def _read_outfits_categories(meta_dir: Path) -> dict[str, tuple[str, str]]:
    import csv

    out = {}
    path = meta_dir / "categories.csv"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for row in csv.reader(f):
                if len(row) >= 2 and row[0].strip().isdigit():
                    out[row[0].strip()] = (row[1].strip(), row[2].strip() if len(row) > 2 else "")
    return out


def load_outfits_items(meta_dir: str | Path, version: str = "nondisjoint",
                       splits=("train", "valid", "test"), groups=CORE_GROUPS,
                       min_items: int = 3, min_groups: int = 2) -> pd.DataFrame:
    """Same columns as load_items, plus image_key (the item_id used for the image file name)."""
    meta_dir = Path(meta_dir)
    meta = json.loads((meta_dir / "polyvore_item_metadata.json").read_text(encoding="utf-8"))
    cats = _read_outfits_categories(meta_dir)
    split_dir = meta_dir / version if (meta_dir / version).exists() else meta_dir
    rows = []
    for split in splits:
        path = split_dir / f"{split}.json"
        if not path.exists():
            continue
        for o in json.loads(path.read_text(encoding="utf-8")):
            sid = str(o["set_id"])
            info = []
            for it in o["items"]:
                m = meta.get(str(it["item_id"]), {})
                cname, semantic = cats.get(str(m.get("category_id", "")), ("", ""))
                semantic = m.get("semantic_category") or semantic
                info.append((it, m, cname, semantic))
            flags = outfit_flags((c or sem, str(m.get("title") or "")) for _, m, c, sem in info)
            kept = []
            for it, m, cname, semantic in info:
                g = category_group(cname) if cname else None
                g = g or _SEMANTIC_GROUP.get(semantic)
                if g in groups:
                    kept.append({"item_id": f"{sid}_{it['index']}", "set_id": sid,
                                 "index": int(it["index"]), "split": split, "group": g,
                                 "category": cname or semantic,
                                 "name": str(m.get("title") or m.get("url_name") or "").strip(),
                                 "image_key": str(it["item_id"])})
            if len(kept) >= min_items and len({k["group"] for k in kept}) >= min_groups:
                for k in kept:
                    k.update(flags)
                rows += kept
    return pd.DataFrame(rows)


def find_flat_image_dir(root: str | Path, probe_keys: list[str]) -> tuple[Path, str] | None:
    """Folder holding <item_id>.<ext> files for the given item ids."""
    probes = list(dict.fromkeys(probe_keys))[:50]
    for dirpath, dirnames, filenames in os.walk(root):
        if len(filenames) > 100:
            names = set(filenames)
            for ext in ("jpg", "jpeg", "png", "webp"):
                if sum(f"{p}.{ext}" in names for p in probes) >= max(1, len(probes) // 5):
                    return Path(dirpath), ext
        dirnames[:] = [d for d in dirnames if not d.isdigit() and not d.startswith(".")]
    return None
