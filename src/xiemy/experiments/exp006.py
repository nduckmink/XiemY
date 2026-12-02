"""EXP-006: Outfit engine v0 on sample men's wardrobes made of real product photos.

EXP-005 tested the engine on wardrobes pooled from Polyvore, the same data its compatibility
model was trained on. Here the wardrobe is new: men's product photos from Fashion Product
Images, which the engine has never seen as outfits.

1. Compatibility model: pair-lr on the hybrid embedding, trained on the EXP-004 Polyvore outfits.
2. Catalog: men's tops, bottoms, shoes and outerwear from Fashion Product Images, minus the
   items EXP-002 trained its attribute heads on. Each wardrobe is about 22 items.
3. The engine only sees the photos: category, colour and style are predicted from the image
   (EXP-002 heads), and the item's group (top/bottom/shoes/outerwear) comes from the predicted
   category, as it would for a user's own wardrobe photo. The shop labels are kept aside to check.
4. Onboarding (simulated): a user swipes like/dislike on 20 sample outfits made from a separate
   pool of items; the 5 best and 5 worst for the user's hidden taste give the taste vector.
5. Checks
   A. Attribute agreement: predicted labels vs the shop labels on these new photos.
   B. Rule leaks: the rules filter on predicted labels; how often does a suggested outfit
      still break the rule according to the shop labels (e.g. sandals that slipped into "rain")?
   C. Taste: do the top 10 suit the user's hidden taste better after onboarding than before?
   D. Lookbook images to judge the outfits by eye (there is no ground truth for "looks good").
"""

from __future__ import annotations

import json
import time
from contextlib import suppress
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from xiemy.data.fashion_product_images import load_menswear
from xiemy.experiments.exp002 import embed_streaming
from xiemy.experiments.exp003 import PERSONAS, random_personas, true_utility
from xiemy.experiments.exp004 import build_variants
from xiemy.experiments.exp005 import _percentile, load_exp004, train_compat
from xiemy.outfit.engine import (
    SCENARIOS,
    outfit_mean,
    pair_matrix,
    predict_attributes,
    rank_outfits,
    taste_vector,
)
from xiemy.taxonomy import group_of

# Items per group in one wardrobe: a plausible small men's wardrobe.
SLOTS = {"top": 8, "bottom": 5, "shoes": 5, "outerwear": 4}
N_CARDS = 20  # onboarding outfits shown to the user
N_LIKE = 5
TOP_K = 10
SHOW = 3  # outfits per situation in the lookbook


def engine_group(category: str) -> str:
    """Taxonomy group, with footwear named "shoes" as in the outfit engine."""
    g = group_of(category)
    return "shoes" if g == "footwear" else g


def load_catalog(fpi_root: str | Path, exclude_ids=()) -> pd.DataFrame:
    """Men's items with a photo on disk, without the items the attribute heads were trained on."""
    cat = load_menswear(fpi_root)
    cat = cat[~cat["id"].astype(str).isin({str(i) for i in exclude_ids})]
    cat = cat[[Path(p).exists() for p in cat["image_path"]]]
    cat = cat.assign(group=cat["category"].map(engine_group))
    return cat.reset_index(drop=True)


def _spread_pick(df: pd.DataFrame, n: int, rng) -> list[int]:
    """n row labels of df, spread over categories so a wardrobe is not all t-shirts."""
    by_cat = {c: list(rng.permutation(g.index.values)) for c, g in df.groupby("category")}
    picked = []
    while len(picked) < n and any(by_cat.values()):
        for c in rng.permutation(sorted(by_cat)):
            if by_cat[c] and len(picked) < n:
                picked.append(int(by_cat[c].pop()))
    return picked


CARD_GROUPS = ("top", "bottom", "shoes")  # onboarding outfits have no outerwear


def plan_wardrobes(counts: dict, n_wardrobes: int, pool_size: int, slots: dict = SLOTS):
    """How many wardrobes the catalog supports, and items per group in each.

    The onboarding pool is set aside first (pool_size // 3 tops, bottoms and shoes). The number
    of wardrobes is capped so every wardrobe gets its full top/bottom/shoes slots; outerwear is
    scarce in the catalog, so a wardrobe gets fewer jackets (even none) rather than fewer clothes.
    """
    per_pool = max(1, pool_size // len(CARD_GROUPS))
    n = n_wardrobes
    for g in CARD_GROUPS:
        n = min(n, (counts.get(g, 0) - per_pool) // slots[g])
    n = max(n, 0)
    plan = dict(slots)
    if "outerwear" in slots and n:
        plan["outerwear"] = min(slots["outerwear"], counts.get("outerwear", 0) // n)
    return n, plan, per_pool


def sample_wardrobes(cat: pd.DataFrame, n_wardrobes: int, pool_size: int, seed: int = 42,
                     slots: dict = SLOTS) -> tuple[list[np.ndarray], np.ndarray]:
    """Disjoint wardrobes (catalog row indices), plus a separate onboarding pool."""
    rng = np.random.default_rng(seed)
    counts = cat["group"].value_counts().to_dict()
    n, plan, per_pool = plan_wardrobes(counts, n_wardrobes, pool_size, slots)
    if n == 0:
        raise ValueError(f"Catalog too small for one wardrobe plus the onboarding pool: {counts}")
    if n < n_wardrobes or plan != slots:
        print(f"  Catalog supports {n} wardrobes of {plan} (asked {n_wardrobes} of {slots})",
              flush=True)
    free = cat.copy()
    pool = []
    for group in CARD_GROUPS:
        pool += _spread_pick(free[free["group"] == group], per_pool, rng)
    free = free.drop(index=pool)
    wardrobes = []
    for _ in range(n):
        idx = []
        for group, k in plan.items():
            idx += _spread_pick(free[free["group"] == group], k, rng)
        free = free.drop(index=idx)
        wardrobes.append(np.array(idx))
    return wardrobes, np.array(pool)


def embed_catalog(cat: pd.DataFrame, rows: np.ndarray, encoder, out: Path, batch_size: int = 32):
    """Image embeddings for the chosen rows; cached in out/emb_fpi.npy + fpi_ids.csv."""
    ids = cat["id"].astype(str).values[rows]
    cache_emb, cache_ids = out / "emb_fpi.npy", out / "fpi_ids.csv"
    cached = {}
    if cache_emb.exists() and cache_ids.exists():
        old = np.load(cache_emb)
        old_ids = pd.read_csv(cache_ids, dtype=str)["id"].values
        cached = dict(zip(old_ids, old))
    todo = [i for i, k in enumerate(ids) if k not in cached]
    if todo:
        print(f"Embedding {len(todo)} photos ({len(ids) - len(todo)} from cache)", flush=True)
        paths = list(cat["image_path"].values[rows[todo]])
        emb, ok, ips = embed_streaming(encoder, paths, batch_size)
        print(f"  {ips:.1f} images/s", flush=True)
        for j, e in zip(ok, emb):
            cached[ids[todo[j]]] = e
        keys = sorted(cached)
        np.save(cache_emb, np.stack([cached[k] for k in keys]).astype(np.float32))
        pd.DataFrame({"id": keys}).to_csv(cache_ids, index=False)
    keep = np.array([k in cached for k in ids])
    img = np.stack([cached[k] for k in ids[keep]]) if keep.any() else np.zeros((0, 0))
    return keep, img


def attribute_agreement(cat: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for attr in ("group", "category", "color", "style"):
        if attr not in pred:
            continue
        truth = cat[attr].values
        has = pd.notna(truth)
        rows.append({"attribute": attr, "n": int(has.sum()),
                     "agreement": round(float((pred[attr].values[has] == truth[has]).mean()), 3)})
    return pd.DataFrame(rows).set_index("attribute")


def onboarding(cards: np.ndarray, u: np.ndarray, x: np.ndarray, rng, noise: float = 0.3):
    """Simulated swipes: like the N_LIKE best cards for the user, dislike the N_LIKE worst."""
    card_u = outfit_mean(cards, u) + rng.normal(0, noise, len(cards))
    order = np.argsort(-card_u)
    liked, disliked = cards[order[:N_LIKE]], cards[order[-N_LIKE:]]
    return taste_vector(x[liked[liked >= 0]], x[disliked[disliked >= 0]]), liked


def breaks_rule(outfit, sc, cat_rows: pd.DataFrame) -> bool:
    """True if the outfit breaks the situation's rule by the shop labels."""
    items = [i for i in outfit if i >= 0]
    sub = cat_rows.iloc[items]
    if sub["category"].isin(sc.exclude_category).any():
        return True
    if sub["style"].isin(sc.exclude_style).any():
        return True
    if sc.outerwear == "required" and not (sub["group"] == "outerwear").any():
        return True
    if sc.outerwear == "forbidden" and (sub["group"] == "outerwear").any():
        return True
    return bool((sub["group"].values[:3] != np.array(["top", "bottom", "shoes"])).any())


def evaluate(cat, x, pred, wardrobes, cards, scorer, personas, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pgroup = pred["group"].values
    rows = []
    for persona in personas:
        u = true_utility(cat, persona, 0.0, rng)
        tv, _ = onboarding(cards, u, x, rng)
        for w, idx in enumerate(wardrobes):
            g, a = pgroup[idx], pred.iloc[idx].reset_index(drop=True)
            pm = pair_matrix(scorer, x[idx], g)
            truth = cat.iloc[idx].reset_index(drop=True)
            for sc in SCENARIOS:
                before = rank_outfits(x[idx], g, a, scorer, scenario=sc, pm=pm)
                after = rank_outfits(x[idx], g, a, scorer, taste=tv, scenario=sc, pm=pm)
                row = {"persona": persona.name, "wardrobe": w, "scenario": sc.key,
                       "n_outfits": len(after)}
                if len(after):
                    outs = after[["top", "bottom", "shoes", "outerwear"]].values
                    util = outfit_mean(outs, u[idx])
                    comp = after["compat"].values
                    top = np.arange(min(TOP_K, len(after)))
                    b_outs = before[["top", "bottom", "shoes", "outerwear"]].values
                    b_util = outfit_mean(b_outs, u[idx])
                    row.update({
                        "taste_pct_before": round(_percentile(b_util, top), 4),
                        "taste_pct_after": round(_percentile(util, top), 4),
                        "compat_pct_after": round(_percentile(comp, top), 4),
                        f"leak_top{SHOW}": float(np.mean([breaks_rule(o, sc, truth)
                                                          for o in outs[:SHOW]])),
                    })
                rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Lookbook images
# ---------------------------------------------------------------------------------------------


@cache
def _font(size: int):
    from PIL import ImageFont

    candidates = ["DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                  "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]
    try:
        import matplotlib

        candidates.insert(0, str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"))
    except ImportError:
        pass  # fall back to system fonts
    for c in candidates:
        with suppress(OSError):
            return ImageFont.truetype(c, size)
    print("No Vietnamese-capable font found; lookbook text may show boxes", flush=True)
    return ImageFont.load_default()


def _thumb(path: str, w: int, h: int):
    from PIL import Image

    canvas = Image.new("RGB", (w, h), "white")
    try:
        im = Image.open(path).convert("RGB")
        im.thumbnail((w, h))
        canvas.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    except OSError:
        print(f"could not read {path}", flush=True)
    return canvas


def wardrobe_image(paths, labels, path: Path, title: str, tw: int = 90, th: int = 120,
                   per_row: int = 11):
    from PIL import Image, ImageDraw

    f, ft = _font(11), _font(16)
    n = len(paths)
    nrows = (n + per_row - 1) // per_row
    img = Image.new("RGB", (per_row * (tw + 6) + 10, 40 + nrows * (th + 22)), "white")
    d = ImageDraw.Draw(img)
    d.text((10, 10), title, fill="black", font=ft)
    for k, (p, lab) in enumerate(zip(paths, labels)):
        x0 = 10 + (k % per_row) * (tw + 6)
        y0 = 40 + (k // per_row) * (th + 22)
        img.paste(_thumb(p, tw, th), (x0, y0))
        d.text((x0, y0 + th + 3), lab[:16], fill="#444", font=f)
    img.save(path)


def lookbook_image(blocks, path: Path, title: str, tw: int = 72, th: int = 96):
    """blocks: list of (situation label, [outfit = list of image paths, ...][, note if empty])."""
    from PIL import Image, ImageDraw

    f, ft = _font(13), _font(16)
    outfit_w = 4 * (tw + 3) + 18
    width = 10 + SHOW * outfit_w
    height = 40 + len(blocks) * (th + 34)
    img = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(img)
    d.text((10, 10), title, fill="black", font=ft)
    for r, block in enumerate(blocks):
        label, outfits = block[0], block[1]
        note = block[2] if len(block) > 2 else ""
        y0 = 40 + r * (th + 34)
        d.text((10, y0), label, fill="#1a4d8f", font=f)
        if note and outfits:
            x_note = 20 + int(d.textlength(label, font=f))
            d.text((x_note, y0), note, fill="#b5581c", font=f)
        if not outfits:
            d.text((10, y0 + 30), "(tủ đồ không còn bộ nào hợp quy tắc)", fill="#999", font=f)
            if note:
                d.text((10, y0 + 50), note, fill="#b5581c", font=f)
        for k, paths in enumerate(outfits):
            x0 = 10 + k * outfit_w
            d.text((x0, y0 + 16), f"#{k + 1}", fill="#666", font=_font(10))
            for j, p in enumerate(paths):
                img.paste(_thumb(p, tw, th), (x0 + 18 + j * (tw + 3), y0 + 18))
            d.rectangle([x0 + 14, y0 + 16, x0 + outfit_w - 4, y0 + th + 20], outline="#ddd")
    img.save(path)


def make_lookbooks(cat, x, pred, wardrobe, cards, scorer, out: Path, seed: int = 42) -> list[str]:
    rng = np.random.default_rng(seed)
    paths = cat["image_path"].values
    g = pred["group"].values[wardrobe]
    a = pred.iloc[wardrobe].reset_index(drop=True)
    pm = pair_matrix(scorer, x[wardrobe], g)
    files = []
    wardrobe_image(paths[wardrobe], [f"{c}" for c in a["category"]], out / "wardrobe.png",
                   f"Tủ đồ mẫu: {len(wardrobe)} món (chữ dưới ảnh = loại đồ máy tự đoán)")
    files.append("wardrobe.png")
    for persona in PERSONAS[:3]:
        u = true_utility(cat, persona, 0.0, rng)
        tv, liked = onboarding(cards, u, x, rng)
        blocks = [(f"Đã thích khi onboarding ({SHOW} trong {N_LIKE} bộ)",
                   [list(paths[[i for i in c if i >= 0]]) for c in liked[:SHOW]])]
        for sc in SCENARIOS:
            r = rank_outfits(x[wardrobe], g, a, scorer, taste=tv, scenario=sc, pm=pm)
            outs = [[wardrobe[int(row[c])] for c in ("outerwear", "top", "bottom", "shoes")
                     if row[c] >= 0] for _, row in r.head(SHOW).iterrows()]
            blocks.append((sc.label, [list(paths[o]) for o in outs]))
        name = f"lookbook_{persona.name}.png"
        lookbook_image(blocks, out / name, f"Gu: {persona.description}")
        files.append(name)
    return files


# ---------------------------------------------------------------------------------------------


def run(exp004_dir: str | Path, fpi_root: str | Path, heads: dict, out_dir: str | Path,
        encoder_factory, model_key: str = "fashion-clip", device: str = "auto",
        exclude_ids=(), n_wardrobes: int = 20, pool_size: int = 200, n_random_users: int = 10,
        batch_size: int = 32, seed: int = 42) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print("== Compatibility model from EXP-004 (Polyvore)", flush=True)
    items, xp, _ = load_exp004(exp004_dir, heads)
    scorer = train_compat(items, xp, seed)

    print("== Men's catalog (Fashion Product Images)", flush=True)
    cat = load_catalog(fpi_root, exclude_ids)
    print(f"  {len(cat)} items with photos: {cat['group'].value_counts().to_dict()}", flush=True)
    wardrobes, pool = sample_wardrobes(cat, n_wardrobes, pool_size, seed)
    rows = np.concatenate([*wardrobes, pool])
    keep, img = embed_catalog(cat, rows, encoder_factory(model_key, device), out, batch_size)
    lost = set(rows[~keep])
    if lost:
        print(f"  {len(lost)} photos could not be read and are left out", flush=True)
    wardrobes = [np.array([i for i in w if i not in lost]) for w in wardrobes]
    pool = np.array([i for i in pool if i not in lost])

    # Work on the embedded rows only, re-indexed 0..n-1.
    sub_rows = rows[keep]
    remap = {int(r): k for k, r in enumerate(sub_rows)}
    sub = cat.iloc[sub_rows].reset_index(drop=True)
    wardrobes = [np.array([remap[int(i)] for i in w]) for w in wardrobes]
    pool = np.array([remap[int(i)] for i in pool])
    x = build_variants(img, None, heads)["hybrid"]
    pred = predict_attributes(img, heads)
    pred["group"] = pred["category"].map(engine_group)

    print("== A. Attribute agreement", flush=True)
    agree = attribute_agreement(sub, pred)
    print(agree.to_string(), flush=True)

    # Onboarding cards from the pool, grouped by the shop labels (the app would pick them).
    rng = np.random.default_rng(seed)
    pg = sub["group"].values
    pools = [pool[pg[pool] == grp] for grp in ("top", "bottom", "shoes")]
    if any(len(p) == 0 for p in pools):
        raise ValueError("Onboarding pool lacks tops, bottoms or shoes: use fewer wardrobes")
    cards = np.array([[rng.choice(p) for p in pools] + [-1] for _ in range(N_CARDS)])

    print("== B/C. Rule leaks and taste", flush=True)
    personas = PERSONAS + random_personas(sub, n_random_users, seed)
    ev = evaluate(sub, x, pred, wardrobes, cards, scorer, personas, seed)
    ev = ev.reindex(columns=[*ev.columns.drop("n_outfits", errors="ignore"), "n_outfits",
                             *[c for c in ("taste_pct_before", "taste_pct_after",
                                           "compat_pct_after", f"leak_top{SHOW}")
                               if c not in ev]])
    ev = ev.assign(kind=np.where(ev["persona"].str.startswith("random"), "random", "named"))
    metrics = ["n_outfits", "taste_pct_before", "taste_pct_after", "compat_pct_after",
               f"leak_top{SHOW}"]
    by_scenario = ev.groupby("scenario", sort=False)[metrics].mean().round(3)
    by_scenario["share_no_outfit"] = (ev.assign(e=ev["n_outfits"] == 0)
                                      .groupby("scenario", sort=False)["e"].mean().round(3))
    by_kind = ev.groupby("kind")[metrics[1:4]].mean().round(3)

    print("== D. Lookbooks", flush=True)
    files = make_lookbooks(sub, x, pred, wardrobes[0], cards, scorer, out, seed)

    owner = np.full(len(sub), -1)
    for w, idx in enumerate(wardrobes):
        owner[idx] = w
    sub.assign(pred_category=pred["category"].values, pred_group=pred["group"].values,
               pred_color=pred["color"].values, pred_style=pred["style"].values,
               wardrobe=owner).to_csv(out / "catalog_items.csv", index=False)
    ev.to_csv(out / "runs.csv", index=False)
    agree.to_csv(out / "attributes.csv")
    by_scenario.to_csv(out / "by_scenario.csv")
    by_kind.to_csv(out / "taste.csv")
    meta = {"exp004_dir": str(exp004_dir), "fpi_root": str(fpi_root), "model": model_key,
            "catalog_items": len(cat), "n_wardrobes": len(wardrobes),
            "catalog_groups": cat["group"].value_counts().to_dict(),
            "wardrobe_groups": sub.iloc[wardrobes[0]]["group"].value_counts().to_dict(),
            "mean_wardrobe_size": round(float(np.mean([len(w) for w in wardrobes])), 1),
            "onboarding_cards": N_CARDS, "likes": N_LIKE, "n_personas": len(personas),
            "excluded_head_training_items": len(set(map(str, exclude_ids))),
            "lookbooks": files, "seed": seed, "seconds": round(time.perf_counter() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str))
    (out / "summary.md").write_text(summary_markdown(meta, agree, by_scenario, by_kind))
    return {"attributes": agree, "by_scenario": by_scenario, "taste": by_kind, "files": files}


def summary_markdown(meta, agree, by_scenario, by_kind) -> str:
    return "\n".join([
        "# EXP-006 results: Outfit engine v0 on sample men's wardrobes (real product photos)", "",
        (f"{meta['n_wardrobes']} wardrobes of about {meta['mean_wardrobe_size']:g} men's items from Fashion "
         "Product Images, never seen as outfits. Compatibility model: pair-lr trained on Polyvore "
         "(EXP-004). The engine sees only the photos."), "",
        "## A. Predicted labels vs shop labels (new photos)", "", agree.to_markdown(), "",
        "## B/C. Per situation", "", by_scenario.to_markdown(), "",
        (f"`leak_top{SHOW}`: share of the top {SHOW} outfits that still break the situation's "
         "rule by the shop labels (the filter used predicted labels). `taste_pct_before/after`: "
         "where the top 10 sit for the user's hidden taste (0.5 = average, 1 = best) without / "
         "with the 20-card onboarding. `compat_pct_after`: same for compatibility."), "",
        "## C. Taste by user type", "", by_kind.to_markdown(), "",
        "## D. Lookbooks", "", *[f"- {f}" for f in meta["lookbooks"]], "",
        "## Run details", "", "```", json.dumps(meta, indent=1, ensure_ascii=False, default=str),
        "```", ""])
