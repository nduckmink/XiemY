"""EXP-007: safer situation filters, more varied top 3, and "what is missing" notes.

Follows EXP-006, where the filters let 15-26% rule-breaking outfits through in "hot office" and
"formal dinner" (sporty items predicted casual). Three changes, all general:

1. Filter on doubt: drop an item when the banned labels together reach probability >= t,
   instead of only when the single most likely label is banned. One t for every rule.
2. Dress-code table v1 (engine.SCENARIOS), written from general menswear dress codes.
3. Top 3 must differ pairwise in at least 2 items. When nothing fits, say which group is
   missing and which categories would do (a shopping suggestion).

Against overfitting:
- t is chosen on a separate tuning set (catalog items in no wardrobe and not in the onboarding
  pool), by a rule fixed in advance: the least strict t whose share of truly banned items that
  get through is <= MAX_MISS. It is then locked for the evaluation.
- Evaluation wardrobes are new: the EXP-006 wardrobe items are left out of the catalog.
- The same t is also checked on Polyvore wardrobes (EXP-005 style), a different image source.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from xiemy.experiments.exp003 import PERSONAS, random_personas, true_utility
from xiemy.experiments.exp004 import build_variants
from xiemy.experiments.exp005 import (
    _percentile,
    eligible_outfits,
    load_exp004,
    make_wardrobes,
    train_compat,
)
from xiemy.experiments.exp006 import (
    N_CARDS,
    SHOW,
    TOP_K,
    _spread_pick,
    attribute_agreement,
    breaks_rule,
    embed_catalog,
    engine_group,
    load_catalog,
    lookbook_image,
    onboarding,
    sample_wardrobes,
    wardrobe_image,
)
from xiemy.outfit.engine import (
    SCENARIOS,
    attribute_probs,
    diverse_top,
    generate_outfits,
    missing_groups,
    outfit_compat,
    outfit_mean,
    pair_matrix,
    predict_attributes,
    rank_outfits,
    shopping_hint,
)

THRESHOLDS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)
MAX_MISS = 0.05  # fixed before any run: at most 5% of truly banned items may pass the filter
SLOTS = ["top", "bottom", "shoes", "outerwear"]

# Polyvore category names (Kaggle copy) that map cleanly onto taxonomy v0; others are unknown.
POLYVORE_CATEGORY = {
    "jeans": "jeans", "male jeans": "jeans",
    "sandals": "sandals", "flip-flops": "sandals", "slippers": "sandals",
    "shorts": "shorts", "male knee-length shorts": "shorts", "male sports shorts": "shorts",
    "male swim shorts": "shorts",
    "sneakers": "sneakers", "male sneakers": "sneakers",
    "tshirt": "t-shirt", "male T-shirt": "t-shirt",
    "blazer": "blazer", "male formal jacket": "blazer",
    "hoodie": "sweatshirt",
    "sweater": "sweater", "turtleneck sweater": "sweater", "male sweater": "sweater",
    "cardigan": "sweater",
    "boots": "boots", "flat boots": "boots",
    "male loafers": "loafers", "male polos": "polo",
    "male shirt": "shirt", "long-sleeve shirt": "shirt",
    "pant": "trousers", "pants": "trousers", "male pants": "trousers",
    "coat": "coat", "parka": "coat",
    "jacket/coat": "jacket", "male jacket": "jacket", "track jacket": "jacket",
}


def scenarios_with_rules():
    return [sc for sc in SCENARIOS if sc.exclude_category or sc.exclude_style]


def tune_threshold(truth: pd.DataFrame, pred: pd.DataFrame, probs: dict,
                   thresholds=THRESHOLDS, max_miss: float = MAX_MISS):
    """Item-level filter quality per threshold on the tuning set, and the chosen threshold.

    miss = share of items banned by the shop labels that the filter lets through;
    overcut = share of allowed items the filter removes anyway.
    """
    rows = []
    for t in (None, *thresholds):
        banned_n = passed_n = ok_n = cut_n = 0
        for sc in scenarios_with_rules():
            banned = truth["category"].isin(sc.exclude_category).values.copy()
            if sc.exclude_style:
                banned |= truth["style"].isin(sc.exclude_style).values
            allowed = sc.item_allowed(pred, probs if t else None, t)
            banned_n += banned.sum()
            passed_n += (allowed & banned).sum()
            ok_n += (~banned).sum()
            cut_n += (~allowed & ~banned).sum()
        rows.append({"threshold": "argmax" if t is None else t,
                     "miss": round(passed_n / max(banned_n, 1), 4),
                     "overcut": round(cut_n / max(ok_n, 1), 4)})
    table = pd.DataFrame(rows)
    num = table[table["threshold"] != "argmax"]
    good = num[num["miss"] <= max_miss]
    chosen = float(good["threshold"].max()) if len(good) else float(num["threshold"].min())
    return chosen, table


def _shared_items(top: pd.DataFrame) -> float:
    """Mean number of identical slots between pairs of outfits in a top list."""
    o = top[SLOTS].values
    pairs = [(o[i] == o[j]).sum() for i in range(len(o)) for j in range(i + 1, len(o))]
    return float(np.mean(pairs)) if pairs else np.nan


def evaluate(cat, x, pred, probs, wardrobes, cards, scorer, personas, threshold,
             seed: int = 42) -> pd.DataFrame:
    """Per user x wardrobe x situation, for the old filter (argmax) and the new one."""
    rng = np.random.default_rng(seed)
    pgroup = pred["group"].values
    methods = {"argmax": None, "threshold": threshold}
    rows = []
    for persona in personas:
        u = true_utility(cat, persona, 0.0, rng)
        tv, _ = onboarding(cards, u, x, rng)
        for w, idx in enumerate(wardrobes):
            g, a = pgroup[idx], pred.iloc[idx].reset_index(drop=True)
            p = {k: v.iloc[idx].reset_index(drop=True) for k, v in probs.items()}
            pm = pair_matrix(scorer, x[idx], g)
            truth = cat.iloc[idx].reset_index(drop=True)
            for sc in SCENARIOS:
                for method, t in methods.items():
                    r = rank_outfits(x[idx], g, a, scorer, taste=tv, scenario=sc, pm=pm,
                                     probs=p if t else None, threshold=t)
                    row = {"persona": persona.name, "wardrobe": w, "scenario": sc.key,
                           "method": method, "n_outfits": len(r)}
                    if len(r):
                        outs = r[SLOTS].values
                        top = np.arange(min(TOP_K, len(r)))
                        div = diverse_top(r, SHOW)
                        row.update({
                            "taste_pct": round(_percentile(outfit_mean(outs, u[idx]), top), 4),
                            "compat_pct": round(_percentile(r["compat"].values, top), 4),
                            f"leak_top{SHOW}": float(np.mean([breaks_rule(o, sc, truth)
                                                              for o in div[SLOTS].values])),
                            "shared_items_plain": _shared_items(r.head(SHOW)),
                            "shared_items_diverse": _shared_items(div),
                        })
                    rows.append(row)
    return pd.DataFrame(rows)


def missing_table(pred, probs, wardrobes, threshold) -> pd.DataFrame:
    """For each situation: share of wardrobes with no outfit, and which group is missing."""
    rows = []
    for sc in SCENARIOS:
        for w, idx in enumerate(wardrobes):
            g = pred["group"].values[idx]
            p = {k: v.iloc[idx].reset_index(drop=True) for k, v in probs.items()}
            allowed = sc.item_allowed(pred.iloc[idx].reset_index(drop=True), p, threshold)
            miss = missing_groups(g, allowed, sc)
            rows.append({"scenario": sc.key, "wardrobe": w, "missing": ",".join(miss),
                         "hint": shopping_hint(miss, sc)})
    df = pd.DataFrame(rows)
    out = []
    for key, d in df.groupby("scenario", sort=False):
        groups = pd.Series([m for s in d["missing"] if s for m in s.split(",")])
        out.append({"scenario": key, "share_no_outfit": round(float((d["missing"] != "").mean()), 3),
                    **{f"missing_{grp}": round(float((groups == grp).sum() / len(d)), 3)
                       for grp in SLOTS},
                    "example_hint": next((h for h in d["hint"] if h), "")})
    return pd.DataFrame(out).set_index("scenario")


def polyvore_check(exp004_dir, heads, scorer, threshold, n_wardrobes: int = 100,
                   seed: int = 42) -> pd.DataFrame:
    """Same filters on Polyvore wardrobes (other image source): leaks by mapped category names,
    compatibility of what is left, and wardrobes left with nothing."""
    items, x, _ = load_exp004(exp004_dir, heads)
    img = np.load(Path(exp004_dir) / "emb_image.npy")
    keep_rows = _polyvore_rows(exp004_dir, heads)
    img = img[keep_rows]
    pred = predict_attributes(img, heads)
    probs = attribute_probs(img, heads)
    truth_cat = items["category"].map(POLYVORE_CATEGORY)
    wardrobes = make_wardrobes(items, n_wardrobes, 10, seed)
    rows = []
    for w, idx in enumerate(wardrobes):
        g = items["group"].values[idx]
        a = pred.iloc[idx].reset_index(drop=True)
        p = {k: v.iloc[idx].reset_index(drop=True) for k, v in probs.items()}
        pm = pair_matrix(scorer, x[idx], g)
        everything = generate_outfits(g, outerwear="optional")
        all_compat = outfit_compat(everything, pm) if len(everything) else np.zeros(0)
        tc = truth_cat.values[idx]
        for sc in scenarios_with_rules():
            for method, t in (("argmax", None), ("threshold", threshold)):
                r = rank_outfits(x[idx], g, a, scorer, scenario=sc, pm=pm,
                                 probs=p if t else None, threshold=t)
                row = {"wardrobe": w, "scenario": sc.key, "method": method,
                       "n_outfits": len(r), "empty": len(r) == 0}
                if len(r) and len(all_compat):
                    div = diverse_top(r, SHOW)
                    bad = [any(tc[i] in sc.exclude_category for i in o if i >= 0)
                           for o in div[SLOTS].values]
                    top_c = r["compat"].head(TOP_K).values
                    row.update({f"leak_top{SHOW}_known": float(np.mean(bad)),
                                "compat_pct_of_all": round(float(
                                    (all_compat[None, :] <= top_c[:, None]).mean()), 4)})
                rows.append(row)
    return pd.DataFrame(rows)


def _polyvore_rows(exp004_dir, heads) -> np.ndarray:
    """Rows of emb_image.npy kept by load_exp004 (it drops outfits that are too small)."""
    from xiemy.data.polyvore import drop_small_outfits, relabel_menswear

    items = relabel_menswear(pd.read_csv(Path(exp004_dir) / "items.csv", dtype={"set_id": str}))
    items = items.assign(_row=np.arange(len(items)))
    return drop_small_outfits(items)["_row"].values


def make_lookbooks(cat, x, pred, probs, wardrobe, cards, scorer, threshold, out: Path,
                   seed: int = 42) -> list[str]:
    rng = np.random.default_rng(seed)
    paths = cat["image_path"].values
    g = pred["group"].values[wardrobe]
    a = pred.iloc[wardrobe].reset_index(drop=True)
    p = {k: v.iloc[wardrobe].reset_index(drop=True) for k, v in probs.items()}
    pm = pair_matrix(scorer, x[wardrobe], g)
    wardrobe_image(paths[wardrobe], list(a["category"]), out / "wardrobe.png",
                   f"Tủ đồ mẫu: {len(wardrobe)} món (chữ dưới ảnh = loại đồ máy tự đoán)")
    files = ["wardrobe.png"]
    for persona in PERSONAS[:3]:
        u = true_utility(cat, persona, 0.0, rng)
        tv, liked = onboarding(cards, u, x, rng)
        blocks = [(f"Đã thích khi onboarding ({SHOW} trong 5 bộ)",
                   [list(paths[[i for i in c if i >= 0]]) for c in liked[:SHOW]])]
        for sc in SCENARIOS:
            r = rank_outfits(x[wardrobe], g, a, scorer, taste=tv, scenario=sc, pm=pm,
                             probs=p, threshold=threshold)
            div = diverse_top(r, SHOW)
            outs = [[wardrobe[int(row[c])] for c in ("outerwear", "top", "bottom", "shoes")
                     if row[c] >= 0] for _, row in div.iterrows()]
            note = ""
            if not outs:
                allowed = sc.item_allowed(a, p, threshold)
                note = "Gợi ý mua: " + shopping_hint(missing_groups(g, allowed, sc), sc)
            blocks.append((sc.label, [list(paths[o]) for o in outs], note))
        name = f"lookbook_{persona.name}.png"
        lookbook_image(blocks, out / name, f"Gu: {persona.description}")
        files.append(name)
    return files


def prepare_fpi(fpi_root, heads, out: Path, encoder, exclude_ids=(), avoid_ids=(),
                n_wardrobes: int = 20, pool_size: int = 200, n_tune: int = 2000,
                batch_size: int = 32, seed: int = 42) -> dict:
    """Catalog, new wardrobes, onboarding pool and tuning set, embedded and labelled."""
    print("== Men's catalog, without the EXP-006 wardrobes", flush=True)
    cat = load_catalog(fpi_root, {*map(str, exclude_ids), *map(str, avoid_ids)})
    print(f"  {len(cat)} items: {cat['group'].value_counts().to_dict()}", flush=True)
    wardrobes, pool = sample_wardrobes(cat, n_wardrobes, pool_size, seed)
    used = set(np.concatenate([*wardrobes, pool]).tolist())
    free = cat.drop(index=list(used))
    rng = np.random.default_rng(seed + 1)
    tune = []
    for grp in SLOTS:
        tune += _spread_pick(free[free["group"] == grp], n_tune // len(SLOTS), rng)
    tune = np.array(tune)
    print(f"  tuning set: {len(tune)} items", flush=True)

    rows = np.concatenate([*wardrobes, pool, tune])
    keep, img = embed_catalog(cat, rows, encoder, out, batch_size)
    sub_rows = rows[keep]
    remap = {int(r): k for k, r in enumerate(sub_rows)}
    pred = predict_attributes(img, heads)
    pred["group"] = pred["category"].map(engine_group)
    return {
        "cat": cat, "sub": cat.iloc[sub_rows].reset_index(drop=True), "img": img,
        "wardrobes": [np.array([remap[int(i)] for i in w if int(i) in remap]) for w in wardrobes],
        "pool": np.array([remap[int(i)] for i in pool if int(i) in remap]),
        "tune": np.array([remap[int(i)] for i in tune if int(i) in remap]),
        "x": build_variants(img, None, heads)["hybrid"], "pred": pred,
        "probs": attribute_probs(img, heads),
    }


def onboarding_cards(sub: pd.DataFrame, pool: np.ndarray, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pg = sub["group"].values
    pools = [pool[pg[pool] == grp] for grp in ("top", "bottom", "shoes")]
    return np.array([[rng.choice(p) for p in pools] + [-1] for _ in range(N_CARDS)])


def run(exp004_dir, fpi_root, heads: dict, out_dir, encoder_factory,
        model_key: str = "fashion-clip", device: str = "auto", exclude_ids=(), avoid_ids=(),
        n_wardrobes: int = 20, pool_size: int = 200, n_tune: int = 2000,
        n_random_users: int = 10, batch_size: int = 32, seed: int = 42,
        polyvore_wardrobes: int = 100) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print("== Compatibility model from EXP-004 (Polyvore)", flush=True)
    items, xp, _ = load_exp004(exp004_dir, heads)
    scorer = train_compat(items, xp, seed)

    encoder = encoder_factory(model_key, device)
    d = prepare_fpi(fpi_root, heads, out, encoder, exclude_ids, avoid_ids, n_wardrobes,
                    pool_size, n_tune, batch_size, seed)
    sub, wardrobes, pool, tune = d["sub"], d["wardrobes"], d["pool"], d["tune"]
    x, pred, probs = d["x"], d["pred"], d["probs"]

    print("== 1. Choose the threshold on the tuning set only", flush=True)
    tp = {k: v.iloc[tune].reset_index(drop=True) for k, v in probs.items()}
    threshold, tuning = tune_threshold(sub.iloc[tune].reset_index(drop=True),
                                       pred.iloc[tune].reset_index(drop=True), tp)
    print(tuning.to_string(index=False), f"\n  chosen threshold: {threshold}", flush=True)

    print("== 2. Evaluate on the new wardrobes (threshold locked)", flush=True)
    w_idx = np.concatenate(wardrobes)
    agree = attribute_agreement(sub.iloc[w_idx].reset_index(drop=True),
                                pred.iloc[w_idx].reset_index(drop=True))
    cards = onboarding_cards(sub, pool, seed)
    personas = PERSONAS + random_personas(sub, n_random_users, seed)
    ev = evaluate(sub, x, pred, probs, wardrobes, cards, scorer, personas, threshold, seed)
    for c in ("taste_pct", "compat_pct", f"leak_top{SHOW}", "shared_items_plain",
              "shared_items_diverse"):
        if c not in ev:
            ev[c] = np.nan
    metrics = ["n_outfits", "taste_pct", "compat_pct", f"leak_top{SHOW}",
               "shared_items_plain", "shared_items_diverse"]
    by = ev.groupby(["scenario", "method"], sort=False)[metrics].mean().round(3)
    by["share_no_outfit"] = (ev.assign(e=ev["n_outfits"] == 0)
                             .groupby(["scenario", "method"], sort=False)["e"].mean().round(3))
    missing = missing_table(pred, probs, wardrobes, threshold)

    print("== 3. Same filters on Polyvore wardrobes", flush=True)
    pv = polyvore_check(exp004_dir, heads, scorer, threshold, polyvore_wardrobes, seed)
    pv_by = pv.groupby(["scenario", "method"], sort=False)[
        ["n_outfits", "empty", f"leak_top{SHOW}_known", "compat_pct_of_all"]].mean().round(3)

    print("== 4. Lookbooks", flush=True)
    files = make_lookbooks(sub, x, pred, probs, wardrobes[0], cards, scorer, threshold, out, seed)

    tuning.to_csv(out / "tuning.csv", index=False)
    ev.to_csv(out / "runs.csv", index=False)
    by.to_csv(out / "by_scenario.csv")
    missing.to_csv(out / "missing.csv")
    agree.to_csv(out / "attributes.csv")
    pv.to_csv(out / "polyvore_runs.csv", index=False)
    pv_by.to_csv(out / "polyvore.csv")
    meta = {"threshold": threshold, "max_miss": MAX_MISS, "thresholds_tried": THRESHOLDS,
            "tuning_items": len(tune), "n_wardrobes": len(wardrobes),
            "wardrobe_groups": sub.iloc[wardrobes[0]]["group"].value_counts().to_dict(),
            "catalog_groups": d["cat"]["group"].value_counts().to_dict(),
            "avoided_exp006_items": len(set(map(str, avoid_ids))),
            "polyvore_wardrobes": polyvore_wardrobes,
            "polyvore_eligible_outfits": len(eligible_outfits(items)),
            "n_personas": len(personas), "lookbooks": files, "seed": seed,
            "seconds": round(time.perf_counter() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str))
    (out / "summary.md").write_text(summary_markdown(meta, tuning, agree, by, missing, pv_by))
    return {"threshold": threshold, "tuning": tuning, "by_scenario": by, "missing": missing,
            "polyvore": pv_by, "files": files}


def summary_markdown(meta, tuning, agree, by, missing, pv_by) -> str:
    return "\n".join([
        "# EXP-007 results: safer filters, varied top 3, missing-item notes", "",
        (f"Threshold chosen on {meta['tuning_items']} tuning items (rule fixed in advance: least "
         f"strict threshold with miss <= {meta['max_miss']}): **{meta['threshold']}**."), "",
        "## 1. Tuning set: filter quality per threshold", "", tuning.to_markdown(index=False), "",
        ("`miss`: share of items banned by the shop labels that get through. `overcut`: share of "
         "allowed items removed anyway. `argmax` = old filter (EXP-006)."), "",
        "## 2. New wardrobes (EXP-006 wardrobe items left out)", "",
        "Predicted vs shop labels:", "", agree.to_markdown(), "",
        by.to_markdown(), "",
        (f"`leak_top{SHOW}`: share of the (varied) top {SHOW} that break the rule by the shop "
         "labels. `shared_items_plain/diverse`: items two of the top 3 have in common, before / "
         "after the 'differ in at least 2 items' rule."), "",
        "## What is missing when nothing fits (threshold filter)", "", missing.to_markdown(), "",
        "## 3. Polyvore wardrobes (other image source)", "", pv_by.to_markdown(), "",
        (f"`leak_top{SHOW}_known`: rule breaks among items whose Polyvore category maps clearly "
         "onto the taxonomy (style is unknown there). `compat_pct_of_all`: where the filtered top "
         "10 sit among all outfits of the wardrobe for compatibility."), "",
        "## Run details", "", "```", json.dumps(meta, indent=1, ensure_ascii=False, default=str),
        "```", ""])
