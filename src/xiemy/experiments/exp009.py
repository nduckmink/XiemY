"""EXP-009: filter + model, and learning each occasion from swipes.

Minh's choice after EXP-008: keep the EXP-007 filter as a safety layer, let models rank what is
left, and learn "fits this occasion" from the user's own like/dislike swipes per occasion.

The occasion score starts from a sentence (zero-shot, EXP-008) and moves towards outfits the
user liked for that occasion (xiemy.outfit.feedback). Here the swipes come from simulated users
whose hidden taste per occasion is written from the shop's usage labels (e.g. at the gym they
like Sports items and dislike Formal ones). This tests whether the learning works and how many
swipes it needs; it does not prove real users swipe that way.

Compared on the same new wardrobes (EXP-006 tops/bottoms/shoes left out):
- rules only (EXP-007 filter + compatibility)
- rules + zero-shot occasion score (0 swipes)
- rules + occasion score learned from 5 / 10 / 20 swipes
- no rules + occasion score from 20 swipes (can learning replace the filter?)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from xiemy.experiments.exp005 import _percentile, load_exp004, train_compat
from xiemy.experiments.exp006 import SHOW, TOP_K, lookbook_image
from xiemy.experiments.exp007 import SLOTS, _shared_items, prepare_fpi, tune_threshold
from xiemy.experiments.exp008 import (
    OCCASIONS,
    _polyvore_rows,
    find_outfit_titles,
    load_titles,
    safety_scenario,
    train_occasion_models,
    zero_shot_scores,
)
from xiemy.outfit.engine import SCENARIO_BY_KEY, diverse_top, outfit_mean, pair_matrix, rank_outfits
from xiemy.outfit.feedback import context_vector, item_scores

SWIPES = (0, 5, 10, 20)
N_USERS = 5  # simulated users per occasion and swipe count
NOISE = 0.5

# Hidden per-occasion taste of the simulated users, from shop labels (style = usage, season).
# Written before any run; used only to simulate swipes and to score the result.
HIDDEN = {
    "hot-office": {"style": {"formal": 1.0, "sporty": -1.5}, "season": {"summer": 0.5}},
    "cool-weekend": {"style": {"casual": 1.0, "formal": -0.5},
                     "season": {"fall": 1.0, "winter": 1.0, "summer": -1.0}},
    "rain": {"season": {"fall": 0.5, "winter": 0.5, "summer": -0.5}},
    "formal-dinner": {"style": {"formal": 2.0, "sporty": -2.0}},
    "gym": {"style": {"sporty": 2.0, "formal": -2.0}},
}


def hidden_utility(sub: pd.DataFrame, key: str) -> np.ndarray:
    u = np.zeros(len(sub))
    for col, w in HIDDEN[key].items():
        if col in sub:
            u += sub[col].map(lambda v, w=w: w.get(v, 0.0) if isinstance(v, str) else 0.0).values
    return u


def simulate_swipes(cards: np.ndarray, u: np.ndarray, n: int, rng):
    """Show n outfits; the user likes the better half by their hidden taste (with noise)."""
    shown = cards[rng.choice(len(cards), size=min(n, len(cards)), replace=False)]
    cu = outfit_mean(shown, u) + rng.normal(0, NOISE, len(shown))
    liked = cu >= np.median(cu)
    items = lambda s: np.array([i for o in s for i in o if i >= 0], int)
    return items(shown[liked]), items(shown[~liked])


def make_cards(sub, pool, o, rng, n: int = 200) -> np.ndarray:
    g = sub["group"].values
    groups = ["top", "bottom", "shoes"] + (["outerwear"] if o.outerwear == "required" else [])
    pools = {grp: pool[g[pool] == grp] for grp in groups}
    pools = {k: v for k, v in pools.items() if len(v)}
    cards = []
    for _ in range(n):
        row = [rng.choice(pools[k]) if k in pools else -1 for k in ("top", "bottom", "shoes")]
        row.append(rng.choice(pools["outerwear"]) if "outerwear" in pools else -1)
        cards.append(row)
    return np.array(cards)


def evaluate(sub, x, img, pred, probs, wardrobes, pool, scorer, priors, threshold,
             seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g_all = pred["group"].values
    prep = []  # per wardrobe: groups, attributes, probabilities, pair matrix (computed once)
    for idx in wardrobes:
        g = g_all[idx]
        prep.append((g, pred.iloc[idx].reset_index(drop=True),
                     {kk: vv.iloc[idx].reset_index(drop=True) for kk, vv in probs.items()},
                     pair_matrix(scorer, x[idx], g)))
    rows = []
    for k, o in enumerate(OCCASIONS):
        u = hidden_utility(sub, o.key)
        cards = make_cards(sub, pool, o, rng)
        settings = [("rules only", None, True)]
        for n in SWIPES:
            for user in range(N_USERS):
                if n == 0 and user > 0:
                    continue
                lk, dk = simulate_swipes(cards, u, n, rng) if n else (np.zeros(0, int),) * 2
                v = context_vector(priors[k], img[lk], img[dk], n)
                settings.append((f"rules + {n} swipes", item_scores(img, v), True))
                if n == max(SWIPES):
                    settings.append((f"no rules + {n} swipes", item_scores(img, v), False))
        for name, occ, use_rules in settings:
            for w, idx in enumerate(wardrobes):
                g, a, p, pm = prep[w]
                sc = SCENARIO_BY_KEY[o.key] if use_rules else safety_scenario(o)
                r = rank_outfits(x[idx], g, a, scorer, scenario=sc, pm=pm,
                                 probs=p if use_rules else None,
                                 threshold=threshold if use_rules else None,
                                 occasion=None if occ is None else occ[idx])
                row = {"occasion": o.key, "method": name, "wardrobe": w, "n_outfits": len(r)}
                if len(r):
                    div = diverse_top(r, SHOW)
                    top_items = [i for oo in div[SLOTS].values for i in oo if i >= 0]
                    styles = sub["style"].values[idx][top_items]
                    top = np.arange(min(TOP_K, len(r)))
                    row.update({
                        "hidden_taste_pct": round(_percentile(outfit_mean(r[SLOTS].values,
                                                                          u[idx]), top), 4),
                        "shop_sports_share": float(np.mean(styles == "sporty")),
                        "shop_formal_share": float(np.mean(styles == "formal")),
                        "compat_pct": round(_percentile(r["compat"].values, top), 4),
                        "shared_items": _shared_items(div),
                    })
                rows.append(row)
    return pd.DataFrame(rows)


def lookbook(sub, x, img, pred, probs, wardrobe, pool, scorer, priors, threshold, out: Path,
             seed: int = 42) -> str:
    """The same wardrobe per occasion: zero-shot vs after 20 simulated swipes (with rules)."""
    rng = np.random.default_rng(seed)
    paths = sub["image_path"].values
    g = pred["group"].values[wardrobe]
    a = pred.iloc[wardrobe].reset_index(drop=True)
    p = {kk: vv.iloc[wardrobe].reset_index(drop=True) for kk, vv in probs.items()}
    pm = pair_matrix(scorer, x[wardrobe], g)
    blocks = []
    for k, o in enumerate(OCCASIONS):
        u = hidden_utility(sub, o.key)
        cards = make_cards(sub, pool, o, rng)
        lk, dk = simulate_swipes(cards, u, max(SWIPES), rng)
        for label, v in (("0 lượt quẹt", context_vector(priors[k], img[:0], img[:0])),
                         (f"{max(SWIPES)} lượt quẹt", context_vector(priors[k], img[lk], img[dk],
                                                                 max(SWIPES)))):
            r = rank_outfits(x[wardrobe], g, a, scorer, scenario=SCENARIO_BY_KEY[o.key], pm=pm,
                             probs=p, threshold=threshold, occasion=item_scores(img[wardrobe], v))
            div = diverse_top(r, SHOW)
            outs = [[wardrobe[int(row[c])] for c in ("outerwear", "top", "bottom", "shoes")
                     if row[c] >= 0] for _, row in div.iterrows()]
            blocks.append((f"{o.label}: {label}", [list(paths[oo]) for oo in outs]))
    lookbook_image(blocks, out / "lookbook_swipes.png",
                   "Cùng tủ đồ: trước và sau khi người dùng quẹt theo từng dịp (có lớp lọc)")
    return "lookbook_swipes.png"


def run(exp004_dir, fpi_root, heads: dict, out_dir, encoder_factory,
        model_key: str = "fashion-clip", device: str = "auto", exclude_ids=(), avoid_ids=(),
        n_wardrobes: int = 20, pool_size: int = 200, n_tune: int = 2000, batch_size: int = 32,
        seed: int = 42, titles_path=None) -> dict:
    """titles_path (EXP-011): also start from occasion directions learned from Polyvore outfit
    titles (EXP-010) instead of the sentence, for the occasions that have a learned model."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    items, xp, _ = load_exp004(exp004_dir, heads)
    scorer = train_compat(items, xp, seed)
    encoder = encoder_factory(model_key, device)
    d = prepare_fpi(fpi_root, heads, out, encoder, exclude_ids, avoid_ids, n_wardrobes,
                    pool_size, n_tune, batch_size, seed)
    sub, wardrobes, pool, tune = d["sub"], d["wardrobes"], d["pool"], d["tune"]
    x, pred, probs, img = d["x"], d["pred"], d["probs"], d["img"]
    priors = np.asarray(encoder.encode_texts([o.prompt for o in OCCASIONS]), np.float32)
    # Swipe cards come from the pool plus the tuning items: never from the wardrobes.
    swipe_pool = np.concatenate([pool, tune])

    tp = {kk: v.iloc[tune].reset_index(drop=True) for kk, v in probs.items()}
    threshold, _ = tune_threshold(sub.iloc[tune].reset_index(drop=True),
                                  pred.iloc[tune].reset_index(drop=True), tp)
    print(f"EXP-007 threshold: {threshold}", flush=True)

    ev = evaluate(sub, x, img, pred, probs, wardrobes, swipe_pool, scorer, priors, threshold,
                  seed)
    learned_keys = []
    tpath = find_outfit_titles(titles_path) if titles_path else None
    if tpath is not None:
        pv_img = np.load(Path(exp004_dir) / "emb_image.npy")[_polyvore_rows(exp004_dir, heads)]
        models, _ = train_occasion_models(items, pv_img, load_titles(tpath), seed)
        learned = priors.copy()
        for k, o in enumerate(OCCASIONS):
            if o.key in models:  # the model's direction in photo space is the starting point
                learned[k] = models[o.key].coef_[0]
                learned_keys.append(o.key)
        print(f"Learned starting points for: {learned_keys}", flush=True)
        ev2 = evaluate(sub, x, img, pred, probs, wardrobes, swipe_pool, scorer, learned,
                       threshold, seed)
        ev2 = ev2[ev2["method"] != "rules only"].copy()
        ev2["method"] = ev2["method"].str.replace("swipes", "swipes (learned start)")
        ev2 = ev2[ev2["occasion"].isin(learned_keys)]
        ev = pd.concat([ev, ev2], ignore_index=True)
    metrics = ["n_outfits", "hidden_taste_pct", "shop_sports_share", "shop_formal_share",
               "compat_pct", "shared_items"]
    for c in metrics:
        if c not in ev:
            ev[c] = np.nan
    by = ev.groupby(["occasion", "method"], sort=False)[metrics].mean().round(3)
    overall = ev.groupby("method", sort=False)[metrics].mean().round(3)
    files = [lookbook(sub, x, img, pred, probs, wardrobes[0], swipe_pool, scorer, priors,
                      threshold, out, seed)]

    ev.to_csv(out / "runs.csv", index=False)
    by.to_csv(out / "by_occasion.csv")
    overall.to_csv(out / "overall.csv")
    zs_check = zero_shot_scores(img[:1], priors).shape  # sanity: one score per occasion
    meta = {"threshold_exp007": threshold, "swipes": SWIPES, "simulated_users": N_USERS,
            "noise": NOISE, "hidden_taste": HIDDEN, "n_wardrobes": len(wardrobes),
            "swipe_pool_items": len(swipe_pool), "occasions": len(OCCASIONS),
            "zero_shot_shape": zs_check, "lookbooks": files, "seed": seed,
            "titles": str(tpath), "learned_start": learned_keys,
            "seconds": round(time.perf_counter() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str))
    (out / "summary.md").write_text("\n".join([
        "# EXP-009 results: filter + model, occasion learned from swipes", "",
        "## All occasions", "", overall.to_markdown(), "",
        "## Per occasion", "", by.to_markdown(), "",
        ("`hidden_taste_pct`: where the top 10 sit for the simulated users' hidden taste for the "
         "occasion (0.5 = average, 1 = best). The hidden taste is written from shop labels, so "
         "the Sports / Formal shares are not independent of it here. `no rules`: weather "
         "safety only."), "",
        "## Run details", "", "```", json.dumps(meta, indent=1, ensure_ascii=False,
                                                default=str), "```", ""]))
    return {"overall": overall, "by_occasion": by, "files": files}
