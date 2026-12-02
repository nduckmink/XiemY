"""EXP-008: a model scores "fits the occasion" instead of a hand-written rule table.

Minh's concern with EXP-007: a rule table must be written case by case and does not scale.
Here the occasion is a model score, added to the ranking like taste:

    score = z(compatibility) + z(taste) + z(occasion)

Only weather safety rules stay as filters (outerwear required when cool or raining, none when
hot or at the gym). Two occasion models:

- zero-shot: FashionCLIP similarity between the item photo and one sentence describing the
  occasion ("a men's outfit for the office on a hot summer day"). A new occasion = a new sentence.
- learned: per occasion, a small logistic regression on the photo embedding, trained on
  Polyvore outfits whose user-given title mentions the occasion ("office look", "gym day").
  Only if the outfit titles are available; otherwise zero-shot is used.

"Nothing fits" is decided by the score too: an item fits an occasion if it is in the top 30% of
the reference catalog for that occasion (fixed in advance). If a needed group has no fitting
item, the wardrobe lacks it, and the categories that score best for the occasion in the
catalog are suggested (data-driven, no list per occasion).

Compared, on the same new wardrobes, with the EXP-007 rule table + threshold filter. The checks
use the shop's own usage labels (Casual / Formal / Sports), which no method saw.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from xiemy.experiments.exp003 import PERSONAS, random_personas, true_utility
from xiemy.experiments.exp004 import _auc
from xiemy.experiments.exp005 import _percentile, load_exp004, train_compat
from xiemy.experiments.exp006 import SHOW, TOP_K, breaks_rule, lookbook_image, onboarding
from xiemy.experiments.exp007 import (
    SLOTS,
    _polyvore_rows,
    _shared_items,
    onboarding_cards,
    prepare_fpi,
    tune_threshold,
)
from xiemy.outfit.engine import (
    OUTFIT_GROUPS,
    SCENARIO_BY_KEY,
    Scenario,
    diverse_top,
    outfit_mean,
    pair_matrix,
    rank_outfits,
)

FIT_PCT = 0.7  # an item "fits" an occasion if it is in the top 30% of the reference catalog
MIN_POS_OUTFITS = 30  # train a learned occasion model only with at least this many outfits


@dataclass(frozen=True)
class Occasion:
    key: str
    label: str
    prompt: str
    title_words: str  # regex on Polyvore outfit titles (weak labels for the learned model)
    outerwear: str = "optional"  # weather safety rule


OCCASIONS = [
    Occasion("hot-office", "Nóng trên 30°C, đi làm",
             "a photo of a men's outfit for the office on a hot summer day",
             r"\b(work|office|business|workwear|meeting|interview|9 ?to ?5)\b", "forbidden"),
    Occasion("cool-weekend", "Trời mát 15 đến 20°C, đi chơi cuối tuần",
             "a photo of a casual men's outfit for a cool autumn weekend",
             r"\b(weekend|fall|autumn|cozy|brunch|saturday|sunday)\b", "required"),
    Occasion("rain", "Trời mưa", "a photo of a men's outfit for a rainy day",
             r"\b(rain|rainy|storm|drizzle)\b", "required"),
    Occasion("formal-dinner", "Tiệc tối trang trọng",
             "a photo of a formal men's outfit for an elegant evening dinner party",
             r"\b(formal|dinner|wedding|gala|cocktail|date night|black tie|evening)\b"),
    Occasion("gym", "Đi tập thể thao", "a photo of a men's sportswear outfit for the gym",
             r"\b(gym|workout|sport|sporty|athletic|running|fitness|yoga|training|athleisure)\b",
             "forbidden"),
]
OCCASION_BY_KEY = {o.key: o for o in OCCASIONS}


@dataclass(frozen=True)
class Need:
    """What the user wants to achieve, on top of the occasion (investor's "Nhu cau")."""

    key: str
    label: str
    prompt: str
    expect: str  # written before any run: which shop label share should rise (proxy check)


NEEDS = [
    Need("boss", "muốn ra dáng sếp", "a photo of a sharp, authoritative men's outfit of a boss",
         "formal share up"),
    Need("youthful", "muốn trông trẻ trung", "a photo of a youthful, trendy men's outfit",
         "formal share down"),
    Need("comfortable", "muốn thoải mái", "a photo of a relaxed, comfortable men's outfit",
         "formal share down, casual or sports share up"),
    Need("impressive", "muốn gây ấn tượng, lịch lãm",
         "a photo of an elegant, impressive men's outfit", "formal share up"),
    Need("simple", "muốn đơn giản, kín đáo", "a photo of a simple, understated men's outfit",
         "neutral colour share up"),
]
NEUTRAL = {"black", "white", "grey", "navy", "beige"}


def safety_scenario(o: Occasion) -> Scenario:
    """Weather safety only: no item rules, just whether outerwear is needed."""
    return Scenario(o.key, o.label, outerwear=o.outerwear)


def _l2(x):
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def zero_shot_scores(img: np.ndarray, text_emb: np.ndarray) -> np.ndarray:
    """Cosine similarity of every item photo with every occasion sentence (items x occasions)."""
    return _l2(img) @ _l2(text_emb).T


# ---------------------------------------------------------------------------------------------
# Learned occasion model from Polyvore outfit titles
# ---------------------------------------------------------------------------------------------


def find_outfit_titles(root) -> Path | None:
    """polyvore_outfit_titles.json anywhere under root (Polyvore Outfits release)."""
    root = Path(root) if root else None
    if root is None or not root.exists():
        return None
    if root.is_file():
        return root
    hits = sorted(root.rglob("*outfit_titles*.json"), key=lambda p: len(p.parts))
    return hits[0] if hits else None


def load_titles(path) -> dict[str, str]:
    """set_id -> outfit title (the release stores {set_id: {"title": ..., "url_name": ...}})."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for sid, v in raw.items():
        if isinstance(v, dict):
            t = v.get("title") or v.get("url_name") or ""
        else:
            t = str(v)
        out[str(sid)] = str(t).replace("-", " ").strip()
    return out


def title_labels(set_ids, titles: dict[str, str]) -> pd.DataFrame:
    """Per outfit: has a title, and which occasions its title mentions."""
    rows = []
    for sid in set_ids:
        t = titles.get(str(sid), "")
        row = {"set_id": str(sid), "titled": bool(t)}
        for o in OCCASIONS:
            row[o.key] = bool(t) and re.search(o.title_words, t, re.IGNORECASE) is not None
        rows.append(row)
    return pd.DataFrame(rows)


def train_occasion_models(items: pd.DataFrame, img: np.ndarray, titles: dict[str, str],
                          seed: int = 42):
    """Logistic regression per occasion on Polyvore item photos; outfit-level AUC on held-out
    outfits, next to the zero-shot score for the same outfits."""
    from sklearn.linear_model import LogisticRegression

    lab = title_labels(items["set_id"].unique(), titles).set_index("set_id")
    titled = lab["titled"].reindex(items["set_id"].values).values
    x = _l2(img)
    train = (items["split"] == "train").values
    models, rows = {}, []
    for o in OCCASIONS:
        y = lab[o.key].reindex(items["set_id"].values).values.astype(bool)
        n_pos = items.loc[train & y, "set_id"].nunique()
        row = {"occasion": o.key, "train_outfits_with_word": int(n_pos),
               "titled_outfits": int(lab["titled"].sum())}
        if n_pos >= MIN_POS_OUTFITS:
            m = train & titled
            clf = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced",
                                     random_state=seed).fit(x[m], y[m])
            models[o.key] = clf
        rows.append(row)
    return models, pd.DataFrame(rows).set_index("occasion")


def polyvore_auc(items, img, titles, models, text_emb) -> pd.DataFrame:
    """Held-out outfits: does the outfit's mean item score rank outfits titled with the
    occasion above the other titled outfits?"""
    lab = title_labels(items["set_id"].unique(), titles).set_index("set_id")
    held = (items["split"] != "train").values
    zs = zero_shot_scores(img, text_emb)
    x = _l2(img)
    rows = []
    for k, o in enumerate(OCCASIONS):
        df = items[held].assign(zs=zs[held, k])
        if o.key in models:
            df = df.assign(lr=models[o.key].predict_proba(x[held])[:, 1])
        per = df.groupby("set_id").mean(numeric_only=True)
        y = lab.reindex(per.index)
        ok = y["titled"].values.astype(bool)
        pos = y[o.key].values.astype(bool)[ok]
        row = {"occasion": o.key, "heldout_pos": int(pos.sum()), "heldout_titled": int(ok.sum())}
        if 0 < pos.sum() < len(pos):
            row["auc_zero_shot"] = round(_auc(per["zs"].values[ok], pos), 3)
            if "lr" in per:
                row["auc_learned"] = round(_auc(per["lr"].values[ok], pos), 3)
        rows.append(row)
    return pd.DataFrame(rows).set_index("occasion")


# ---------------------------------------------------------------------------------------------
# Fit flags and shopping suggestions from the scores
# ---------------------------------------------------------------------------------------------


def percentile_vs(ref: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Share of the reference catalog scoring below each value (per occasion column)."""
    out = np.zeros_like(values, dtype=float)
    for k in range(values.shape[1]):
        r = np.sort(ref[:, k])
        out[:, k] = np.searchsorted(r, values[:, k], side="right") / max(len(r), 1)
    return out


def percentile_by_group(ref_scores, ref_groups, scores, groups) -> np.ndarray:
    """Percentile of each item among reference items of the SAME group (shoes vs shoes):
    photos of shoes never look like "an outfit for X" as much as photos of shirts do."""
    out = np.zeros_like(scores, dtype=float)
    for g in np.unique(groups):
        m, rm = groups == g, ref_groups == g
        if rm.any():
            out[m] = percentile_vs(ref_scores[rm], scores[m])
    return out


def best_categories(ref_pct: np.ndarray, ref_pred: pd.DataFrame, k_occ: int, group: str,
                    top: int = 2) -> list[str]:
    """Categories of a group that score best for an occasion in the reference catalog."""
    df = ref_pred.assign(p=ref_pct[:, k_occ])
    df = df[df["group"] == group]
    if df.empty:
        return []
    return list(df.groupby("category")["p"].mean().sort_values(ascending=False).index[:top])


def missing_for(o: Occasion, k: int, groups: np.ndarray, pct: np.ndarray) -> list[str]:
    need = list(OUTFIT_GROUPS) + (["outerwear"] if o.outerwear == "required" else [])
    return [g for g in need if not ((groups == g) & (pct[:, k] >= FIT_PCT)).any()]


def hint(missing, k, ref_pct, ref_pred) -> str:
    names = {"top": "áo", "bottom": "quần", "shoes": "giày", "outerwear": "áo khoác"}
    parts = [f"{names[g]} ({', '.join(best_categories(ref_pct, ref_pred, k, g))})"
             for g in missing]
    return ("Gợi ý mua: " + "; ".join(parts)) if parts else ""


# ---------------------------------------------------------------------------------------------
# Evaluation on the FPI wardrobes
# ---------------------------------------------------------------------------------------------


def evaluate(sub, x, pred, probs, wardrobes, cards, scorer, personas, threshold, methods,
             seed: int = 42) -> pd.DataFrame:
    """methods: {name: items x occasions score array, or None for the EXP-007 rule table}."""
    rng = np.random.default_rng(seed)
    g_all = pred["group"].values
    rows = []
    for persona in personas:
        u = true_utility(sub, persona, 0.0, rng)
        tv, _ = onboarding(cards, u, x, rng)
        for w, idx in enumerate(wardrobes):
            g, a = g_all[idx], pred.iloc[idx].reset_index(drop=True)
            p = {kk: v.iloc[idx].reset_index(drop=True) for kk, v in probs.items()}
            pm = pair_matrix(scorer, x[idx], g)
            truth = sub.iloc[idx].reset_index(drop=True)
            for k, o in enumerate(OCCASIONS):
                for name, scores in methods.items():
                    if scores is None:
                        r = rank_outfits(x[idx], g, a, scorer, taste=tv, pm=pm,
                                         scenario=SCENARIO_BY_KEY[o.key], probs=p,
                                         threshold=threshold)
                    else:
                        r = rank_outfits(x[idx], g, a, scorer, taste=tv, pm=pm,
                                         scenario=safety_scenario(o), occasion=scores[idx, k])
                    row = {"persona": persona.name, "wardrobe": w, "occasion": o.key,
                           "method": name, "n_outfits": len(r)}
                    if len(r):
                        div = diverse_top(r, SHOW)
                        items_top = [i for oo in div[SLOTS].values for i in oo if i >= 0]
                        styles = truth["style"].values[items_top]
                        top = np.arange(min(TOP_K, len(r)))
                        row.update({
                            "shop_sports_share": float(np.mean(styles == "sporty")),
                            "shop_formal_share": float(np.mean(styles == "formal")),
                            "breaks_table_v1": float(np.mean([
                                breaks_rule(oo, SCENARIO_BY_KEY[o.key], truth)
                                for oo in div[SLOTS].values])),
                            "taste_pct": round(_percentile(outfit_mean(r[SLOTS].values, u[idx]),
                                                           top), 4),
                            "compat_pct": round(_percentile(r["compat"].values, top), 4),
                            "shared_items": _shared_items(div),
                        })
                    rows.append(row)
    return pd.DataFrame(rows)


def evaluate_needs(sub, x, pred, wardrobes, cards, scorer, occ_scores, need_scores,
                   seed: int = 42) -> pd.DataFrame:
    """Occasion x need for the named users: how the top 3 move when a need is added."""
    rng = np.random.default_rng(seed)
    g_all = pred["group"].values
    rows = []
    for persona in PERSONAS:
        u = true_utility(sub, persona, 0.0, rng)
        tv, _ = onboarding(cards, u, x, rng)
        for w, idx in enumerate(wardrobes):
            g, a = g_all[idx], pred.iloc[idx].reset_index(drop=True)
            pm = pair_matrix(scorer, x[idx], g)
            truth = sub.iloc[idx].reset_index(drop=True)
            for k, o in enumerate(OCCASIONS):
                base = None
                for j, nd in enumerate([None, *NEEDS]):
                    r = rank_outfits(x[idx], g, a, scorer, taste=tv, pm=pm,
                                     scenario=safety_scenario(o), occasion=occ_scores[idx, k],
                                     need=None if nd is None else need_scores[idx, j - 1])
                    if r.empty:
                        continue
                    div = diverse_top(r, SHOW)
                    sets = [tuple(v) for v in div[SLOTS].values]
                    if nd is None:
                        base = set(sets)
                    items_top = [i for oo in div[SLOTS].values for i in oo if i >= 0]
                    styles = truth["style"].values[items_top]
                    colours = truth["color"].values[items_top]
                    top = np.arange(min(TOP_K, len(r)))
                    rows.append({
                        "persona": persona.name, "wardrobe": w, "occasion": o.key,
                        "need": "none" if nd is None else nd.key,
                        "shop_formal_share": float(np.mean(styles == "formal")),
                        "shop_casual_share": float(np.mean(styles == "casual")),
                        "shop_sports_share": float(np.mean(styles == "sporty")),
                        "neutral_colour_share": float(np.mean([c in NEUTRAL for c in colours])),
                        "top3_changed": float(np.mean([s not in (base or set()) for s in sets])),
                        "taste_pct": round(_percentile(outfit_mean(r[SLOTS].values, u[idx]),
                                                       top), 4),
                        "compat_pct": round(_percentile(r["compat"].values, top), 4),
                    })
    return pd.DataFrame(rows)


NEED_EXAMPLES = [("formal-dinner", "boss"), ("formal-dinner", "youthful"),
                 ("cool-weekend", "comfortable"), ("cool-weekend", "impressive"),
                 ("hot-office", "boss"), ("hot-office", "simple")]


def need_lookbook(sub, x, pred, wardrobe, cards, scorer, occ_scores, need_scores, out: Path,
                  seed: int = 42) -> str:
    """One user, the same wardrobe, the same occasion with different needs side by side."""
    rng = np.random.default_rng(seed)
    paths = sub["image_path"].values
    g = pred["group"].values[wardrobe]
    a = pred.iloc[wardrobe].reset_index(drop=True)
    pm = pair_matrix(scorer, x[wardrobe], g)
    persona = PERSONAS[0]
    u = true_utility(sub, persona, 0.0, rng)
    tv, _ = onboarding(cards, u, x, rng)
    need_idx = {n.key: j for j, n in enumerate(NEEDS)}
    blocks = []
    for occ_key, need_key in NEED_EXAMPLES:
        k = OCCASIONS.index(OCCASION_BY_KEY[occ_key])
        j = need_idx[need_key]
        r = rank_outfits(x[wardrobe], g, a, scorer, taste=tv, pm=pm,
                         scenario=safety_scenario(OCCASIONS[k]), occasion=occ_scores[wardrobe, k],
                         need=need_scores[wardrobe, j])
        div = diverse_top(r, SHOW)
        outs = [[wardrobe[int(row[c])] for c in ("outerwear", "top", "bottom", "shoes")
                 if row[c] >= 0] for _, row in div.iterrows()]
        blocks.append((f"{OCCASIONS[k].label} + {NEEDS[j].label}",
                       [list(paths[oo]) for oo in outs]))
    lookbook_image(blocks, out / "lookbook_needs.png",
                   f"Cùng tủ đồ, cùng dịp, khác nhu cầu (gu: {persona.description})")
    return "lookbook_needs.png"


def make_lookbooks(sub, x, pred, wardrobe, cards, scorer, scores, ref_pct, ref_pred, pct,
                   out: Path, seed: int = 42) -> list[str]:
    from xiemy.experiments.exp006 import wardrobe_image

    rng = np.random.default_rng(seed)
    paths = sub["image_path"].values
    g = pred["group"].values[wardrobe]
    a = pred.iloc[wardrobe].reset_index(drop=True)
    pm = pair_matrix(scorer, x[wardrobe], g)
    wardrobe_image(paths[wardrobe], list(a["category"]), out / "wardrobe.png",
                   f"Tủ đồ mẫu: {len(wardrobe)} món (chữ dưới ảnh = loại đồ máy tự đoán)")
    files = ["wardrobe.png"]
    for persona in PERSONAS[:3]:
        u = true_utility(sub, persona, 0.0, rng)
        tv, liked = onboarding(cards, u, x, rng)
        blocks = [(f"Đã thích khi onboarding ({SHOW} trong 5 bộ)",
                   [list(paths[[i for i in c if i >= 0]]) for c in liked[:SHOW]])]
        for k, o in enumerate(OCCASIONS):
            r = rank_outfits(x[wardrobe], g, a, scorer, taste=tv, pm=pm,
                             scenario=safety_scenario(o), occasion=scores[wardrobe, k])
            div = diverse_top(r, SHOW)
            outs = [[wardrobe[int(row[c])] for c in ("outerwear", "top", "bottom", "shoes")
                     if row[c] >= 0] for _, row in div.iterrows()]
            note = hint(missing_for(o, k, g, pct[wardrobe]), k, ref_pct, ref_pred)
            blocks.append((o.label, [list(paths[oo]) for oo in outs], note))
        name = f"lookbook_{persona.name}.png"
        lookbook_image(blocks, out / name, f"Gu: {persona.description}")
        files.append(name)
    return files


def run(exp004_dir, fpi_root, heads: dict, out_dir, encoder_factory, titles_path=None,
        model_key: str = "fashion-clip", device: str = "auto", exclude_ids=(), avoid_ids=(),
        n_wardrobes: int = 20, pool_size: int = 200, n_tune: int = 2000,
        n_random_users: int = 10, batch_size: int = 32, seed: int = 42) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print("== Compatibility model and Polyvore photos from EXP-004", flush=True)
    items, xp, _ = load_exp004(exp004_dir, heads)
    scorer = train_compat(items, xp, seed)
    pv_img = np.load(Path(exp004_dir) / "emb_image.npy")[_polyvore_rows(exp004_dir, heads)]

    encoder = encoder_factory(model_key, device)
    d = prepare_fpi(fpi_root, heads, out, encoder, exclude_ids, avoid_ids, n_wardrobes,
                    pool_size, n_tune, batch_size, seed)
    sub, wardrobes, pool, tune = d["sub"], d["wardrobes"], d["pool"], d["tune"]
    x, pred, probs, img = d["x"], d["pred"], d["probs"], d["img"]

    print("== Occasion sentences (zero-shot)", flush=True)
    text_emb = np.asarray(encoder.encode_texts([o.prompt for o in OCCASIONS]), np.float32)
    zs = zero_shot_scores(img, text_emb)
    need_emb = np.asarray(encoder.encode_texts([n.prompt for n in NEEDS]), np.float32)
    zs_need = zero_shot_scores(img, need_emb)

    print("== Learned occasion models from Polyvore outfit titles", flush=True)
    tpath = find_outfit_titles(titles_path)
    models, title_info, pv_auc = {}, pd.DataFrame(), pd.DataFrame()
    coverage = None
    if tpath is None:
        print("  No outfit titles found: zero-shot only", flush=True)
    else:
        titles = load_titles(tpath)
        sets = items["set_id"].astype(str).unique()
        coverage = float(np.mean([s in titles for s in sets])) if len(sets) else 0.0
        print(f"  {len(titles)} titles from {tpath}; {coverage:.0%} of EXP-004 outfits have one",
              flush=True)
        models, title_info = train_occasion_models(items, pv_img, titles, seed)
        print(title_info.to_string(), flush=True)
        pv_auc = polyvore_auc(items, pv_img, titles, models, text_emb)
        print(pv_auc.to_string(), flush=True)

    learned = zs.copy()
    for k, o in enumerate(OCCASIONS):
        if o.key in models:
            learned[:, k] = models[o.key].predict_proba(_l2(img))[:, 1]

    print("== EXP-007 baseline: threshold chosen on the tuning set", flush=True)
    tp = {kk: v.iloc[tune].reset_index(drop=True) for kk, v in probs.items()}
    threshold, _ = tune_threshold(sub.iloc[tune].reset_index(drop=True),
                                  pred.iloc[tune].reset_index(drop=True), tp)
    print(f"  threshold {threshold}", flush=True)

    methods = {"rules (EXP-007)": None, "zero-shot": zs}
    if models:
        methods["learned"] = learned
    main_scores = learned if models else zs
    main_name = "learned" if models else "zero-shot"

    print("== Evaluate on the new wardrobes", flush=True)
    cards = onboarding_cards(sub, pool, seed)
    personas = PERSONAS + random_personas(sub, n_random_users, seed)
    ev = evaluate(sub, x, pred, probs, wardrobes, cards, scorer, personas, threshold, methods,
                  seed)
    metrics = ["n_outfits", "shop_sports_share", "shop_formal_share", "breaks_table_v1",
               "taste_pct", "compat_pct", "shared_items"]
    for c in metrics:
        if c not in ev:
            ev[c] = np.nan
    by = ev.groupby(["occasion", "method"], sort=False)[metrics].mean().round(3)

    g_pred = pred["group"].values
    ref_pct = percentile_by_group(main_scores[tune], g_pred[tune], main_scores[tune], g_pred[tune])
    pct = percentile_by_group(main_scores[tune], g_pred[tune], main_scores, g_pred)
    ref_pred = pred.iloc[tune].reset_index(drop=True)
    miss_rows = []
    for k, o in enumerate(OCCASIONS):
        for w, idx in enumerate(wardrobes):
            m = missing_for(o, k, pred["group"].values[idx], pct[idx])
            miss_rows.append({"occasion": o.key, "wardrobe": w, "missing": ",".join(m),
                              "hint": hint(m, k, ref_pct, ref_pred)})
    miss = pd.DataFrame(miss_rows)
    miss_sum = miss.assign(lacks=miss["missing"] != "").groupby("occasion", sort=False).agg(
        share_lacking=("lacks", "mean"),
        example=("hint", lambda h: next((v for v in h if v), "")))

    print("== Lookbooks", flush=True)
    files = make_lookbooks(sub, x, pred, wardrobes[0], cards, scorer, main_scores, ref_pct,
                           ref_pred, pct, out, seed)

    print("== Needs (occasion x need, zero-shot)", flush=True)
    nv = evaluate_needs(sub, x, pred, wardrobes, cards, scorer, main_scores, zs_need, seed)
    need_cols = ["shop_formal_share", "shop_casual_share", "shop_sports_share",
                 "neutral_colour_share", "top3_changed", "taste_pct", "compat_pct"]
    by_need = nv.groupby("need", sort=False)[need_cols].mean().round(3) if len(nv) else nv
    if len(nv):
        by_need["expected"] = ["(baseline)" if k == "none" else
                               next(n.expect for n in NEEDS if n.key == k) for k in by_need.index]
    nv.to_csv(out / "needs_runs.csv", index=False)
    by_need.to_csv(out / "needs.csv")
    files.append(need_lookbook(sub, x, pred, wardrobes[0], cards, scorer, main_scores, zs_need,
                               out, seed))

    ev.to_csv(out / "runs.csv", index=False)
    by.to_csv(out / "by_occasion.csv")
    miss.to_csv(out / "missing_runs.csv", index=False)
    miss_sum.to_csv(out / "missing.csv")
    if len(pv_auc):
        pv_auc.to_csv(out / "polyvore_auc.csv")
        title_info.to_csv(out / "titles.csv")
    meta = {"threshold_exp007": threshold, "fit_pct": FIT_PCT, "titles": str(tpath),
            "title_coverage": coverage,
            "learned_occasions": sorted(models), "main_method": main_name,
            "prompts": {o.key: o.prompt for o in OCCASIONS},
            "need_prompts": {n.key: n.prompt for n in NEEDS},
            "n_wardrobes": len(wardrobes), "tuning_items": len(tune),
            "n_personas": len(personas), "lookbooks": files, "seed": seed,
            "seconds": round(time.perf_counter() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str))
    (out / "summary.md").write_text(summary_markdown(meta, by, miss_sum, pv_auc, title_info,
                                                     by_need))
    return {"by_occasion": by, "missing": miss_sum, "polyvore_auc": pv_auc, "files": files,
            "needs": by_need, "models": models, "text_emb": text_emb,
            "methods": list(methods)}


def summary_markdown(meta, by, miss_sum, pv_auc, title_info, by_need=None) -> str:
    lines = ["# EXP-008 results: occasion scored by a model, compared with the EXP-007 rules", "",
             (f"Main method: **{meta['main_method']}**. Learned occasions: "
              f"{', '.join(meta['learned_occasions']) or 'none (no outfit titles)'}."), "",
             "## New FPI wardrobes, (varied) top 3 per occasion", "", by.to_markdown(), "",
             ("`shop_sports_share` / `shop_formal_share`: share of items in the top 3 that the "
              "shop labels Sports / Formal (no method saw these labels). Lower Sports is better "
              "for office and dinner; higher Sports is better for the gym. `breaks_table_v1`: "
              "share breaking the EXP-007 table (the rules method is built on it, so this "
              "favours it)."), "",
             "## Wardrobes lacking something for the occasion (main method)", "",
             miss_sum.to_markdown(), ""]
    if by_need is not None and len(by_need):
        lines += ["## Needs: same occasion, different need (named users, zero-shot)", "",
                  by_need.to_markdown(), "",
                  ("Shares are over items in the varied top 3, averaged over occasions. "
                   "`top3_changed`: share of top-3 outfits that differ from the no-need top 3. "
                   "`expected`: direction written down before the run (shop labels are a rough "
                   "proxy: there is no label for 'youthful' or 'boss')."), ""]
    if len(pv_auc):
        lines += ["## Polyvore held-out outfits: occasion from the title", "",
                  pv_auc.to_markdown(), "", title_info.to_markdown(), ""]
    lines += ["## Run details", "", "```", json.dumps(meta, indent=1, ensure_ascii=False,
                                                      default=str), "```", ""]
    return "\n".join(lines)
