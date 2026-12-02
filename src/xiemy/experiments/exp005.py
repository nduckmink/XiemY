"""EXP-005: Outfit engine v0, put together and tried on sample men's wardrobes.

Reuses the EXP-004 run (Polyvore item embeddings + items.csv): no new images, CPU only.

1. Compatibility model: pair-lr on the hybrid embedding, trained on the train outfits (EXP-004).
2. Sample wardrobes: items of N held-out menswear-friendly outfits pooled together (tops,
   bottoms, shoes, outerwear). The engine sees only the pile, not which items came together.
3. Tests
   A. Compatibility: among all top x bottom x shoes combinations of the wardrobe, do the real
      outfits come out on top? (precision@10 = real outfits in the top 10, vs chance.)
   B. Taste: simulated users (EXP-003 personas) like/dislike 5 + 5 items from a separate pool;
      the taste vector re-ranks the wardrobe outfits. How much better do the top 10 fit the
      user's hidden taste, and how much compatibility is given up? (sweep of taste_weight)
   C. Context: rules only filter. How often would the model alone suggest something that
      breaks the rule (e.g. sandals in the rain), and how many outfits are left after filtering?
4. Lookbook: example outfits for a few users and situations, with product names.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from xiemy.data.polyvore import drop_small_outfits, relabel_menswear
from xiemy.experiments.exp003 import PERSONAS, random_personas, true_utility
from xiemy.experiments.exp004 import PairScorer, build_variants, make_pairs
from xiemy.outfit.engine import (
    OUTFIT_GROUPS,
    SCENARIOS,
    _z,
    generate_outfits,
    outfit_compat,
    outfit_mean,
    pair_matrix,
    predict_attributes,
    rank_outfits,
    taste_vector,
)

TASTE_WEIGHTS = (0.0, 0.5, 1.0, 2.0, 4.0)
# Product-name hints of womenswear that the category names miss ("Marni Lace Top"). Used only to
# keep the sample wardrobes closer to a men's wardrobe; EXP-004 scores are not affected.
FEMININE_NAME = re.compile(
    r"\blace\b|ruffle|\bcrop|high[- ]?rise|boyfriend|wide[- ]leg|\bmini\b|\bmidi\b|bralette|"
    r"peplum|off[- ]the[- ]shoulder|off[- ]shoulder|\bwomen|ladies|\bgirl|blouse|camisole|"
    r"\bheel|stiletto|wedge|ballet|skinny|legging|tunic|kimono|\bbow\b|floral|pink|silk", re.IGNORECASE)
TOP_K = 10


def load_exp004(folder: str | Path, heads: dict):
    folder = Path(folder)
    items = relabel_menswear(pd.read_csv(folder / "items.csv", dtype={"set_id": str}))
    img = np.load(folder / "emb_image.npy")
    text = np.load(folder / "emb_text.npy") if (folder / "emb_text.npy").exists() else None
    if len(img) != len(items):
        raise ValueError("emb_image.npy and items.csv do not match")
    items = items.assign(_row=np.arange(len(items)))
    items = drop_small_outfits(items)
    rows = items.pop("_row").values
    x = build_variants(img[rows], None if text is None else text[rows], heads)["hybrid"]
    attrs = predict_attributes(img[rows], heads)
    return items.reset_index(drop=True), x, attrs.reset_index(drop=True)


def train_compat(items: pd.DataFrame, x: np.ndarray, seed: int = 42, kind: str = "pair-lr"):
    train = (items["split"] == "train").values
    tr = items[train].reset_index(drop=True)
    pairs = make_pairs(tr, seed)
    return PairScorer(kind, seed).fit(x[train], tr["group"].values, *pairs)


def eligible_outfits(items: pd.DataFrame) -> list[str]:
    """Held-out menswear-friendly outfits with at least one top, bottom and shoes."""
    held = items[(items["split"] != "train") & items["menswear"]]
    feminine = held["name"].fillna("").str.contains(FEMININE_NAME)
    bad = set(held.loc[feminine, "set_id"])
    has = held.groupby("set_id")["group"].agg(set)
    return sorted(s for s, g in has.items() if set(OUTFIT_GROUPS) <= g and s not in bad)


def make_wardrobes(items: pd.DataFrame, n_wardrobes: int, outfits_per_wardrobe: int,
                   seed: int = 42) -> list[np.ndarray]:
    """Each wardrobe = row indices of all core items of a few held-out outfits."""
    rng = np.random.default_rng(seed)
    pool = eligible_outfits(items)
    by_set = items.groupby("set_id").indices
    out = []
    for _ in range(n_wardrobes):
        sets = rng.choice(pool, size=min(outfits_per_wardrobe, len(pool)), replace=False)
        out.append(np.concatenate([by_set[s] for s in sets]))
    return out


def _real_mask(outfits: np.ndarray, set_ids: np.ndarray) -> np.ndarray:
    """Outfit (top, bottom, shoes) taken from one real outfit."""
    s = set_ids[outfits[:, :3]]
    return (s[:, 0] == s[:, 1]) & (s[:, 1] == s[:, 2])


def _percentile(values: np.ndarray, chosen: np.ndarray) -> float:
    """Mean percentile (0 = worst, 1 = best) of chosen values among all values."""
    order = values.argsort().argsort() / max(len(values) - 1, 1)
    return float(order[chosen].mean())


def test_compat(items, x, wardrobes, scorers: dict) -> pd.DataFrame:
    rows = []
    for w, idx in enumerate(wardrobes):
        g = items["group"].values[idx]
        sets = items["set_id"].values[idx]
        outfits = generate_outfits(g, outerwear="forbidden")
        real = _real_mask(outfits, sets)
        if not real.any():
            continue
        for name, scorer in scorers.items():
            if name == "random":
                s = np.random.default_rng(w).random(len(outfits))
            else:
                s = outfit_compat(outfits, pair_matrix(scorer, x[idx], g))
            top = np.argsort(-s)[:TOP_K]
            rows.append({"wardrobe": w, "scorer": name, "n_items": len(idx),
                         "n_outfits": len(outfits), "n_real": int(real.sum()),
                         f"real_in_top{TOP_K}": int(real[top].sum()),
                         "chance_in_top10": round(TOP_K * real.mean(), 3),
                         "real_percentile": round(_percentile(s, np.where(real)[0]), 4)})
    return pd.DataFrame(rows)


def test_taste(items, x, attrs, wardrobes, scorer, personas, seed: int = 42,
               n_feedback: int = 5, noise: float = 0.3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    feedback_pool = np.where((items["split"] == "train").values)[0]
    rows = []
    for persona in personas:
        u_all = true_utility(attrs, persona, 0.0, rng)
        u_noisy = u_all + rng.normal(0, noise, len(u_all))
        pool_u = u_noisy[feedback_pool]
        like_pool = feedback_pool[pool_u >= np.quantile(pool_u, 0.85)]
        dislike_pool = feedback_pool[pool_u <= np.quantile(pool_u, 0.4)]
        for w, idx in enumerate(wardrobes):
            li = rng.choice(like_pool, n_feedback, replace=False)
            di = rng.choice(dislike_pool, n_feedback, replace=False)
            tv = taste_vector(x[li], x[di])
            g = items["group"].values[idx]
            sets = items["set_id"].values[idx]
            pm = pair_matrix(scorer, x[idx], g)
            outfits = generate_outfits(g, outerwear="forbidden")
            compat = outfit_compat(outfits, pm)
            util = outfit_mean(outfits, u_all[idx])
            real = _real_mask(outfits, sets)
            tscore = outfit_mean(outfits, x[idx] @ tv)
            for lam in TASTE_WEIGHTS:
                total = _z(compat) + lam * _z(tscore)
                top = np.argsort(-total)[:TOP_K]
                rows.append({"persona": persona.name, "wardrobe": w, "taste_weight": lam,
                             "taste_percentile": round(_percentile(util, top), 4),
                             "compat_percentile": round(_percentile(compat, top), 4),
                             f"real_in_top{TOP_K}": int(real[top].sum())})
    return pd.DataFrame(rows)


def test_context(items, x, attrs, wardrobes, scorer) -> pd.DataFrame:
    rows = []
    for w, idx in enumerate(wardrobes):
        g = items["group"].values[idx]
        a = attrs.iloc[idx].reset_index(drop=True)
        pm = pair_matrix(scorer, x[idx], g)
        free = rank_outfits(x[idx], g, a, scorer, pm=pm)  # no rules: optional outerwear
        for sc in SCENARIOS[1:]:
            allowed = sc.item_allowed(a)
            top = free.head(TOP_K)
            items_ok = np.array([all(allowed[i] for i in o if i >= 0)
                                 for o in top[["top", "bottom", "shoes", "outerwear"]].values])
            has_outer = (top["outerwear"].values >= 0)
            if sc.outerwear == "required":
                comp_ok = has_outer
            elif sc.outerwear == "forbidden":
                comp_ok = ~has_outer
            else:
                comp_ok = np.ones(len(top), bool)
            filt = rank_outfits(x[idx], g, a, scorer, scenario=sc, pm=pm)
            rows.append({"wardrobe": w, "scenario": sc.key,
                         f"model_alone_breaks_rule_top{TOP_K}": float((~(items_ok & comp_ok)).mean()),
                         "n_outfits_after_filter": len(filt),
                         "compat_kept": round(float(filt["compat"].head(TOP_K).mean()
                                                    / max(top["compat"].mean(), 1e-9)), 4)
                         if len(filt) else np.nan})
    return pd.DataFrame(rows)


def lookbook(items, x, attrs, wardrobe, scorer, seed: int = 42, n_show: int = 3) -> str:
    rng = np.random.default_rng(seed)
    g = items["group"].values[wardrobe]
    a = attrs.iloc[wardrobe].reset_index(drop=True)
    pm = pair_matrix(scorer, x[wardrobe], g)
    names = items["name"].fillna("").values[wardrobe]
    feedback_pool = np.where((items["split"] == "train").values)[0]

    def describe(i):
        return (f"{names[i][:60] or '(không tên)'} · {a.loc[i, 'category']}, {a.loc[i, 'color']}, "
                f"{a.loc[i, 'style']}")

    lines = ["# EXP-005 lookbook: outfit gợi ý từ một tủ đồ mẫu", "",
             (f"Tủ đồ: {len(wardrobe)} món "
              f"({', '.join(f'{k} {v}' for k, v in pd.Series(g).value_counts().items())}). "
              "Nhãn loại/màu/phong cách là máy tự đoán từ ảnh (EXP-002)."), ""]
    for persona in PERSONAS[:2]:
        u = true_utility(attrs, persona, 0.3, rng)
        pu = u[feedback_pool]
        li = rng.choice(feedback_pool[pu >= np.quantile(pu, 0.85)], 5, replace=False)
        di = rng.choice(feedback_pool[pu <= np.quantile(pu, 0.4)], 5, replace=False)
        tv = taste_vector(x[li], x[di])
        lines += [f"## Người dùng: {persona.description}", ""]
        for sc in SCENARIOS:
            r = rank_outfits(x[wardrobe], g, a, scorer, taste=tv, scenario=sc, pm=pm)
            lines += [f"### {sc.label}", ""]
            if r.empty:
                lines += ["Tủ đồ không còn bộ nào hợp quy tắc.", ""]
                continue
            for k, row in r.head(n_show).iterrows():
                parts = [describe(int(row[c])) for c in ("top", "bottom", "shoes", "outerwear")
                         if row[c] >= 0]
                lines.append(f"{k + 1}. (hợp nhau {row['compat']:.2f}, điểm {row['score']:.2f}) "
                             + " + ".join(parts))
            lines.append("")
    return "\n".join(lines)


def run(exp004_dir: str | Path, heads: dict, out_dir: str | Path, n_wardrobes: int = 100,
        outfits_per_wardrobe: int = 10, n_random_users: int = 20, seed: int = 42) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    items, x, attrs = load_exp004(exp004_dir, heads)
    print(f"Items: {len(items)}; eligible held-out menswear outfits: "
          f"{len(eligible_outfits(items))}", flush=True)
    scorers = {"random": None, "cosine": PairScorer("cosine"), "pair-lr": train_compat(items, x, seed)}
    wardrobes = make_wardrobes(items, n_wardrobes, outfits_per_wardrobe, seed)

    print("== A. compatibility", flush=True)
    a = test_compat(items, x, wardrobes, scorers)
    print("== B. taste", flush=True)
    personas = PERSONAS + random_personas(attrs, n_random_users, seed)
    b = test_taste(items, x, attrs, wardrobes[:30], scorers["pair-lr"], personas, seed)
    print("== C. context", flush=True)
    c = test_context(items, x, attrs, wardrobes, scorers["pair-lr"])

    a_sum = a.groupby("scorer")[[f"real_in_top{TOP_K}", "chance_in_top10", "real_percentile",
                                 "n_outfits", "n_real"]].mean().round(3)
    b = b.assign(kind=np.where(b["persona"].str.startswith("random"), "random", "named"))
    b_sum = b.groupby(["kind", "taste_weight"])[["taste_percentile", "compat_percentile",
                                                  f"real_in_top{TOP_K}"]].mean().round(3)
    c_sum = c.groupby("scenario")[[f"model_alone_breaks_rule_top{TOP_K}", "n_outfits_after_filter",
                                   "compat_kept"]].agg(["mean"]).round(3)
    c_sum.columns = [col[0] for col in c_sum.columns]
    c_empty = c.assign(empty=c["n_outfits_after_filter"] == 0).groupby("scenario")["empty"].mean()
    c_sum["share_wardrobes_with_no_outfit"] = c_empty.round(3)
    attr_counts = {k: attrs[k].value_counts().head(8).to_dict() for k in ("category", "style")}

    a.to_csv(out / "compat_runs.csv", index=False)
    b.to_csv(out / "taste_runs.csv", index=False)
    c.to_csv(out / "context_runs.csv", index=False)
    a_sum.to_csv(out / "compat.csv")
    b_sum.to_csv(out / "taste.csv")
    c_sum.to_csv(out / "context.csv")
    (out / "lookbook.md").write_text(lookbook(items, x, attrs, wardrobes[0], scorers["pair-lr"], seed))
    meta = {"exp004_dir": str(exp004_dir), "n_items": len(items), "n_wardrobes": len(wardrobes),
            "outfits_per_wardrobe": outfits_per_wardrobe, "n_personas": len(personas),
            "taste_wardrobes": 30, "seed": seed, "seconds": round(time.perf_counter() - t0, 1),
            "predicted_attributes_top": attr_counts}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str))
    (out / "summary.md").write_text(summary_markdown(meta, a_sum, b_sum, c_sum))
    return {"compat": a_sum, "taste": b_sum, "context": c_sum}


def summary_markdown(meta, a_sum, b_sum, c_sum) -> str:
    return "\n".join([
        "# EXP-005 results: Outfit engine v0 on sample men's wardrobes", "",
        (f"{meta['n_wardrobes']} wardrobes, each the pooled items of {meta['outfits_per_wardrobe']} "
         "held-out menswear-friendly Polyvore outfits. Compatibility model: pair-lr on the hybrid "
         "embedding (EXP-004)."), "",
        "## A. Compatibility: do real outfits come out on top? (top x bottom x shoes)", "",
        a_sum.to_markdown(), "",
        ("`real_in_top10`: real outfits among the 10 best-scored combinations; `chance_in_top10`: "
         "same for a random pick; `real_percentile`: where real outfits land (1 = very top)."), "",
        "## B. Taste: re-ranking with 5 likes + 5 dislikes", "",
        b_sum.to_markdown(), "",
        ("`taste_percentile` / `compat_percentile`: where the top-10 outfits sit among all "
         "combinations for the user's hidden taste / for compatibility (0.5 = average, 1 = best)."),
        "",
        "## C. Context rules (filters only)", "",
        c_sum.to_markdown(), "",
        ("`model_alone_breaks_rule_top10`: share of the model's top 10 (no rules) that would break "
         "the situation's rule; `compat_kept`: compatibility of the filtered top 10 relative to "
         "the unfiltered top 10."), "",
        "## Run details", "", "```", json.dumps(meta, indent=1, ensure_ascii=False, default=str),
        "```", ""])
