"""EXP-004: Outfit engine, part 1. Can small models tell which clothes go together?

Data: Maryland Polyvore outfits (see xiemy.data.polyvore), only tops, bottoms, outerwear, shoes.
Train outfits teach a pair model; held-out outfits (test + valid splits) are only used to score.

Item vectors ("variants"), all from FashionCLIP:
- "image":       image embedding (512 numbers).
- "attr":        probabilities from the EXP-002 attribute heads (category, colour, pattern, style),
                 applied to the image embedding. No retraining. About 30 numbers.
- "hybrid":      image + attr (the Style model choice from EXP-003).
- "hybrid+text": hybrid + text embedding of the product name.

Pair scorers:
- "cosine":   no training; two items "match" when their vectors are similar.
- "pair-lr":  logistic regression on [a*b, |a-b|, item-type pair]: a learned, weighted similarity.
- "pair-mlp": the same features through a small neural network (one hidden layer of 256).

Tests (negatives always swap in items of the SAME type and, for menswear-friendly outfits, from
menswear-friendly outfits only, so neither type nor gender gives the answer away):
1. Pair AUC: real pairs from one outfit vs pairs where one item is swapped for a random item.
2. Fill-in-the-blank (FITB): hide one item, pick it back among 4 candidates. Chance = 25%.
3. Outfit AUC: real outfits vs outfits whose items are all swapped. Outfit score = mean pair score.
Each is reported on all held-out outfits and on the menswear-friendly subset.

Run through scripts/run_exp004_outfit.py or notebooks/04-exp004-outfit-kaggle.ipynb.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from xiemy.data.polyvore import CORE_GROUPS, drop_small_outfits
from xiemy.experiments.exp002 import embed_streaming

HEAD_ATTRIBUTES = ("category", "color", "pattern", "style")
SCORERS = ("cosine", "pair-lr", "pair-mlp")
N_CANDIDATES = 4
TARGETS = {"pair_auc": 0.70, "fitb_acc": 0.50, "outfit_auc": 0.70}  # on the menswear subset


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


# ---------------------------------------------------------------------------------------------
# Item vectors
# ---------------------------------------------------------------------------------------------


def apply_heads(emb: np.ndarray, heads: dict, attrs=HEAD_ATTRIBUTES) -> np.ndarray:
    """Class probabilities from saved logistic-regression heads (EXP-002 heads_*.json)."""
    blocks = []
    for attr in attrs:
        if attr not in heads:
            continue
        coef = np.asarray(heads[attr]["coef"], dtype=np.float32)
        b = np.asarray(heads[attr]["intercept"], dtype=np.float32)
        z = emb @ coef.T + b
        if z.shape[1] == 1:  # binary head
            p1 = 1 / (1 + np.exp(-z))
            blocks.append(np.concatenate([1 - p1, p1], axis=1))
        else:
            z = z - z.max(axis=1, keepdims=True)
            e = np.exp(z)
            blocks.append(e / e.sum(axis=1, keepdims=True))
    return np.concatenate(blocks, axis=1)


def build_variants(img: np.ndarray, text: np.ndarray | None, heads: dict | None) -> dict:
    out = {"image": _l2(img)}
    if heads:
        attr = _l2(apply_heads(_l2(img), heads))
        out["attr"] = attr
        out["hybrid"] = _l2(np.concatenate([out["image"], attr], axis=1))
        if text is not None:
            out["hybrid+text"] = _l2(np.concatenate([out["image"], attr, _l2(text)], axis=1))
    elif text is not None:
        out["image+text"] = _l2(np.concatenate([out["image"], _l2(text)], axis=1))
    return out


# ---------------------------------------------------------------------------------------------
# Pairs, questions, negatives
# ---------------------------------------------------------------------------------------------


def _outfit_index(items: pd.DataFrame) -> list[np.ndarray]:
    return [np.asarray(v) for v in items.groupby("set_id", sort=False).indices.values()]


def _pools(items: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Negatives come from items of the same type AND the same menswear flag, so a men's outfit
    is never "solved" just because the swapped-in item is obviously womenswear."""
    men = items["menswear"].values if "menswear" in items else np.zeros(len(items), bool)
    keys = np.array([f"{g}|{bool(m)}" for g, m in zip(items["group"].values, men)])
    return keys, {k: np.where(keys == k)[0] for k in np.unique(keys)}


def _random_same_group(rng, pool_by_group: dict, group: str, exclude_set: str, set_ids: np.ndarray,
                       n: int = 1) -> np.ndarray:
    pool = pool_by_group[group]
    out = []
    for _ in range(100 * n):
        c = pool[rng.integers(len(pool))]
        if set_ids[c] != exclude_set and c not in out:
            out.append(c)
            if len(out) == n:
                break
    return np.asarray(out, dtype=int)


def make_pairs(items: pd.DataFrame, seed: int = 42, neg_per_pos: int = 1):
    """All item pairs inside each outfit (label 1) plus, for each, neg_per_pos pairs where one
    side is swapped for a random item of the same type from another outfit (label 0)."""
    rng = np.random.default_rng(seed)
    groups, pool = _pools(items)
    set_ids = items["set_id"].values
    ii, jj, yy = [], [], []
    for idx in _outfit_index(items):
        for a, b in combinations(idx, 2):
            ii.append(a); jj.append(b); yy.append(1)
            for _ in range(neg_per_pos):
                keep, swap = (a, b) if rng.random() < 0.5 else (b, a)
                c = _random_same_group(rng, pool, groups[swap], set_ids[keep], set_ids)
                if len(c):
                    ii.append(keep); jj.append(int(c[0])); yy.append(0)
    return np.asarray(ii), np.asarray(jj), np.asarray(yy)


def make_fitb(items: pd.DataFrame, seed: int = 42, n_candidates: int = N_CANDIDATES) -> list[dict]:
    """One question per outfit: hide a random item; candidates = the hidden item (first) plus
    random items of the same type from other outfits."""
    rng = np.random.default_rng(seed + 1)
    groups, pool = _pools(items)
    set_ids = items["set_id"].values
    questions = []
    for idx in _outfit_index(items):
        blank = int(idx[rng.integers(len(idx))])
        neg = _random_same_group(rng, pool, groups[blank], set_ids[blank], set_ids, n_candidates - 1)
        if len(neg) < n_candidates - 1:
            continue
        questions.append({"set_id": set_ids[blank], "rest": [int(i) for i in idx if i != blank],
                          "candidates": [blank, *map(int, neg)],
                          "group": items["group"].values[blank]})
    return questions


def make_outfit_negatives(items: pd.DataFrame, seed: int = 42) -> list[tuple[str, list[int], int]]:
    """Real outfits (label 1) and the same outfits with every item swapped (label 0)."""
    rng = np.random.default_rng(seed + 2)
    groups, pool = _pools(items)
    set_ids = items["set_id"].values
    out = []
    for idx in _outfit_index(items):
        sid = set_ids[idx[0]]
        out.append((sid, [int(i) for i in idx], 1))
        fake = [_random_same_group(rng, pool, groups[i], sid, set_ids) for i in idx]
        if all(len(f) for f in fake):
            out.append((sid, [int(f[0]) for f in fake], 0))
    return out


# ---------------------------------------------------------------------------------------------
# Pair scorers
# ---------------------------------------------------------------------------------------------

GROUP_PAIRS = [tuple(sorted(p)) for p in combinations(CORE_GROUPS, 2)] + [(g, g) for g in CORE_GROUPS]


def pair_features(x: np.ndarray, groups: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    a, b = x[i], x[j]
    gp = np.zeros((len(i), len(GROUP_PAIRS)), np.float32)
    lookup = {p: k for k, p in enumerate(GROUP_PAIRS)}
    for r, (gi, gj) in enumerate(zip(groups[i], groups[j])):
        k = lookup.get(tuple(sorted((gi, gj))))
        if k is not None:
            gp[r, k] = 1
    return np.concatenate([a * b, np.abs(a - b), gp], axis=1)


class PairScorer:
    def __init__(self, kind: str, seed: int = 42):
        self.kind, self.seed, self.model = kind, seed, None

    def fit(self, x, groups, i, j, y):
        if self.kind == "cosine":
            return self
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        if self.kind == "pair-lr":
            clf = LogisticRegression(C=0.1, max_iter=2000)
        elif self.kind == "pair-mlp":
            clf = MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-3, batch_size=256,
                                early_stopping=True, max_iter=60, random_state=self.seed)
        else:
            raise ValueError(self.kind)
        self.model = make_pipeline(StandardScaler(), clf).fit(pair_features(x, groups, i, j), y)
        return self

    def score(self, x, groups, i, j) -> np.ndarray:
        i, j = np.asarray(i, dtype=int), np.asarray(j, dtype=int)
        if self.kind == "cosine":
            return np.einsum("nd,nd->n", x[i], x[j])
        f = pair_features(x, groups, i, j)
        return self.model.predict_proba(f)[:, 1]


# ---------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------


def _auc(scores, labels) -> float:
    from sklearn.metrics import roc_auc_score

    labels = np.asarray(labels)
    return float(roc_auc_score(labels, scores)) if 0 < labels.sum() < len(labels) else float("nan")


def fitb_correct(scorer, x, groups, questions) -> np.ndarray:
    """1 where the hidden item gets the best mean match with the rest of the outfit."""
    ii, jj, owner = [], [], []
    for q, qu in enumerate(questions):
        for c_pos, c in enumerate(qu["candidates"]):
            for r in qu["rest"]:
                ii.append(r); jj.append(c); owner.append((q, c_pos))
    s = scorer.score(x, groups, ii, jj)
    totals = np.zeros((len(questions), N_CANDIDATES))
    counts = np.zeros_like(totals)
    for (q, c_pos), v in zip(owner, s):
        totals[q, c_pos] += v
        counts[q, c_pos] += 1
    mean = totals / np.clip(counts, 1, None)
    return (mean.argmax(axis=1) == 0).astype(int)


def outfit_scores(scorer, x, groups, outfits) -> np.ndarray:
    ii, jj, owner = [], [], []
    for k, (_, idx, _) in enumerate(outfits):
        for a, b in combinations(idx, 2):
            ii.append(a); jj.append(b); owner.append(k)
    s = scorer.score(x, groups, ii, jj)
    return pd.Series(s).groupby(np.asarray(owner)).mean().reindex(range(len(outfits))).values


def evaluate(scorer, x, items, pairs, questions, outfits) -> tuple[list[dict], dict]:
    groups = items["group"].values
    men_set = set(items.loc[items["menswear"], "set_id"])
    i, j, y = pairs
    s_pair = scorer.score(x, groups, i, j)
    pair_men = np.array([items["set_id"].values[a] in men_set for a in i])
    correct = fitb_correct(scorer, x, groups, questions)
    q_men = np.array([q["set_id"] in men_set for q in questions])
    s_out = outfit_scores(scorer, x, groups, outfits)
    o_lab = np.array([o[2] for o in outfits])
    o_men = np.array([o[0] in men_set for o in outfits])
    rows = []
    for subset, pm, qm, om in (("all", np.ones_like(pair_men), np.ones_like(q_men), np.ones_like(o_men)),
                               ("menswear", pair_men, q_men, o_men)):
        rows.append({
            "subset": subset,
            "pair_auc": round(_auc(s_pair[pm], y[pm]), 4),
            "fitb_acc": round(float(correct[qm].mean()) if qm.any() else float("nan"), 4),
            "outfit_auc": round(_auc(s_out[om], o_lab[om]), 4),
            "n_pairs": int(pm.sum()), "n_fitb": int(qm.sum()), "n_outfits": int(om.sum()),
        })
    return rows, {"fitb_correct": correct}


# ---------------------------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------------------------


def embed_images(items: pd.DataFrame, encoder, batch_size: int = 32):
    """Image embeddings; drops items whose image did not load.

    The same product can sit in several outfits (Polyvore Outfits), so each image file is
    encoded once and shared."""
    paths = items["image_path"].values
    uniq, inverse = np.unique(paths, return_inverse=True)
    img_u, ok, ips = embed_streaming(encoder, list(uniq), batch_size)
    if not ok:
        raise RuntimeError("No Polyvore images could be loaded. Check the image dataset input.")
    pos = np.full(len(uniq), -1)
    pos[np.asarray(ok)] = np.arange(len(ok))
    row_pos = pos[inverse]
    keep = row_pos >= 0
    return items[keep].reset_index(drop=True), img_u[row_pos[keep]], ips


def embed_texts(items: pd.DataFrame, encoder) -> np.ndarray | None:
    """Product-name embeddings. Returns None (and the run goes on without the text variant)
    if the text model fails, so a text problem never throws away the image work."""
    texts = [str(n) if isinstance(n, str) and n.strip() else str(c)
             for n, c in zip(items["name"], items["category"])]
    try:
        return np.concatenate([encoder.encode_texts(texts[k:k + 64])
                               for k in range(0, len(texts), 64)])
    except Exception as e:  # noqa: BLE001
        print(f"!! Text embedding failed, continuing without the text variant: "
              f"{type(e).__name__}: {e}", flush=True)
        return None


def run(
    items: pd.DataFrame,
    out_dir: str | Path,
    model_key: str = "fashion-clip",
    encoder_factory: Callable | None = None,
    heads: dict | None = None,
    device: str = "auto",
    batch_size: int = 32,
    seed: int = 42,
    scorers=SCORERS,
    cached: tuple[np.ndarray, np.ndarray | None] | None = None,
) -> pd.DataFrame:
    """items needs columns item_id, set_id, split, group, category, name, menswear, image_path.
    Rows with split == "train" teach the pair models; all other rows are held out for scoring.
    cached = (image_emb, text_emb or None) aligned with items, to skip the slow image step.
    Image embeddings and items.csv are saved as soon as they exist, so a later crash can resume."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"model": model_key, "seed": seed}
    t0 = time.perf_counter()
    enc = None
    if cached is None:
        print(f"== Embedding {len(items)} item images with {model_key}", flush=True)
        enc = encoder_factory(model_key, device)
        items, img, ips = embed_images(items, enc, batch_size)
        np.save(out / "emb_image.npy", img)
        items.drop(columns=["image_path"], errors="ignore").to_csv(out / "items.csv", index=False)
        meta["images_per_sec"] = round(ips, 1)
        text = None
    else:
        img, text = cached
    if text is None and encoder_factory is not None:
        print(f"== Embedding {len(items)} product names", flush=True)
        enc = enc or encoder_factory(model_key, device)
        t1 = time.perf_counter()
        text = embed_texts(items, enc)
        meta["text_sec"] = round(time.perf_counter() - t1, 1)
        if text is not None:
            np.save(out / "emb_text.npy", text)
    del enc
    meta["embed_sec"] = round(time.perf_counter() - t0, 1)
    meta["text_variant"] = text is not None
    items.drop(columns=["image_path"], errors="ignore").to_csv(out / "items.csv", index=False)

    # keep outfits that still have enough items, remember rows for the embeddings
    items = items.assign(_row=np.arange(len(items)))
    items = drop_small_outfits(items)
    rows_kept = items.pop("_row").values
    img = img[rows_kept]
    text = text[rows_kept] if text is not None else None

    is_train = (items["split"] == "train").values
    train = items[is_train].reset_index(drop=True)
    test = items[~is_train].reset_index(drop=True)
    meta.update(n_train_outfits=int(train["set_id"].nunique()), n_train_items=len(train),
                n_test_outfits=int(test["set_id"].nunique()), n_test_items=len(test),
                n_test_menswear_outfits=int(test.loc[test["menswear"], "set_id"].nunique()))
    print(json.dumps(meta), flush=True)

    variants = build_variants(img, text, heads)
    train_pairs = make_pairs(train, seed)
    test_pairs = make_pairs(test, seed + 10)
    questions = make_fitb(test, seed)
    outfits = make_outfit_negatives(test, seed)
    meta.update(n_train_pairs=len(train_pairs[0]), n_test_pairs=len(test_pairs[0]),
                n_fitb=len(questions), n_outfit_tests=len(outfits))

    results, fitb_cols, timing = [], {}, {}
    for vname, x in variants.items():
        x_tr, x_te = x[is_train], x[~is_train]
        for kind in scorers:
            print(f"== {vname} / {kind}", flush=True)
            t1 = time.perf_counter()
            scorer = PairScorer(kind, seed).fit(x_tr, train["group"].values, *train_pairs)
            rows, extra = evaluate(scorer, x_te, test, test_pairs, questions, outfits)
            for r in rows:
                results.append({"variant": vname, "scorer": kind, "dim": x.shape[1], **r})
            fitb_cols[f"{vname}/{kind}"] = extra["fitb_correct"]
            timing[f"{vname}/{kind}"] = round(time.perf_counter() - t1, 1)
            print(pd.DataFrame(rows).to_string(index=False), flush=True)
    meta["fit_eval_sec"] = timing

    table = pd.DataFrame(results)
    table.to_csv(out / "results.csv", index=False)
    men_set = set(test.loc[test["menswear"], "set_id"])
    fitb = pd.DataFrame({
        "set_id": [q["set_id"] for q in questions],
        "blank_group": [q["group"] for q in questions],
        "menswear": [q["set_id"] in men_set for q in questions],
        "blank_item": [test["item_id"].values[q["candidates"][0]] for q in questions],
        "candidates": ["|".join(test["item_id"].values[c] for c in q["candidates"]) for q in questions],
        **fitb_cols,
    })
    fitb.to_csv(out / "fitb_runs.csv", index=False)
    by_group = (fitb.melt(id_vars=["blank_group", "menswear"], value_vars=list(fitb_cols),
                          var_name="setup", value_name="correct")
                .groupby(["setup", "blank_group"])["correct"].mean().unstack().round(3))
    by_group.to_csv(out / "fitb_by_group.csv")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    (out / "summary.md").write_text(summary_markdown(meta, table, by_group))
    return table


def summary_markdown(meta: dict, table: pd.DataFrame, by_group: pd.DataFrame) -> str:
    lines = ["# EXP-004 results: Outfit engine, which clothes go together", "",
             (f"Model: {meta['model']}. Train: {meta['n_train_outfits']} outfits, "
              f"{meta['n_train_items']} items. Held out: {meta['n_test_outfits']} outfits "
              f"({meta['n_test_menswear_outfits']} menswear-friendly), {meta['n_test_items']} items."),
             ""]
    if not table.empty:
        t = table.assign(setup=table["variant"] + " / " + table["scorer"])
        for subset, title in (("menswear", "Menswear-friendly held-out outfits"),
                              ("all", "All held-out outfits")):
            sub = t[t["subset"] == subset].set_index("setup")
            lines += [f"## {title}", "",
                      sub[["pair_auc", "fitb_acc", "outfit_auc", "n_pairs", "n_fitb", "n_outfits"]]
                      .to_markdown(), ""]
        lines += [("Chance: pair AUC 0.5, FITB 0.25 (4 candidates of the same type), outfit AUC "
                   "0.5. Targets on the menswear subset: "
                   + ", ".join(f"{k} >= {v}" for k, v in TARGETS.items())), ""]
        men = t[t["subset"] == "menswear"]
        if not men.empty:
            best = men.sort_values("fitb_acc", ascending=False).iloc[0]
            met = all(best[k] >= v for k, v in TARGETS.items())
            lines += [(f"Best on menswear by FITB: **{best['setup']}** "
                       f"(pair AUC {best['pair_auc']}, FITB {best['fitb_acc']}, "
                       f"outfit AUC {best['outfit_auc']}). Targets met: {'yes' if met else 'no'}."), ""]
    if not by_group.empty:
        lines += ["## FITB accuracy by type of the hidden item (all held-out)", "",
                  by_group.to_markdown(), ""]
    lines += ["## Run details", "", "```", json.dumps(meta, indent=1), "```", ""]
    return "\n".join(lines)
