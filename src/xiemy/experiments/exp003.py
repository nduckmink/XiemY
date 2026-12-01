"""EXP-003: Style model, part 1. Do item embeddings group items by style, and can a few
likes and dislikes teach the system one person's taste?

Two questions, one embedding pass (FashionCLIP by default):

A. Embedding quality. For every test item, look at its K most similar test items and count how
   many share its style / category / colour / pattern / season ("precision@K"). Also cluster the
   items with k-means and compare the clusters with the true labels (NMI).
B. Preference learning. Simulated users have a hidden taste over item attributes. Each one gives a
   handful of likes and dislikes on training items; we build a tiny profile from those and rank the
   unseen test items. Score: how many of the top 10 the user would really like, and AUC.

Three embedding variants are compared:
- "base":   the raw FashionCLIP image embedding (512 numbers).
- "attr":   the probabilities from small attribute heads (the EXP-002 method) trained on the train
            split only, concatenated: category, colour, pattern, style (about 30 numbers).
- "hybrid": base and attr side by side, each scaled to length 1.

Run through scripts/run_exp003_style.py or notebooks/03-exp003-style-model-kaggle.ipynb.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from xiemy.experiments.exp002 import embed_streaming, split_train_test, train_probe

HEAD_ATTRIBUTES = ["category", "color", "pattern", "style"]
RETRIEVAL_LABELS = ["style", "category", "color", "pattern", "season"]  # season: never trained on
CLUSTER_LABELS = ["style", "category", "color"]
KS = (5, 10)


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


# ---------------------------------------------------------------------------------------------
# Embedding variants
# ---------------------------------------------------------------------------------------------


def attribute_embedding(df: pd.DataFrame, emb: np.ndarray, is_train: np.ndarray, seed: int = 42):
    """Train one small head per attribute on train rows, return probabilities for all rows."""
    blocks = []
    for attr in HEAD_ATTRIBUTES:
        has = df[attr].notna().values & is_train
        y = list(df.loc[has, attr])
        if len(set(y)) < 2:
            continue
        clf = train_probe(emb[has], y, seed)
        blocks.append(clf.predict_proba(emb))
    return _l2(np.concatenate(blocks, axis=1))


def build_variants(df: pd.DataFrame, emb: np.ndarray, is_train: np.ndarray, seed: int = 42):
    base = _l2(emb)
    attr = attribute_embedding(df, emb, is_train, seed)
    hybrid = _l2(np.concatenate([base, attr], axis=1))
    return {"base": base, "attr": attr, "hybrid": hybrid}


# ---------------------------------------------------------------------------------------------
# A. Embedding quality
# ---------------------------------------------------------------------------------------------


def precision_at_k(x: np.ndarray, labels: list, ks=KS) -> dict[int, float]:
    """Mean share of each item's K nearest neighbours (cosine, self excluded) with the same label."""
    lab = np.asarray(labels, dtype=object)
    sims = x @ x.T
    np.fill_diagonal(sims, -np.inf)
    kmax = min(max(ks), len(lab) - 1)
    nn = np.argpartition(-sims, kmax - 1, axis=1)[:, :kmax]
    order = np.take_along_axis(sims, nn, axis=1).argsort(axis=1)[:, ::-1]
    nn = np.take_along_axis(nn, order, axis=1)
    same = lab[nn] == lab[:, None]
    return {k: float(same[:, : min(k, kmax)].mean()) for k in ks}


def chance_precision(labels: list) -> float:
    """Expected precision@K if neighbours were picked at random."""
    p = pd.Series(labels).value_counts(normalize=True).values
    return float((p**2).sum())


def retrieval_table(df: pd.DataFrame, variants: dict, mask: np.ndarray) -> pd.DataFrame:
    rows = []
    for attr in RETRIEVAL_LABELS:
        if attr not in df:
            continue
        has = mask & df[attr].notna().values
        labels = list(df.loc[has, attr])
        if len(labels) < 20 or len(set(labels)) < 2:
            continue
        row = {"label": attr, "n_items": len(labels), "chance": round(chance_precision(labels), 4)}
        for name, x in variants.items():
            for k, v in precision_at_k(x[has], labels).items():
                row[f"{name}@{k}"] = round(v, 4)
        rows.append(row)
    return pd.DataFrame(rows)


def clustering_table(df: pd.DataFrame, variants: dict, mask: np.ndarray, seed: int = 42):
    from sklearn.cluster import KMeans
    from sklearn.metrics import normalized_mutual_info_score, silhouette_score

    rows = []
    for attr in CLUSTER_LABELS:
        has = mask & df[attr].notna().values
        labels = list(df.loc[has, attr])
        k = len(set(labels))
        if k < 2:
            continue
        row = {"label": attr, "n_items": len(labels), "n_clusters": k}
        for name, x in variants.items():
            km = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(x[has])
            row[f"{name}_nmi"] = round(float(normalized_mutual_info_score(labels, km.labels_)), 4)
            row[f"{name}_silhouette"] = round(
                float(silhouette_score(x[has], labels, metric="cosine")), 4
            )
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# B. Preference learning with simulated users
# ---------------------------------------------------------------------------------------------


@dataclass
class Persona:
    name: str
    weights: dict[str, dict[str, float]] = field(default_factory=dict)  # attribute -> label -> w
    description: str = ""


PERSONAS = [
    Persona("thanh-lich", {
        "style": {"formal": 2, "sporty": -2},
        "color": {"navy": 1, "black": 1, "grey": 1, "other": -1},
        "category": {"shirt": 1, "trousers": 1, "blazer": 1, "formal shoes": 1},
    }, "Thanh lịch: đồ formal, màu trầm, sơ mi, quần âu, giày tây"),
    Persona("nang-dong", {
        "style": {"sporty": 2, "formal": -2},
        "category": {"t-shirt": 1, "shorts": 1, "sneakers": 1, "sweatshirt": 1},
    }, "Năng động: đồ thể thao, áo thun, quần short, giày sneaker"),
    Persona("toi-gian", {
        "color": {"black": 1.5, "white": 1.5, "grey": 1.5, "navy": 1, "other": -2},
        "pattern": {"solid": 1, "printed": -1.5, "checked": -1},
    }, "Tối giản: đen, trắng, xám, navy, trơn; ghét màu sặc sỡ và hình in"),
    Persona("duong-pho", {
        "style": {"casual": 1, "formal": -1.5},
        "category": {"jeans": 1, "sneakers": 1, "sweatshirt": 1, "t-shirt": 1},
        "pattern": {"printed": 1},
    }, "Đường phố: casual, jeans, sneaker, áo nỉ, hình in"),
    Persona("tong-dat", {
        "color": {"beige": 2, "brown": 2, "olive": 2, "other": -1},
        "style": {"casual": 0.5},
    }, "Tông đất: be, nâu, olive"),
]


def random_personas(df: pd.DataFrame, n: int, seed: int = 42, n_rules: int = 4) -> list[Persona]:
    """Users whose taste is a few random likes and dislikes over attribute values."""
    rng = np.random.default_rng(seed)
    pool = [(a, v) for a in ("style", "color", "category") for v in sorted(df[a].dropna().unique())]
    out = []
    for i in range(n):
        weights: dict[str, dict[str, float]] = {}
        for j in rng.choice(len(pool), size=min(n_rules, len(pool)), replace=False):
            attr, val = pool[j]
            weights.setdefault(attr, {})[val] = float(rng.choice([-1, 1]) * rng.uniform(1, 2))
        out.append(Persona(f"random-{i:02d}", weights, "Sở thích ngẫu nhiên"))
    return out


def true_utility(df: pd.DataFrame, persona: Persona, noise: float, rng) -> np.ndarray:
    """Hidden score of every item for this user (labels only; the models never see it)."""
    u = np.zeros(len(df))
    for attr, w in persona.weights.items():
        u += df[attr].map(lambda v, w=w: w.get(v, 0.0) if v is not None else 0.0).fillna(0).values
    return u + rng.normal(0, noise, len(df))


def fit_profile(x_like: np.ndarray, x_dislike: np.ndarray, method: str):
    """Return a scoring function built from a few liked and disliked items."""
    if method == "centroid":  # "taste vector": average of likes minus average of dislikes
        v = x_like.mean(axis=0) - (x_dislike.mean(axis=0) if len(x_dislike) else 0)
        return lambda x: x @ v
    if method == "logreg":
        from sklearn.linear_model import LogisticRegression

        xs = np.concatenate([x_like, x_dislike])
        ys = np.r_[np.ones(len(x_like)), np.zeros(len(x_dislike))]
        clf = LogisticRegression(C=1.0, max_iter=1000).fit(xs, ys)
        return lambda x: clf.decision_function(x)
    raise ValueError(method)


def _auc(scores: np.ndarray, positive: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(positive, scores)) if 0 < positive.sum() < len(positive) else np.nan


def preference_table(
    df: pd.DataFrame,
    variants: dict,
    is_train: np.ndarray,
    personas: list[Persona],
    n_feedback=(1, 3, 5, 10),
    methods=("centroid", "logreg"),
    like_frac: float = 0.15,
    dislike_frac: float = 0.4,
    noise: float = 0.3,
    reps: int = 5,
    top_k: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """For each user and budget n: n likes + n dislikes from train items, rank the test items.

    An item is "really liked" when its hidden score is in the user's top like_frac;
    dislikes are drawn from the bottom dislike_frac.
    """
    rng = np.random.default_rng(seed)
    train_idx, test_idx = np.where(is_train)[0], np.where(~is_train)[0]
    rows = []
    for persona in personas:
        u = true_utility(df, persona, noise, rng)
        liked = u >= np.quantile(u, 1 - like_frac)
        disliked = u <= np.quantile(u, dislike_frac)
        pool_like = train_idx[liked[train_idx]]
        pool_dislike = train_idx[disliked[train_idx]]
        positive = liked[test_idx]
        for n in n_feedback:
            if len(pool_like) < n or len(pool_dislike) < n:
                continue
            for rep in range(reps):
                li = rng.choice(pool_like, n, replace=False)
                di = rng.choice(pool_dislike, n, replace=False)
                for name, x in variants.items():
                    for method in methods:
                        score_fn = fit_profile(x[li], x[di], method)
                        s = score_fn(x[test_idx])
                        top = np.argsort(-s)[:top_k]
                        rows.append({
                            "persona": persona.name, "n_likes": n, "n_dislikes": n, "rep": rep,
                            "variant": name, "method": method,
                            f"precision@{top_k}": float(positive[top].mean()),
                            "auc": _auc(s, positive),
                            "chance": float(positive.mean()),
                        })
    return pd.DataFrame(rows)


def summarise_preferences(pref: pd.DataFrame, top_k: int = 10) -> pd.DataFrame:
    col = f"precision@{top_k}"
    pref = pref.assign(kind=np.where(pref["persona"].str.startswith("random"), "random", "named"))
    return (pref.groupby(["kind", "variant", "method", "n_likes"])[[col, "auc", "chance"]]
            .mean().round(3).reset_index())


# ---------------------------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------------------------


def run(
    df: pd.DataFrame,
    model_key: str,
    out_dir: str | Path,
    encoder_factory: Callable | None = None,
    device: str = "auto",
    batch_size: int = 32,
    test_frac: float = 0.3,
    n_random_users: int = 40,
    reps: int = 5,
    seed: int = 42,
    emb: np.ndarray | None = None,
) -> dict[str, pd.DataFrame]:
    """Embed images (unless emb is given, aligned with df), then run parts A and B."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    timings = {}
    t0 = time.perf_counter()
    if emb is None:
        print(f"== Embedding {len(df)} images with {model_key}", flush=True)
        enc = encoder_factory(model_key, device)
        emb, ok, ips = embed_streaming(enc, list(df["image_path"]), batch_size)
        if not ok:
            raise RuntimeError("No images could be loaded. Check the dataset path.")
        df = df.iloc[ok].reset_index(drop=True)
        np.save(out / f"emb_{model_key}.npy", emb)
        timings["images_per_sec"] = round(ips, 1)
    timings["embed_sec"] = round(time.perf_counter() - t0, 1)

    is_test = split_train_test(df, test_frac, seed)
    is_train = ~is_test
    df.assign(is_test=is_test).to_csv(out / f"sample_{model_key}.csv", index=False)

    print("== Building embedding variants (base / attr / hybrid)", flush=True)
    variants = build_variants(df, emb, is_train, seed)

    print("== A. Embedding quality", flush=True)
    t1 = time.perf_counter()
    retrieval = retrieval_table(df, variants, is_test)
    clustering = clustering_table(df, variants, is_test, seed)
    timings["part_a_sec"] = round(time.perf_counter() - t1, 1)

    print("== B. Preference learning with simulated users", flush=True)
    t2 = time.perf_counter()
    personas = PERSONAS + random_personas(df, n_random_users, seed)
    pref = preference_table(df, variants, is_train, personas, reps=reps, seed=seed)
    pref_summary = summarise_preferences(pref)
    timings["part_b_sec"] = round(time.perf_counter() - t2, 1)

    retrieval.to_csv(out / "retrieval.csv", index=False)
    clustering.to_csv(out / "clustering.csv", index=False)
    pref.to_csv(out / "preference_runs.csv", index=False)
    pref_summary.to_csv(out / "preference.csv", index=False)
    (out / "personas.json").write_text(json.dumps(
        [{"name": p.name, "description": p.description, "weights": p.weights} for p in personas],
        ensure_ascii=False, indent=1))
    meta = {"model": model_key, "n_items": len(df), "n_train": int(is_train.sum()),
            "n_test": int(is_test.sum()), **timings}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    (out / "summary.md").write_text(summary_markdown(meta, retrieval, clustering, pref_summary))
    return {"retrieval": retrieval, "clustering": clustering, "preference": pref_summary}


def summary_markdown(meta, retrieval, clustering, pref_summary) -> str:
    lines = ["# EXP-003 results: Style model (embedding quality + preference learning)", "",
             (f"Model: {meta['model']}. Items: {meta['n_items']} "
              f"(train {meta['n_train']}, test {meta['n_test']})."), ""]
    if not retrieval.empty:
        lines += [("## A1. Nearest neighbours: share of the K most similar test items with the "
                   "same label (precision@K)"), "", retrieval.to_markdown(index=False), "",
                  ("`chance` = what random neighbours would give. `season` was never used to "
                   "train anything."), ""]
    if not clustering.empty:
        lines += ["## A2. Clustering (k-means with k = number of labels)", "",
                  clustering.to_markdown(index=False), "",
                  ("NMI: 0 = clusters unrelated to labels, 1 = clusters match labels exactly. "
                   "Silhouette: > 0 means items sit closer to their own label than to others."), ""]
    if not pref_summary.empty:
        p = pref_summary.copy()
        p["setup"] = p["variant"] + " / " + p["method"]
        for kind in ("named", "random"):
            sub = p[p["kind"] == kind]
            if sub.empty:
                continue
            title = "5 named personas" if kind == "named" else "random users"
            for metric in ("precision@10", "auc"):
                piv = sub.pivot(index="setup", columns="n_likes", values=metric)
                piv.columns = [f"{c}+{c}" for c in piv.columns]
                lines += [(f"## B. Preference learning, {title}: {metric} "
                           "(columns = likes + dislikes given)"), "", piv.to_markdown(), ""]
            lines += [f"Chance precision@10 for {title}: {sub['chance'].mean():.3f}", ""]
    lines += ["## Timing", "", "```", json.dumps(meta, indent=1), "```", ""]
    return "\n".join(lines)
