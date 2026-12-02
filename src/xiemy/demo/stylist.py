"""The outfit engine as one object, for the demo app (no UI code here, so it can be tested).

Design locked after EXP-009 to EXP-011:
1. EXP-007 filter (probability threshold) removes items that clearly do not fit the occasion.
2. Score = compatibility (EXP-004 pair-lr) + taste (onboarding swipes) + occasion fit (+ need).
3. Occasion fit starts from the direction learned from Polyvore outfit titles (EXP-010) where a
   model exists, otherwise from the occasion sentence, and moves towards outfits the user liked
   for that occasion (xiemy.outfit.feedback).
4. Every swipe is appended to a JSONL file: the first real occasion data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from xiemy.experiments.exp004 import build_variants
from xiemy.experiments.exp006 import engine_group
from xiemy.experiments.exp008 import NEEDS, OCCASIONS, zero_shot_scores
from xiemy.outfit.engine import (
    SCENARIO_BY_KEY,
    attribute_probs,
    diverse_top,
    missing_groups,
    pair_matrix,
    predict_attributes,
    rank_outfits,
    shopping_hint,
    taste_vector,
)
from xiemy.outfit.feedback import Swipe, append_swipes, context_vector, item_scores, load_swipes

THRESHOLD = 0.5  # EXP-007 filter threshold, chosen on a separate tuning set (EXP-007 to 011)
GROUPS = ("top", "bottom", "shoes", "outerwear", "skip")
GROUP_VI = {"top": "áo", "bottom": "quần", "shoes": "giày", "outerwear": "áo khoác",
            "skip": "bỏ qua"}
SLOTS = ("outerwear", "top", "bottom", "shoes")


_BG_SESSION = None


def remove_background(im: Image.Image) -> Image.Image:
    """Cut the item out (rembg, small u2netp model, ~5 MB, runs on CPU) and put it on white."""
    global _BG_SESSION
    from rembg import new_session, remove

    if _BG_SESSION is None:
        _BG_SESSION = new_session("u2netp")
    cut = remove(im.convert("RGB"), session=_BG_SESSION).convert("RGBA")
    box = cut.getchannel("A").point(lambda a: 255 if a > 20 else 0).getbbox()
    if box:  # crop to the item so it fills the frame like a shop photo
        cut = cut.crop(box)
    white = Image.new("RGB", cut.size, "white")
    white.paste(cut, mask=cut.getchannel("A"))
    return white


def load_photo(path, size: int = 448) -> Image.Image:
    """Phone photo -> RGB, upright (EXIF), padded to a white square like a shop photo."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((size, size))
    canvas = Image.new("RGB", (max(im.size),) * 2, "white")
    canvas.paste(im, ((canvas.width - im.width) // 2, (canvas.height - im.height) // 2))
    return canvas


@dataclass
class Wardrobe:
    paths: list[str] = field(default_factory=list)
    img: np.ndarray | None = None  # FashionCLIP image embeddings
    attrs: pd.DataFrame | None = None  # predicted category / colour / style (+ group)
    probs: dict | None = None

    def table(self) -> pd.DataFrame:
        if self.attrs is None:
            return pd.DataFrame(columns=["file", "group", "category", "color", "style"])
        cols = ["group", "category", "color", "style"]
        if "category_original" in self.attrs and (self.attrs["category_original"]
                                                  != self.attrs["category"]).any():
            cols.append("category_original")
        t = self.attrs[cols].copy()
        t.insert(0, "file", [Path(p).name for p in self.paths])
        return t


class Stylist:
    def __init__(self, encoder, heads: dict, scorer, occasion_models: dict | None = None,
                 data_dir: str | Path = "xiemy_demo", user: str = "me"):
        self.encoder, self.heads, self.scorer = encoder, heads, scorer
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.swipe_file = self.data_dir / "swipes.jsonl"
        self.user = user
        self.wardrobe = Wardrobe()
        self.taste: np.ndarray | None = None
        text = np.asarray(encoder.encode_texts([o.prompt for o in OCCASIONS]), np.float32)
        self.priors = {o.key: text[k] for k, o in enumerate(OCCASIONS)}
        self.prior_source = {o.key: "câu mô tả dịp" for o in OCCASIONS}
        for key, m in (occasion_models or {}).items():
            self.priors[key] = np.asarray(m.coef_[0], np.float32)
            self.prior_source[key] = "model học từ tên bộ đồ"
        self.need_emb = np.asarray(encoder.encode_texts([n.prompt for n in NEEDS]), np.float32)

    # -- wardrobe -------------------------------------------------------------------------------
    def _embed(self, paths: list[str], batch: int = 16) -> np.ndarray:
        embs = [np.asarray(self.encoder.encode_images([load_photo(p) for p in paths[i:i + batch]]),
                           np.float32) for i in range(0, len(paths), batch)]
        return np.concatenate(embs) if embs else np.zeros((0, 1), np.float32)

    def add_photos(self, paths: list[str], batch: int = 16,
                   remove_bg: bool = False) -> pd.DataFrame:
        """Embed and label new photos; copies are kept in data_dir/photos (uploads are temporary).

        remove_bg: cut the item out of the background first (the cut-out is what the engine
        uses). The prediction on the original photo is kept in `category_original`, so the two
        can be compared on real photos.
        """
        import shutil

        photo_dir = self.data_dir / "photos"
        photo_dir.mkdir(exist_ok=True)
        kept = []
        for p in map(Path, paths):
            dest, n = photo_dir / p.name, 1
            while dest.exists():
                dest, n = photo_dir / f"{p.stem}_{n}{p.suffix}", n + 1
            shutil.copy(p, dest)
            kept.append(str(dest))
        original = kept
        paths = kept
        if remove_bg:
            paths = []
            for p in map(Path, kept):
                cut = p.with_name(p.stem + "_nobg.png")
                remove_background(ImageOps.exif_transpose(Image.open(p))).save(cut)
                paths.append(str(cut))
        img = self._embed(paths, batch)
        attrs = predict_attributes(img, self.heads)
        attrs["group"] = attrs["category"].map(engine_group)
        attrs["category_original"] = (predict_attributes(self._embed(original, batch),
                                                         self.heads)["category"].values
                                      if remove_bg else attrs["category"].values)
        probs = attribute_probs(img, self.heads)
        w = self.wardrobe
        if w.img is None:
            w.paths, w.img, w.attrs, w.probs = paths, img, attrs, probs
        else:
            w.paths += paths
            w.img = np.concatenate([w.img, img])
            w.attrs = pd.concat([w.attrs, attrs], ignore_index=True)
            w.probs = {k: pd.concat([w.probs[k], probs[k]], ignore_index=True) for k in probs}
        self.save_wardrobe()
        return w.table()

    def set_groups(self, groups: list[str]) -> None:
        """The user's corrections of the predicted group (or "skip" to leave an item out)."""
        self.wardrobe.attrs["group"] = [g if g in GROUPS else "skip" for g in groups]
        self.save_wardrobe()

    def save_wardrobe(self) -> None:
        w = self.wardrobe
        if w.img is None:
            return
        np.save(self.data_dir / "wardrobe_emb.npy", w.img)
        w.attrs.assign(path=w.paths).to_csv(self.data_dir / "wardrobe.csv", index=False)

    def load_wardrobe(self) -> bool:
        csv, npy = self.data_dir / "wardrobe.csv", self.data_dir / "wardrobe_emb.npy"
        if not (csv.exists() and npy.exists()):
            return False
        t = pd.read_csv(csv)
        img = np.load(npy)
        self.wardrobe = Wardrobe(list(t.pop("path")), img, t, attribute_probs(img, self.heads))
        return True

    # -- taste (onboarding) ---------------------------------------------------------------------
    def set_taste(self, liked_img: np.ndarray, disliked_img: np.ndarray) -> None:
        xl = build_variants(liked_img, None, self.heads)["hybrid"] if len(liked_img) else None
        xd = (build_variants(disliked_img, None, self.heads)["hybrid"] if len(disliked_img)
              else np.zeros((0, 1)))
        self.taste = None if xl is None else taste_vector(xl, xd)

    # -- suggestions ----------------------------------------------------------------------------
    def occasion_vector(self, occasion: str) -> tuple[np.ndarray, int]:
        sw = [s for s in load_swipes(self.swipe_file) if s.context == occasion
              and s.user == self.user and s.items]
        emb = self._emb_by_id()
        liked = [emb[i] for s in sw if s.liked for i in s.items if i in emb]
        disliked = [emb[i] for s in sw if not s.liked for i in s.items if i in emb]
        v = context_vector(self.priors[occasion], np.array(liked), np.array(disliked), len(sw))
        return v, len(sw)

    def _emb_by_id(self) -> dict[str, np.ndarray]:
        w = self.wardrobe
        return {} if w.img is None else {Path(p).name: e for p, e in zip(w.paths, w.img)}

    def suggest(self, occasion: str, need: str | None = None, k: int = 3) -> dict:
        w = self.wardrobe
        sc = SCENARIO_BY_KEY[occasion]
        if w.img is None or not len(w.img):
            return {"outfits": [], "missing": [], "hint": "", "n_swipes": 0}
        use = (w.attrs["group"] != "skip").values
        idx = np.flatnonzero(use)
        img, attrs = w.img[idx], w.attrs.iloc[idx].reset_index(drop=True)
        probs = {a: p.iloc[idx].reset_index(drop=True) for a, p in w.probs.items()}
        groups = attrs["group"].values
        x = build_variants(img, None, self.heads)["hybrid"]
        v, n = self.occasion_vector(occasion)
        need_score = None
        if need:
            j = [nd.key for nd in NEEDS].index(need)
            need_score = zero_shot_scores(img, self.need_emb[j:j + 1])[:, 0]
        r = rank_outfits(x, groups, attrs, self.scorer, taste=self.taste, scenario=sc,
                         pm=pair_matrix(self.scorer, x, groups), probs=probs,
                         threshold=THRESHOLD, occasion=item_scores(img, v), need=need_score)
        allowed = sc.item_allowed(attrs, probs, THRESHOLD)
        missing = missing_groups(groups, allowed, sc)
        outfits = []
        if len(r):
            for _, row in diverse_top(r, k).iterrows():
                outfits.append([w.paths[idx[int(row[s])]] for s in SLOTS if row[s] >= 0])
        return {"outfits": outfits, "missing": missing, "hint": shopping_hint(missing, sc),
                "n_swipes": n, "prior": self.prior_source[occasion]}

    def swipe(self, occasion: str, outfit_paths: list[str], liked: bool,
              need: str = "") -> None:
        append_swipes(self.swipe_file, [Swipe(self.user, occasion,
                                              [Path(p).name for p in outfit_paths], liked, need)])


def onboarding_cards(catalog: pd.DataFrame, n: int = 20, seed: int = 42) -> list[list[str]]:
    """n sample outfits (top, bottom, shoes) from a shop catalog, for the taste swipes."""
    rng = np.random.default_rng(seed)
    pools = {g: catalog.loc[catalog["group"] == g, "image_path"].values
             for g in ("top", "bottom", "shoes")}
    return [[str(rng.choice(pools[g])) for g in ("top", "bottom", "shoes")] for _ in range(n)]


def outfit_strip(paths: list[str], h: int = 220) -> Image.Image:
    """Items side by side on white, for showing an outfit as one picture."""
    ims = []
    for p in paths:
        im = load_photo(p, size=h)
        ims.append(im.resize((h, h)))
    strip = Image.new("RGB", (max(1, len(ims)) * (h + 8), h + 8), "white")
    for i, im in enumerate(ims):
        strip.paste(im, (4 + i * (h + 8), 4))
    return strip
