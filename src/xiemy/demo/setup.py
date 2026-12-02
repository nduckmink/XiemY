"""Build everything the demo needs from the files earlier experiments left on Drive."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from xiemy.demo.stylist import Stylist, load_photo, onboarding_cards
from xiemy.experiments.exp005 import load_exp004, train_compat
from xiemy.experiments.exp006 import load_catalog
from xiemy.experiments.exp008 import (
    _polyvore_rows,
    find_outfit_titles,
    load_titles,
    train_occasion_models,
)


def build(exp004_dir, heads_path, fpi_root, data_dir, encoder, titles_path=None,
          n_cards: int = 20, seed: int = 42):
    heads = json.loads(Path(heads_path).read_text())
    print("Compatibility model from EXP-004 ...", flush=True)
    items, xp, _ = load_exp004(exp004_dir, heads)
    scorer = train_compat(items, xp, seed)
    models = {}
    tpath = find_outfit_titles(titles_path) if titles_path else None
    if tpath is not None:
        print("Occasion models from Polyvore outfit titles ...", flush=True)
        pv_img = np.load(Path(exp004_dir) / "emb_image.npy")[_polyvore_rows(exp004_dir, heads)]
        models, _ = train_occasion_models(items, pv_img, load_titles(tpath), seed)
        print(f"  learned: {sorted(models)}", flush=True)
    stylist = Stylist(encoder, heads, scorer, models, data_dir)
    if stylist.load_wardrobe():
        print(f"Loaded saved wardrobe: {len(stylist.wardrobe.paths)} items", flush=True)
    print("Sample outfits for the taste swipes ...", flush=True)
    cards = onboarding_cards(load_catalog(fpi_root), n_cards, seed)
    card_emb = [np.asarray(encoder.encode_images([load_photo(p) for p in c]), np.float32)
                for c in cards]
    return stylist, cards, card_emb
