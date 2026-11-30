"""Zero-shot attribute classification from image and prompt embeddings."""

from __future__ import annotations

import numpy as np

from xiemy.taxonomy import prompts_for


def label_embeddings(encoder, attribute: str) -> tuple[list[str], np.ndarray]:
    """One normalised embedding per label: the mean over its prompt templates."""
    prompts = prompts_for(attribute)
    labels = list(prompts)
    rows = []
    for label in labels:
        emb = encoder.encode_texts(prompts[label]).mean(axis=0)
        rows.append(emb / max(np.linalg.norm(emb), 1e-12))
    return labels, np.stack(rows)


def predict(image_emb: np.ndarray, labels: list[str], label_emb: np.ndarray) -> list[str]:
    """Pick the label whose embedding is most similar to each image embedding."""
    scores = image_emb @ label_emb.T
    return [labels[i] for i in scores.argmax(axis=1)]
