"""Small image-text embedding models (CLIP / SigLIP family) behind one interface.

Every encoder returns L2-normalised numpy arrays, so cosine similarity is a dot product.
Heavy imports (torch, transformers, open_clip) happen lazily inside the classes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ModelSpec:
    key: str
    backend: str  # "transformers" or "open_clip"
    model_id: str
    family: str  # "general" or "fashion"
    approx_params_m: int


MODELS: dict[str, ModelSpec] = {
    "clip-b32": ModelSpec("clip-b32", "transformers", "openai/clip-vit-base-patch32", "general", 150),
    "siglip2-base": ModelSpec(
        "siglip2-base", "transformers", "google/siglip2-base-patch16-224", "general", 375
    ),
    "fashion-clip": ModelSpec(
        "fashion-clip", "transformers", "patrickjohncyh/fashion-clip", "fashion", 150
    ),
    "marqo-fashionsiglip": ModelSpec(
        "marqo-fashionsiglip", "open_clip", "hf-hub:Marqo/marqo-fashionSigLIP", "fashion", 200
    ),
}


def _normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


def pick_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class Encoder:
    spec: ModelSpec

    def encode_images(self, images: Sequence) -> np.ndarray:  # PIL images
        raise NotImplementedError

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError


class TransformersEncoder(Encoder):
    def __init__(self, spec: ModelSpec, device: str = "auto", model=None, processor=None):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.spec = spec
        self.device = pick_device(device)
        self.model = (model or AutoModel.from_pretrained(spec.model_id)).to(self.device).eval()
        self.processor = processor or AutoProcessor.from_pretrained(spec.model_id)
        self.is_siglip = "siglip" in type(self.model).__name__.lower()
        self._torch = torch

    @staticmethod
    def _features(out):
        # transformers >= 5 returns a ModelOutput; the projected embedding is pooler_output.
        return getattr(out, "pooler_output", out)

    def encode_images(self, images):
        with self._torch.no_grad():
            inputs = self.processor(images=list(images), return_tensors="pt").to(self.device)
            feats = self._features(self.model.get_image_features(**inputs))
        return _normalise(feats.float().cpu().numpy())

    def encode_texts(self, texts):
        if self.is_siglip:
            kwargs = {"padding": "max_length", "max_length": 64}
        else:  # CLIP text towers take at most 77 tokens; newer tokenizers do not cap by default
            cfg = getattr(getattr(self.model, "config", None), "text_config", None)
            kwargs = {"padding": True, "max_length": getattr(cfg, "max_position_embeddings", 77)}
        with self._torch.no_grad():
            inputs = self.processor(
                text=list(texts), truncation=True, return_tensors="pt", **kwargs
            ).to(self.device)
            feats = self._features(self.model.get_text_features(**inputs))
        return _normalise(feats.float().cpu().numpy())


class OpenClipEncoder(Encoder):
    def __init__(self, spec: ModelSpec, device: str = "auto"):
        import open_clip
        import torch

        self.spec = spec
        self.device = pick_device(device)
        model, _, preprocess = open_clip.create_model_and_transforms(spec.model_id)
        self.model = model.to(self.device).eval()
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(spec.model_id)
        self._torch = torch

    def encode_images(self, images):
        with self._torch.no_grad():
            batch = self._torch.stack([self.preprocess(im) for im in images]).to(self.device)
            feats = self.model.encode_image(batch)
        return _normalise(feats.float().cpu().numpy())

    def encode_texts(self, texts):
        with self._torch.no_grad():
            tokens = self.tokenizer(list(texts)).to(self.device)
            feats = self.model.encode_text(tokens)
        return _normalise(feats.float().cpu().numpy())


def load_encoder(key: str, device: str = "auto") -> Encoder:
    spec = MODELS[key]
    if spec.backend == "transformers":
        return TransformersEncoder(spec, device)
    if spec.backend == "open_clip":
        return OpenClipEncoder(spec, device)
    raise ValueError(spec.backend)
