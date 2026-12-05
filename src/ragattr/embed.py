"""Sentence embeddings with a persistent cache.

The Shapley computations ask for the embedding of the same answer many times
(one answer per subset of passages). Every text is embedded once, kept in memory
and saved to data/cache/embeddings.pkl, so reruns are fast and give the same numbers.
"""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np

from . import config


class Embedder:
    """Wraps sentence-transformers all-MiniLM-L6-v2 (384 dims, CPU). Vectors are L2 normalised."""

    def __init__(self, model_name: str | None = None, cache_file: Path | None = None):
        p = config.params()["embedding"]
        local = config.ROOT / p["local_dir"]
        self.model_name = str(local) if local.exists() else (model_name or p["model"])
        self._model = None
        self.cache_file = cache_file if cache_file is not None else config.CACHE_DIR / "embeddings.pkl"
        self._cache: dict[str, np.ndarray] = {}
        self._dirty = False
        if self.cache_file and self.cache_file.exists():
            with open(self.cache_file, "rb") as f:
                self._cache = pickle.load(f)

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # heavy import, done lazily
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            vecs = self.model.encode(missing, batch_size=64, normalize_embeddings=True,
                                     show_progress_bar=False, convert_to_numpy=True)
            for t, v in zip(missing, vecs):
                self._cache[t] = v.astype(np.float32)
            self._dirty = True
        return np.stack([self._cache[t] for t in texts]) if texts else np.zeros((0, 384), np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]

    def save(self) -> None:
        if self._dirty and self.cache_file:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_file, "wb") as f:
                pickle.dump(self._cache, f)
            self._dirty = False


class HashEmbedder:
    """Tiny deterministic bag of words embedder used by the unit tests and CI (no model download)."""

    dim = 256

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, np.float32)
        for w in text.lower().replace(".", " ").replace(",", " ").replace("?", " ").split():
            h = int(hashlib.md5(w.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        return self._vec(text)

    def save(self) -> None:
        pass
