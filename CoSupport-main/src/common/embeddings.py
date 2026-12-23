"""Embeddings sentence-transformers partagés par C2 (RAG), C3 (anomalies) et la dérive (REQ-D-01)."""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from .config import get_config, path


@lru_cache(maxsize=1)
def get_model():
    from sentence_transformers import SentenceTransformer

    os.environ.setdefault("HF_HOME", str(path("hf_cache")))
    return SentenceTransformer(get_config()["embeddings"]["model"], cache_folder=str(path("hf_cache")), device="cpu")


def encode(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Encode une liste de textes -> matrice (n, d) normalisée L2 (cosinus = produit scalaire)."""
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    emb = get_model().encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(emb, dtype=np.float32)
