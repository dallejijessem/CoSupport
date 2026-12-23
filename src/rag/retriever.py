"""Recherche top-k dans l'index FAISS [REQ-C2-02, REQ-C2-03].

Règle de composition du résultat (simple et documentée) :
1. on prend les k documents les plus proches (cosinus), tous types confondus, en ignorant un document dont le
   passage (sujet + résolution) est identique à celui d'un document déjà retenu : des tickets résolus de la même
   façon n'apportent rien de plus à l'agent ni au SLM (sources diverses, prompt plus court) ;
2. si aucun article FAQ n'y figure, le meilleur article FAQ remplace le dernier document
   **à condition** que son score soit >= FAQ_MIN_SCORE (sinon la FAQ n'apporte rien : on ne force pas).
Ainsi l'agent voit la fiche de référence quand elle existe, et sinon les tickets résolus similaires.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np

from src.common.config import get_config
from src.rag import index as idx

FAQ_MIN_SCORE = 0.45      # score minimal pour garantir un article FAQ dans le top-k
_MAX_SCAN = 20000          # candidats lus avant déduplication / composition

_lock = threading.Lock()
_instance: "Retriever | None" = None


class Retriever:
    def __init__(self, directory: Path):
        import faiss

        self.directory = directory
        self.signature = _signature(directory)
        self.index = faiss.read_index(str(directory / idx.INDEX_FILE))
        self.docs: list[dict] = json.loads((directory / idx.DOCS_FILE).read_text(encoding="utf-8"))
        self.meta = idx.read_meta(directory) or {}

    def search(self, query: str, k: int | None = None, exclude_ids: set[str] | None = None) -> list[dict]:
        """Top-k documents : {"doc_id","type"(ticket|faq),"title","text","score"} (+ passage, topic, resolution).

        `exclude_ids` : documents à ignorer (évaluation : le ticket testé ne doit pas se retrouver lui-même).
        """
        from src.common.embeddings import encode

        k = k or get_config()["rag"]["top_k"]
        q = encode([query])
        n = min(self.index.ntotal, _MAX_SCAN)   # IndexFlatIP : parcours exhaustif peu coûteux (~6 000 vecteurs)
        scores, ids = self.index.search(q, n)
        hits, seen = [], set()
        for s, i in zip(scores[0], ids[0]):
            if i < 0:
                continue
            d = self.docs[i]
            if (exclude_ids and d["doc_id"] in exclude_ids) or d.get("passage") in seen:
                continue
            seen.add(d.get("passage"))
            hits.append({**d, "score": float(s)})
        top = hits[:k]
        if top and not any(h["type"] == "faq" for h in top):
            faq = next((h for h in hits[k:] if h["type"] == "faq"), None)
            if faq is None:  # FAQ hors des candidats lus : recherche dédiée sur les seuls articles
                faq = self._best_faq(q, exclude_ids)
            if faq is not None and faq["score"] >= FAQ_MIN_SCORE:
                top[-1] = faq
                top.sort(key=lambda h: -h["score"])
        return top

    def _best_faq(self, q: np.ndarray, exclude_ids: set[str] | None) -> dict | None:
        rows = [i for i, d in enumerate(self.docs) if d["type"] == "faq" and d["doc_id"] not in (exclude_ids or ())]
        if not rows:
            return None
        vecs = np.vstack([self.index.reconstruct(i) for i in rows])
        sims = vecs @ q[0]
        j = int(np.argmax(sims))
        return {**self.docs[rows[j]], "score": float(sims[j])}


def _signature(directory: Path) -> tuple:
    """Signature des fichiers d'index (mtime, taille) : sert à détecter une reconstruction."""
    out = []
    for name in (idx.INDEX_FILE, idx.DOCS_FILE):
        p = directory / name
        st = p.stat()
        out.append((st.st_mtime_ns, st.st_size))
    return tuple(out)


def get_retriever() -> Retriever:
    """Singleton ; recharge automatiquement si les fichiers de l'index ont changé (job reindex)."""
    global _instance
    directory = idx.index_dir()
    if not (directory / idx.INDEX_FILE).exists():
        raise FileNotFoundError(f"No index in {directory}: run `python -m src.rag.index`")
    with _lock:
        if _instance is None or _instance.directory != directory or _instance.signature != _signature(directory):
            _instance = Retriever(directory)
        return _instance
