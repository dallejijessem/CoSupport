"""Construction de l'index vectoriel du RAG [REQ-C2-02].

Corpus indexé (ADR-02 : FAISS IndexFlatIP, embeddings sentence-transformers normalisés -> cosinus) :
- tickets historiques résolus (table `tickets`, statut `resolu` avec résolution ; repli : data/raw/tickets_historiques.csv) ;
- articles FAQ/KB (table `faq_articles` : sources `initial` + `valide` ; repli : data/raw/faq.csv).

Fichiers produits dans models/index/ :
- index.faiss : index FAISS (une ligne par document, même ordre que docs.json) ;
- docs.json   : métadonnées des documents (doc_id, type, title, text, passage, topic, resolution) ;
- meta.json   : nombre de documents, horodatage de construction, origine des données.

Usage : python -m src.rag.index
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import data_path, get_config, path

log = logging.getLogger(__name__)

INDEX_FILE, DOCS_FILE, META_FILE = "index.faiss", "docs.json", "meta.json"
PASSAGE_MAX_CHARS = 400   # extrait stocké avec la suggestion (REQ-C2-03) et utilisé pour le grounding (ADR-13)


def index_dir() -> Path:
    """Dossier de l'index (surchargé par monkeypatch dans les tests)."""
    return path("index_dir")


def _clean(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return str(v).strip()


# ---------------------------------------------------------------------------
# Chargement des corpus (DB d'abord, CSV en repli)
# ---------------------------------------------------------------------------
def _load_tickets_db() -> pd.DataFrame:
    from src.common.db import Ticket, session_scope

    with session_scope() as s:
        rows = (s.query(Ticket.id, Ticket.subject, Ticket.text, Ticket.resolution, Ticket.topic, Ticket.true_category)
                .filter(Ticket.status == "resolu", Ticket.resolution.isnot(None)).all())
    return pd.DataFrame(rows, columns=["id", "subject", "text", "resolution", "topic", "true_category"])


def _load_faq_db() -> pd.DataFrame:
    from src.common.db import FaqArticle, session_scope

    with session_scope() as s:
        rows = s.query(FaqArticle.id, FaqArticle.title, FaqArticle.content, FaqArticle.topic, FaqArticle.source).all()
    return pd.DataFrame(rows, columns=["id", "title", "content", "topic", "source"])


def load_tickets() -> tuple[pd.DataFrame, str]:
    """Tickets résolus : base de données si non vide, sinon CSV historique."""
    try:
        df = _load_tickets_db()
        if len(df):
            return df, "db"
    except Exception as e:  # base injoignable -> repli explicite
        log.warning("Tickets : base indisponible (%s), repli CSV", e)
    df = pd.read_csv(data_path("raw", "tickets_historiques.csv"))
    df = df[df["resolution"].notna()]
    if "status" in df.columns:
        df = df[df["status"] == "resolu"]
    return df, "csv"


def load_faq() -> tuple[pd.DataFrame, str]:
    """Articles FAQ : base (initial + valide) si non vide, sinon CSV."""
    try:
        df = _load_faq_db()
        if len(df):
            return df, "db"
    except Exception as e:
        log.warning("FAQ : base indisponible (%s), repli CSV", e)
    df = pd.read_csv(data_path("raw", "faq.csv"))
    df["source"] = "initial"
    return df, "csv"


def seed_faq_from_csv(session) -> int:
    """Insère les articles de data/raw/faq.csv absents de la table faq_articles (source='initial').

    Retourne le nombre d'articles insérés [REQ-C2-02].
    """
    from src.common.db import FaqArticle

    df = pd.read_csv(data_path("raw", "faq.csv"))
    existing = {r[0] for r in session.query(FaqArticle.id).all()}
    n = 0
    for r in df.itertuples(index=False):
        if r.id in existing:
            continue
        session.add(FaqArticle(id=r.id, title=r.title, content=r.content,
                               topic=_clean(getattr(r, "topic", None)) or None, source="initial"))
        n += 1
    session.flush()
    return n


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------
def ticket_docs(df: pd.DataFrame) -> list[dict]:
    docs = []
    for r in df.itertuples(index=False):
        subject, text, res = _clean(r.subject), _clean(r.text), _clean(r.resolution)
        title = subject or text[:60]
        docs.append(dict(
            doc_id=str(r.id), type="ticket", title=title,
            text=f"{subject}\n{text}\nRésolution : {res}".strip(),
            # passage compact (problème + résolution) : montré à l'agent, envoyé au SLM, base du grounding
            passage=f"{title} — Résolution : {res}"[:PASSAGE_MAX_CHARS],
            resolution=res, topic=_clean(getattr(r, "topic", None)) or None,
        ))
    return docs


def faq_docs(df: pd.DataFrame) -> list[dict]:
    docs = []
    for r in df.itertuples(index=False):
        title, content = _clean(r.title), _clean(r.content)
        # la partie « Solution : » sert de réponse extractive de repli (generator.py)
        sol = content.split("Solution :", 1)[1].strip() if "Solution :" in content else content
        docs.append(dict(
            doc_id=str(r.id), type="faq", title=title, text=f"{title}\n{content}",
            passage=f"{title} — {content}"[:PASSAGE_MAX_CHARS],
            resolution=sol, topic=_clean(getattr(r, "topic", None)) or None,
            faq_source=_clean(getattr(r, "source", None)) or "initial",
        ))
    return docs


def write_index(docs: list[dict], out_dir: Path, extra_meta: dict | None = None) -> dict:
    """Encode les documents, écrit index.faiss + docs.json + meta.json."""
    import faiss

    from src.common.embeddings import encode

    out_dir.mkdir(parents=True, exist_ok=True)
    emb = encode([d["text"] for d in docs])
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    # écriture atomique : fichiers temporaires puis remplacement (le retriever recharge sur changement)
    tmp_idx, tmp_docs = out_dir / (INDEX_FILE + ".tmp"), out_dir / (DOCS_FILE + ".tmp")
    faiss.write_index(index, str(tmp_idx))
    tmp_docs.write_text(json.dumps(docs, ensure_ascii=False), encoding="utf-8")
    tmp_docs.replace(out_dir / DOCS_FILE)
    tmp_idx.replace(out_dir / INDEX_FILE)
    meta = dict(
        n_tickets=sum(d["type"] == "ticket" for d in docs),
        n_faq=sum(d["type"] == "faq" for d in docs),
        n_faq_valide=sum(d.get("faq_source") == "valide" for d in docs),
        built_at=datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds"),
        embedding_model=get_config()["embeddings"]["model"],
        **(extra_meta or {}),
    )
    (out_dir / META_FILE).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def read_meta(out_dir: Path | None = None) -> dict | None:
    p = (out_dir or index_dir()) / META_FILE
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def build_index() -> dict:
    """Construit l'index FAISS tickets résolus + FAQ [REQ-C2-02]. Retourne {"n_tickets", "n_faq", ...}."""
    tickets, src_t = load_tickets()
    faq, src_f = load_faq()
    docs = ticket_docs(tickets) + faq_docs(faq)
    meta = write_index(docs, index_dir(), dict(tickets_source=src_t, faq_source=src_f))
    log.info("Index construit : %s", meta)
    return meta


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    print(json.dumps(build_index(), ensure_ascii=False, indent=2))
