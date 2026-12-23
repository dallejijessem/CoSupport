"""Questions récurrentes mal couvertes -> brouillons d'articles FAQ validés par un humain [REQ-C2-04, ADR-14].

Règle de « mauvaise couverture » :
1. tickets récents (statut ouvert/en_revue, sources flux/démo ; repli : tous les tickets non historiques) ;
2. un ticket est **mal couvert** si sa similarité cosinus maximale avec un article FAQ (initial + validé)
   est < `rag.faq_gap.kb_similarity_threshold` (0,55). Chaque article est comparé par fragments (titre, chaque
   symptôme, solution) et on garde le maximum : comparer un ticket court à l'article entier dilue la similarité
   (mesuré sur le flux de démo : 25 % des tickets couverts passaient sous 0,55 avec l'article entier, 6 % avec
   les fragments, contre 63 % des tickets des sujets réellement absents de la FAQ) ;
3. les tickets mal couverts sont regroupés par HDBSCAN (`min_cluster_size` = récurrence minimale, 5) ;
   le bruit HDBSCAN (-1) est ignoré ;
4. un groupe ≥ min_cluster_size dont le centroïde n'est pas déjà proche (cos ≥ DUP_THRESHOLD) d'un candidat
   en attente ou validé donne un brouillon (titre + contenu) rédigé par le SLM à partir des questions
   du groupe et des résolutions des tickets résolus les plus proches (gabarit de repli si Ollama est absent) ;
5. le brouillon entre dans la file de validation FAQ (`FaqCandidate`, statut en_attente).
Aucun article n'est publié sans validation humaine (`validate_candidate`). La ré-indexation est faite par
le job/DAG `reindex` : `needs_reindex()` indique si un article validé est plus récent que l'index.
"""
from __future__ import annotations

import logging
import re
import threading
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.common.config import get_config

log = logging.getLogger(__name__)
# Une seule détection à la fois dans le processus API : l'endpoint /faq/detect et le job Airflow faq_gaps
# pouvaient tourner en même temps et créer deux fois les mêmes brouillons (aucun ne voyait ceux de l'autre).
_DETECT_LOCK = threading.Lock()

DUP_THRESHOLD = 0.85        # centroïde déjà couvert par un candidat existant
MAX_RECENT = 1000           # tickets récents examinés au plus
N_SAMPLE_QUESTIONS = 5
N_RESOLUTIONS = 3


# ---------------------------------------------------------------------------
# Règle (fonction pure, testable sur embeddings synthétiques)
# ---------------------------------------------------------------------------
def poorly_covered_clusters(ticket_emb: np.ndarray, faq_emb: np.ndarray, threshold: float | None = None,
                            min_cluster_size: int | None = None) -> tuple[np.ndarray, list[np.ndarray]]:
    """Retourne (max_sim par ticket, [indices des tickets de chaque groupe mal couvert])."""
    from sklearn.cluster import HDBSCAN

    g = get_config()["rag"]["faq_gap"]
    threshold = g["kb_similarity_threshold"] if threshold is None else threshold
    mcs = min_cluster_size or g["min_cluster_size"]
    max_sim = (ticket_emb @ faq_emb.T).max(axis=1) if len(faq_emb) else np.zeros(len(ticket_emb))
    poor = np.where(max_sim < threshold)[0]
    if len(poor) < mcs:
        return max_sim, []
    labels = HDBSCAN(min_cluster_size=mcs, metric="euclidean").fit(ticket_emb[poor]).labels_
    if (labels < 0).all():
        # HDBSCAN ne renvoie pas de groupe unique par défaut : un seul thème récurrent serait perdu
        labels = HDBSCAN(min_cluster_size=mcs, metric="euclidean", allow_single_cluster=True).fit(ticket_emb[poor]).labels_
    clusters = [poor[labels == c] for c in sorted(set(labels) - {-1})]
    return max_sim, [c for c in clusters if len(c) >= mcs]


# ---------------------------------------------------------------------------
# Données
# ---------------------------------------------------------------------------
def _recent_tickets(session) -> list[dict]:
    from src.common.db import Ticket

    q = (session.query(Ticket).filter(Ticket.status.in_(["ouvert", "en_revue"]), Ticket.source.in_(["flux", "demo"]))
         .order_by(Ticket.created_at.desc()).limit(MAX_RECENT))
    rows = q.all()
    if not rows:
        rows = (session.query(Ticket).filter(Ticket.source != "historique")
                .order_by(Ticket.created_at.desc()).limit(MAX_RECENT).all())
    return [dict(ticket_id=t.id, text=f"{t.subject or ''}\n{t.text}".strip()) for t in rows]


def faq_chunks(articles: list[dict]) -> list[str]:
    """Fragments d'articles FAQ : titre, chaque symptôme / phrase, solution (règle de couverture ADR-14)."""
    out = []
    for a in articles:
        out.append(a["title"])
        parts = re.split(r"[;\n]|(?<=[.!?])\s+|Symptômes fréquents\s*:|Solution\s*:", a["content"])
        out += [p.strip() for p in parts if len(p.split()) >= 3]
    return out


def _faq_articles(session) -> list[dict]:
    from src.common.db import FaqArticle

    rows = session.query(FaqArticle).all()
    if rows:
        return [dict(id=a.id, title=a.title, content=a.content) for a in rows]
    from src.common.config import data_path

    df = pd.read_csv(data_path("raw", "faq.csv"))
    return [dict(id=r.id, title=r.title, content=r.content) for r in df.itertuples(index=False)]


def _existing_centroids(session) -> np.ndarray:
    from src.common.db import FaqCandidate
    from src.common.embeddings import encode

    cents = []
    for c in session.query(FaqCandidate).filter(FaqCandidate.status.in_(["en_attente", "validee"])).all():
        texts = [q["text"] for q in (c.questions or []) if q.get("text")]
        if texts:
            v = encode(texts).mean(axis=0)
            cents.append(v / (np.linalg.norm(v) + 1e-9))
    return np.vstack(cents) if cents else np.zeros((0, 384), dtype=np.float32)


# ---------------------------------------------------------------------------
# Brouillon
# ---------------------------------------------------------------------------
def _similar_resolutions(query: str) -> list[str]:
    try:
        from src.rag.retriever import get_retriever

        hits = get_retriever().search(query, k=8)
    except Exception as e:  # index absent : brouillon sans résolutions
        log.warning("Recherche indisponible pour le brouillon FAQ (%s)", e)
        return []
    out = []
    for h in hits:
        r = (h.get("resolution") or "").strip()
        if h["type"] == "ticket" and r and r not in out:
            out.append(r)
    return out[:N_RESOLUTIONS]


def _draft_prompt(questions: list[str], resolutions: list[str]) -> str:
    q = "\n".join(f"- {x[:200]}" for x in questions)
    r = "\n".join(f"- {x[:300]}" for x in resolutions) or "- (aucune résolution similaire)"
    return ("Tu rédiges un article de FAQ pour le support technique, en français. Appuie-toi UNIQUEMENT sur les "
            "résolutions ci-dessous. Format exact :\nTITRE : <titre court>\nCONTENU : <symptômes puis solution "
            f"en 2 à 5 phrases>\n\nQuestions fréquentes des clients :\n{q}\n\nRésolutions de tickets similaires :\n{r}\n")


def _template_draft(questions: list[str], resolutions: list[str]) -> tuple[str, str]:
    title = re.sub(r"\s+", " ", questions[0].split("\n")[0]).strip()[:120] or "Question récurrente"
    content = ("Symptômes fréquents : " + " ; ".join(q.replace("\n", " ")[:150] for q in questions[:3]) + ".\n"
               "Solution : " + (" ".join(resolutions[:2]) if resolutions else
                                "à compléter par l'agent (aucune résolution similaire trouvée)."))
    return f"{title} : que faire ?", content


def draft_article(questions: list[str], resolutions: list[str]) -> tuple[str, str, str]:
    """(titre, contenu, modèle) : SLM si disponible, sinon gabarit de repli explicite."""
    from src.rag.generator import FALLBACK_MODEL, generate

    gen = generate(_draft_prompt(questions, resolutions), max_tokens=250)
    if gen["model"] != FALLBACK_MODEL:
        m = re.search(r"TITRE\s*:\s*(.+?)\s*\n+\s*CONTENU\s*:\s*(.+)", gen["text"], re.S | re.I)
        if m:
            return m.group(1).strip(" *#")[:300], m.group(2).strip(), gen["model"]
        if gen["text"].strip():
            t, _ = _template_draft(questions, resolutions)
            return t, gen["text"].strip(), gen["model"]
    t, c = _template_draft(questions, resolutions)
    return t, c, FALLBACK_MODEL


# ---------------------------------------------------------------------------
# API du module (docs/CONTRACTS.md)
# ---------------------------------------------------------------------------
def detect_faq_gaps(session, texts: list[dict] | None = None) -> list:
    """Crée les FaqCandidate des groupes de questions récurrentes mal couvertes [REQ-C2-04].

    `texts` (optionnel, évaluation) : [{"ticket_id", "text"}] à la place des tickets récents de la base.
    Sérialisée par un verrou : une détection lancée pendant une autre attend puis ignore les sujets déjà proposés.
    """
    with _DETECT_LOCK:
        return _detect_faq_gaps(session, texts)


def _detect_faq_gaps(session, texts: list[dict] | None = None) -> list:
    """Crée les FaqCandidate des groupes de questions récurrentes mal couvertes.

    `texts` (optionnel, évaluation) : [{"ticket_id", "text"}] à la place des tickets récents de la base.
    """
    from src.common.db import FaqCandidate
    from src.common.embeddings import encode

    g = get_config()["rag"]["faq_gap"]
    tickets = texts if texts is not None else _recent_tickets(session)
    tickets = [t for t in tickets if t.get("text")]
    faq = _faq_articles(session)
    if len(tickets) < g["min_cluster_size"]:
        return []
    t_emb = encode([t["text"] for t in tickets])
    f_emb = encode(faq_chunks(faq))
    max_sim, clusters = poorly_covered_clusters(t_emb, f_emb)
    existing = _existing_centroids(session)
    created = []
    for members in clusters:
        cent = t_emb[members].mean(axis=0)
        cent /= np.linalg.norm(cent) + 1e-9
        if len(existing) and float((existing @ cent).max()) >= DUP_THRESHOLD:
            continue
        order = members[np.argsort(-(t_emb[members] @ cent))]   # questions les plus centrales d'abord
        sample = [tickets[i]["text"] for i in order[:N_SAMPLE_QUESTIONS]]
        title, content, model = draft_article(sample, _similar_resolutions(sample[0]))
        cand = FaqCandidate(
            questions=[dict(ticket_id=tickets[i]["ticket_id"], text=tickets[i]["text"][:500]) for i in order],
            n_questions=int(len(members)), max_kb_similarity=round(float(max_sim[members].max()), 4),
            draft_title=title, draft_content=content, status="en_attente",
        )
        session.add(cand)
        created.append(cand)
        existing = np.vstack([existing, cent[None, :]])
        log.info("FAQ candidate: %s (%d questions, model %s)", title, len(members), model)
    session.flush()
    session.commit()   # visible tout de suite par la détection suivante (anti-doublon)
    return created


def _next_validated_id(session) -> str:
    from src.common.db import FaqArticle

    nums = [int(m.group(1)) for (i,) in session.query(FaqArticle.id).filter(FaqArticle.id.like("KBV%")).all()
            if (m := re.match(r"KBV(\d+)$", i))]
    return f"KBV{(max(nums) + 1) if nums else 1:03d}"


def validate_candidate(session, candidate_id: int, agent: str, approve: bool, title: str | None = None,
                       content: str | None = None) -> None:
    """Validation humaine d'un brouillon : approuvé -> FaqArticle(source='valide'), sinon rejeté [REQ-C2-04]."""
    from src.common.db import FaqArticle, FaqCandidate

    cand = session.get(FaqCandidate, candidate_id)
    if cand is None:
        raise KeyError(f"Unknown FAQ candidate: {candidate_id}")
    if cand.status != "en_attente":
        raise ValueError(f"Candidate {candidate_id} already handled ({cand.status})")
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    if approve:
        cand.draft_title = title or cand.draft_title
        cand.draft_content = content or cand.draft_content
        session.add(FaqArticle(id=_next_validated_id(session), title=cand.draft_title, content=cand.draft_content,
                               topic=None, source="valide", created_at=now))
        cand.status = "validee"
    else:
        cand.status = "rejetee"
    cand.validator, cand.validated_at = agent, now
    session.flush()


def needs_reindex(session=None) -> bool:
    """Vrai si un article validé est plus récent que l'index (ou si l'index est absent)."""
    from sqlalchemy import func

    from src.common.db import FaqArticle, session_scope
    from src.rag.index import read_meta

    meta = read_meta()
    if not meta:
        return True
    built = datetime.fromisoformat(meta["built_at"])

    def _latest(s):
        return s.query(func.max(FaqArticle.created_at)).filter(FaqArticle.source == "valide").scalar()

    if session is not None:
        latest = _latest(session)
    else:
        with session_scope() as s:
            latest = _latest(s)
    return latest is not None and latest > built
