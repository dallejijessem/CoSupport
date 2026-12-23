"""Schéma de la base (PostgreSQL partagé app + Airflow ; SQLite possible pour les tests).

Tables et exigences couvertes :
- tickets, predictions ............ REQ-C1-01..04
- corrections, model_versions ..... REQ-D-02
- suggestions, adoption ........... REQ-C2-03, REQ-D-03
- faq_articles, faq_candidates .... REQ-C2-02, REQ-C2-04
- alerts .......................... REQ-C3-02, REQ-D-04
- drift_runs ...................... REQ-D-01, REQ-C3-03, LIV-03
- teams ........................... REQ-C1-03, REQ-C1-04
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from functools import lru_cache
from typing import Iterator

from sqlalchemy import (
    JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from .config import get_config


class Base(DeclarativeBase):
    pass


class Team(Base):
    __tablename__ = "teams"
    name: Mapped[str] = mapped_column(String(80), primary_key=True)
    category: Mapped[str] = mapped_column(String(40))
    capacity: Mapped[int] = mapped_column(Integer, default=15)
    # Charge ajoutée manuellement (démo REQ-C1-04 : « la charge d'une équipe augmente »)
    load_offset: Mapped[int] = mapped_column(Integer, default=0)


class Ticket(Base):
    __tablename__ = "tickets"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    subject: Mapped[str | None] = mapped_column(String(300), nullable=True)
    text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, index=True)          # horodatage simulé
    ingested_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    source: Mapped[str] = mapped_column(String(20), default="flux")            # historique | flux | demo
    status: Mapped[str] = mapped_column(String(20), default="ouvert")          # ouvert | en_revue | resolu
    resolution: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Vérité terrain (jeu synthétique) : sert uniquement à l'évaluation
    true_category: Mapped[str | None] = mapped_column(String(40), nullable=True)
    true_urgency: Mapped[str | None] = mapped_column(String(20), nullable=True)
    true_sentiment: Mapped[str | None] = mapped_column(String(20), nullable=True)
    topic: Mapped[str | None] = mapped_column(String(60), nullable=True)
    scenario: Mapped[str | None] = mapped_column(String(60), nullable=True)


class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_id: Mapped[str] = mapped_column(ForeignKey("tickets.id"), index=True)
    category: Mapped[str] = mapped_column(String(40))
    urgency: Mapped[str] = mapped_column(String(20))
    sentiment: Mapped[str] = mapped_column(String(20))
    conf_category: Mapped[float] = mapped_column(Float)
    conf_urgency: Mapped[float] = mapped_column(Float)
    conf_sentiment: Mapped[float] = mapped_column(Float)
    confidence: Mapped[float] = mapped_column(Float)          # score de confiance global (REQ-C1-02)
    model_version: Mapped[str] = mapped_column(String(40))
    team: Mapped[str | None] = mapped_column(String(80), nullable=True)
    priority_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    auto_routed: Mapped[bool] = mapped_column(Boolean, default=False)
    needs_review: Mapped[bool] = mapped_column(Boolean, default=False)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class Correction(Base):
    """REQ-D-02 : corrections humaines tracées (qui, quand, avant/après, motif)."""
    __tablename__ = "corrections"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_id: Mapped[str] = mapped_column(ForeignKey("tickets.id"), index=True)
    field: Mapped[str] = mapped_column(String(20))            # category | urgency | sentiment | team
    old_value: Mapped[str | None] = mapped_column(String(80), nullable=True)
    new_value: Mapped[str] = mapped_column(String(80))
    agent: Mapped[str] = mapped_column(String(80))
    reason: Mapped[str | None] = mapped_column(String(200), nullable=True)  # faible_confiance | mauvais_routage
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    used_in_model_version: Mapped[str | None] = mapped_column(String(40), nullable=True)


class ModelVersion(Base):
    __tablename__ = "model_versions"
    version: Mapped[str] = mapped_column(String(40), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    path: Mapped[str] = mapped_column(String(300))
    metrics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    n_train: Mapped[int] = mapped_column(Integer, default=0)
    n_corrections: Mapped[int] = mapped_column(Integer, default=0)
    trigger: Mapped[str | None] = mapped_column(String(40), nullable=True)   # initial | planifie | derive
    active: Mapped[bool] = mapped_column(Boolean, default=False)


class Suggestion(Base):
    __tablename__ = "suggestions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_id: Mapped[str] = mapped_column(ForeignKey("tickets.id"), index=True)
    answer: Mapped[str] = mapped_column(Text)
    sources: Mapped[list] = mapped_column(JSON)   # [{doc_id, type, title, score, text}]
    tokens_in: Mapped[int] = mapped_column(Integer, default=0)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0)
    cost_eur: Mapped[float] = mapped_column(Float, default=0.0)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    grounding_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    grounded: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    model: Mapped[str] = mapped_column(String(80))
    status: Mapped[str] = mapped_column(String(20), default="en_attente")   # en_attente | traitee
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class Adoption(Base):
    """REQ-D-03 : action de l'agent sur la suggestion (rien n'est envoyé sans elle, REQ-C2-03)."""
    __tablename__ = "adoption"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    suggestion_id: Mapped[int] = mapped_column(ForeignKey("suggestions.id"), index=True)
    status: Mapped[str] = mapped_column(String(20))           # telle_quelle | modifiee | rejetee
    final_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    agent: Mapped[str] = mapped_column(String(80))
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class FaqArticle(Base):
    __tablename__ = "faq_articles"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    title: Mapped[str] = mapped_column(String(300))
    content: Mapped[str] = mapped_column(Text)
    topic: Mapped[str | None] = mapped_column(String(60), nullable=True)
    source: Mapped[str] = mapped_column(String(20), default="initial")      # initial | valide
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class FaqCandidate(Base):
    """REQ-C2-04 : brouillon d'article généré pour une question récurrente mal couverte."""
    __tablename__ = "faq_candidates"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    questions: Mapped[list] = mapped_column(JSON)              # [{ticket_id, text}]
    n_questions: Mapped[int] = mapped_column(Integer)
    max_kb_similarity: Mapped[float] = mapped_column(Float)
    draft_title: Mapped[str] = mapped_column(String(300))
    draft_content: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20), default="en_attente")  # en_attente | validee | rejetee
    validator: Mapped[str | None] = mapped_column(String(80), nullable=True)
    validated_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class Alert(Base):
    """REQ-C3-02 / REQ-D-04 : alerte d'incident adressée à une équipe, étiquetable vrai/faux."""
    __tablename__ = "alerts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    sim_time: Mapped[datetime] = mapped_column(DateTime, index=True)       # instant (simulé) de détection
    window_start: Mapped[datetime] = mapped_column(DateTime)
    window_end: Mapped[datetime] = mapped_column(DateTime)
    kind: Mapped[str] = mapped_column(String(30))     # volume_categorie | cluster_emergent | derive_vocabulaire
    category: Mapped[str | None] = mapped_column(String(40), nullable=True)
    team: Mapped[str | None] = mapped_column(String(80), nullable=True)
    topic_terms: Mapped[str | None] = mapped_column(String(300), nullable=True)
    score: Mapped[float] = mapped_column(Float)
    n_tickets: Mapped[int] = mapped_column(Integer, default=0)
    baseline: Mapped[float | None] = mapped_column(Float, nullable=True)
    detection_delay_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    message: Mapped[str] = mapped_column(Text)
    example_ticket_ids: Mapped[list | None] = mapped_column(JSON, nullable=True)
    human_label: Mapped[str | None] = mapped_column(String(10), nullable=True)   # vrai | faux
    labeled_by: Mapped[str | None] = mapped_column(String(80), nullable=True)
    labeled_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class DriftRun(Base):
    """REQ-D-01 / REQ-C3-03 / LIV-03 : un calcul de dérive, deux usages (maintenance | incident)."""
    __tablename__ = "drift_runs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    usage: Mapped[str] = mapped_column(String(20))            # maintenance | incident
    reference_desc: Mapped[str] = mapped_column(String(200))
    current_desc: Mapped[str] = mapped_column(String(200))
    drift_score: Mapped[float] = mapped_column(Float)
    drift_detected: Mapped[bool] = mapped_column(Boolean)
    format_metrics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    report_path: Mapped[str | None] = mapped_column(String(300), nullable=True)
    triggered_retrain: Mapped[bool] = mapped_column(Boolean, default=False)


@lru_cache(maxsize=4)
def _engine(url: str):
    kwargs = {"pool_pre_ping": True, "future": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_engine(url, **kwargs)


def get_engine():
    return _engine(get_config()["database"]["url"])


def init_db() -> None:
    Base.metadata.create_all(get_engine())


@contextmanager
def session_scope() -> Iterator[Session]:
    session = sessionmaker(bind=get_engine(), expire_on_commit=False)()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
