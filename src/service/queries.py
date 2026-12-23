"""Requêtes de lecture partagées par l'API : files de travail, vue agent, métriques [LIV-04, REQ-D-05, LIV-02]."""
from __future__ import annotations

from datetime import date, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.common.config import get_config, team_for
from src.common.db import (
    Adoption, Alert, Correction, FaqCandidate, Prediction, Suggestion, Team, Ticket,
)


def to_dict(obj: Any, exclude: tuple[str, ...] = ()) -> dict | None:
    """Sérialise une ligne ORM (dates en ISO)."""
    if obj is None:
        return None
    out = {}
    for col in obj.__table__.columns:
        if col.key in exclude:
            continue
        v = getattr(obj, col.key)
        if isinstance(v, (datetime, date)):
            v = v.isoformat()
        out[col.key] = v
    return out


def latest_ids_subquery():
    return select(func.max(Prediction.id).label("pid")).group_by(Prediction.ticket_id).subquery()


def latest_prediction(session: Session, ticket_id: str) -> Prediction | None:
    return session.scalars(select(Prediction).where(Prediction.ticket_id == ticket_id)
                           .order_by(Prediction.id.desc()).limit(1)).first()


def queue_item(ticket: Ticket, pred: Prediction) -> dict:
    return {
        "ticket_id": ticket.id, "subject": ticket.subject, "text": ticket.text,
        "created_at": ticket.created_at.isoformat() if ticket.created_at else None,
        "source": ticket.source, "status": ticket.status,
        "category": pred.category, "urgency": pred.urgency, "sentiment": pred.sentiment,
        "conf_category": pred.conf_category, "conf_urgency": pred.conf_urgency,
        "conf_sentiment": pred.conf_sentiment, "confidence": pred.confidence,
        "team": pred.team, "suggested_team": pred.team or team_for(pred.category),
        "priority_score": pred.priority_score, "auto_routed": pred.auto_routed,
        "needs_review": pred.needs_review, "model_version": pred.model_version,
    }


def review_queue(session: Session, limit: int = 200) -> list[dict]:
    """File de revue (LIV-04 #1) : tickets sous le seuil, triés par priorité décroissante."""
    latest = latest_ids_subquery()
    rows = session.execute(
        select(Ticket, Prediction).join(Prediction, Prediction.ticket_id == Ticket.id)
        .join(latest, latest.c.pid == Prediction.id)
        .where(Ticket.status == "en_revue", Prediction.needs_review.is_(True))
        .order_by(Prediction.priority_score.desc(), Ticket.created_at.asc()).limit(limit)
    ).all()
    return [queue_item(t, p) for t, p in rows]


def treatment_queue(session: Session, team: str | None = None, limit: int = 200) -> list[dict]:
    """File de traitement (REQ-C1-04) : tickets ouverts routés, triés par priorité décroissante."""
    latest = latest_ids_subquery()
    q = (select(Ticket, Prediction).join(Prediction, Prediction.ticket_id == Ticket.id)
         .join(latest, latest.c.pid == Prediction.id)
         .where(Ticket.status == "ouvert", Prediction.team.is_not(None)))
    if team:
        q = q.where(Prediction.team == team)
    rows = session.execute(q.order_by(Prediction.priority_score.desc(), Ticket.created_at.asc())
                           .limit(limit)).all()
    return [{"rank": i + 1, **queue_item(t, p)} for i, (t, p) in enumerate(rows)]


def suggestion_dict(session: Session, s: Suggestion | None) -> dict | None:
    if s is None:
        return None
    d = to_dict(s)
    adoption = session.scalars(select(Adoption).where(Adoption.suggestion_id == s.id)
                               .order_by(Adoption.id.desc()).limit(1)).first()
    d["adoption"] = to_dict(adoption)
    return d


def latest_suggestion(session: Session, ticket_id: str) -> Suggestion | None:
    return session.scalars(select(Suggestion).where(Suggestion.ticket_id == ticket_id)
                           .order_by(Suggestion.id.desc()).limit(1)).first()


def suggestions_queue(session: Session, limit: int = 100) -> list[dict]:
    """File des réponses suggérées en attente de validation (LIV-04 #2)."""
    rows = session.scalars(select(Suggestion).where(Suggestion.status == "en_attente")
                           .order_by(Suggestion.created_at.desc(), Suggestion.id.desc()).limit(limit)).all()
    out = []
    for s in rows:
        t = session.get(Ticket, s.ticket_id)
        p = latest_prediction(session, s.ticket_id)
        d = suggestion_dict(session, s)
        d["ticket"] = {"id": t.id, "subject": t.subject, "text": t.text, "status": t.status} if t else None
        d["category"] = p.category if p else None
        d["team"] = p.team if p else None
        d["priority_score"] = p.priority_score if p else None
        out.append(d)
    return out


def faq_queue(session: Session) -> list[dict]:
    """File de validation FAQ (LIV-04 #3)."""
    rows = session.scalars(select(FaqCandidate).where(FaqCandidate.status == "en_attente")
                           .order_by(FaqCandidate.n_questions.desc())).all()
    return [to_dict(c) for c in rows]


def list_alerts(session: Session, team: str | None = None, open_only: bool | None = None,
                category: str | None = None, limit: int = 100) -> list[dict]:
    """Alertes d'incident (REQ-C3-02). « Ouverte » = non marquée fausse alerte."""
    q = select(Alert)
    if team and category:
        q = q.where((Alert.team == team) | (Alert.category == category))
    elif team:
        q = q.where(Alert.team == team)
    elif category:
        q = q.where(Alert.category == category)
    if open_only:
        q = q.where((Alert.human_label.is_(None)) | (Alert.human_label != "faux"))
    rows = session.scalars(q.order_by(Alert.sim_time.desc(), Alert.id.desc()).limit(limit)).all()
    return [to_dict(a) for a in rows]


def corrections_for(session: Session, ticket_id: str | None = None, limit: int = 500) -> list[dict]:
    q = select(Correction, Ticket.subject).join(Ticket, Ticket.id == Correction.ticket_id)
    if ticket_id:
        q = q.where(Correction.ticket_id == ticket_id)
    rows = session.execute(q.order_by(Correction.created_at.desc(), Correction.id.desc()).limit(limit)).all()
    return [{**to_dict(c), "subject": subj} for c, subj in rows]


def teams_state(session: Session) -> list[dict]:
    from . import integrations
    rt = integrations.routing()
    out = []
    latest = latest_ids_subquery()
    for t in session.scalars(select(Team).order_by(Team.name)).all():
        n_open = session.scalar(
            select(func.count(Ticket.id)).join(Prediction, Prediction.ticket_id == Ticket.id)
            .join(latest, latest.c.pid == Prediction.id)
            .where(Ticket.status == "ouvert", Prediction.team == t.name)) or 0
        out.append({"name": t.name, "category": t.category, "capacity": t.capacity,
                    "load_offset": t.load_offset, "n_open": int(n_open),
                    "load": round(rt.team_load(session, t.name), 4)})
    return out


def metrics_summary(session: Session) -> dict:
    """Chiffres clés de l'en-tête de l'interface (mêmes définitions que docs/04 et Grafana)."""
    latest = latest_ids_subquery()
    n_review = session.scalar(
        select(func.count(Ticket.id)).join(Prediction, Prediction.ticket_id == Ticket.id)
        .join(latest, latest.c.pid == Prediction.id)
        .where(Ticket.status == "en_revue", Prediction.needs_review.is_(True))) or 0
    n_open_routed = session.scalar(
        select(func.count(Ticket.id)).join(Prediction, Prediction.ticket_id == Ticket.id)
        .join(latest, latest.c.pid == Prediction.id)
        .where(Ticket.status == "ouvert", Prediction.team.is_not(None))) or 0
    auto_routed_ids = select(Prediction.ticket_id).where(Prediction.auto_routed.is_(True)).distinct()
    n_auto = session.scalar(select(func.count()).select_from(auto_routed_ids.subquery())) or 0
    n_misrouted = session.scalar(
        select(func.count(func.distinct(Correction.ticket_id)))
        .where(Correction.field == "team", Correction.ticket_id.in_(auto_routed_ids))) or 0
    adoption = dict(session.execute(select(Adoption.status, func.count()).group_by(Adoption.status)).all())
    n_adopt = sum(adoption.values())
    n_flux = session.scalar(select(func.count(Ticket.id)).where(Ticket.source != "historique")) or 0
    last_flux = session.scalar(select(func.max(Ticket.created_at)).where(Ticket.source == "flux"))
    return {
        "n_tickets_traites": int(n_flux),
        "dernier_ticket_flux": last_flux.isoformat() if last_flux else None,
        "file_revue": int(n_review),
        "file_traitement": int(n_open_routed),
        "suggestions_en_attente": int(session.scalar(
            select(func.count(Suggestion.id)).where(Suggestion.status == "en_attente")) or 0),
        "faq_en_attente": int(session.scalar(
            select(func.count(FaqCandidate.id)).where(FaqCandidate.status == "en_attente")) or 0),
        "tickets_routes_auto": int(n_auto),
        "tickets_mal_routes": int(n_misrouted),
        "taux_mauvais_routage": round(n_misrouted / n_auto, 4) if n_auto else 0.0,
        "adoption": {k: int(adoption.get(k, 0)) for k in ("telle_quelle", "modifiee", "rejetee")},
        "taux_adoption": {k: round(adoption.get(k, 0) / n_adopt, 4) if n_adopt else 0.0
                          for k in ("telle_quelle", "modifiee", "rejetee")},
        "alertes_ouvertes": int(session.scalar(
            select(func.count(Alert.id)).where(Alert.human_label.is_(None))) or 0),
        "alertes_total": int(session.scalar(select(func.count(Alert.id))) or 0),
        "seuil_confiance": float(get_config()["classifier"]["confidence_threshold"]),
    }
