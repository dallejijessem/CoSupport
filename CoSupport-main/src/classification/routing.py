"""Seuil de confiance, routage et priorisation dynamique [REQ-C1-02, REQ-C1-03, REQ-C1-04].

- REQ-C1-02 (ADR-09) : confiance = min(conf_category, conf_urgency) ; sous le seuil
  (`classifier.confidence_threshold`, surchargeable par CONFIDENCE_THRESHOLD) -> pas d'équipe,
  ticket en file de revue humaine.
- REQ-C1-03 (ADR-07) : table catégorie -> équipe (`configs/config.yaml > teams`).
- REQ-C1-04 (ADR-08) : priorité = w_u·U + w_s·S + w_c·Charge, charge = (tickets ouverts routés
  sur la dernière heure simulée + load_offset) / capacité (tickets/heure), bornée à [0, 1].
"""
from __future__ import annotations

from datetime import datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.common.config import category_for_team, get_config, team_for
from src.common.db import Prediction, Team, Ticket

OPEN_STATUSES = ("ouvert", "en_revue")
LOAD_WINDOW = timedelta(minutes=60)   # charge = tickets ouverts de la dernière heure simulée


# --------------------------------------------------------------------------- REQ-C1-02 / 03
def decide_routing(pred: dict, threshold: float | None = None) -> dict:
    """Décide du routage d'une prédiction.

    Retourne {"team", "auto_routed", "needs_review"} : au-dessus du seuil, l'équipe vient de la
    table catégorie -> équipe ; en dessous, aucune équipe et passage en file de revue.
    """
    if threshold is None:
        threshold = float(get_config()["classifier"]["confidence_threshold"])
    confidence = pred.get("confidence")
    if confidence is None:
        confidence = min(pred["conf_category"], pred["conf_urgency"])
    if confidence >= threshold:
        return {"team": team_for(pred["category"]), "auto_routed": True, "needs_review": False}
    return {"team": None, "auto_routed": False, "needs_review": True}


# --------------------------------------------------------------------------- REQ-C1-04
def priority_score(urgency: str, sentiment: str, team_load: float) -> float:
    """Score de priorité ADR-08 dans [0, 1] (poids et barèmes lus dans la config)."""
    p = get_config()["priority"]
    u = float(p["urgency_scores"].get(urgency, 0.0))
    s = float(p["sentiment_scores"].get(sentiment, 0.0))
    c = min(max(float(team_load), 0.0), 1.0)
    return round(p["w_urgency"] * u + p["w_sentiment"] * s + p["w_load"] * c, 4)


def ensure_teams(session: Session) -> int:
    """Insère les 5 équipes de la config si elles manquent (ADR-07). Retourne le nombre ajouté."""
    from src.service.team_names import rename_legacy_teams
    rename_legacy_teams(session)  # anciens noms français -> noms anglais, sans doublon
    added = 0
    existing = set(session.scalars(select(Team.name)).all())
    for cat, t in get_config()["teams"].items():
        if t["name"] not in existing:
            session.add(Team(name=t["name"], category=cat, capacity=int(t.get("capacity", 15)), load_offset=0))
            added += 1
    if added:
        session.flush()
    return added


def _latest_prediction_ids():
    """Sous-requête : id de la dernière prédiction de chaque ticket."""
    return select(func.max(Prediction.id).label("pid")).group_by(Prediction.ticket_id).subquery()


def _load_window(session: Session) -> tuple[datetime, datetime] | None:
    """Fenêtre de charge [t_max − 60 min, t_max], t_max = dernier ticket non historique (temps simulé).

    None si aucun ticket non historique (on compte alors tous les tickets ouverts).
    """
    latest = session.scalar(select(func.max(Ticket.created_at)).where(Ticket.source != "historique"))
    return None if latest is None else (latest - LOAD_WINDOW, latest)


def team_load(session: Session, team_name: str) -> float:
    """Charge de l'équipe (ADR-07), bornée à [0, 1].

    Charge = (tickets ouverts routés vers l'équipe sur la dernière heure simulée + load_offset)
    / capacité, la capacité de la config étant exprimée en **tickets par heure**. La fenêtre
    [t_max − 60 min, t_max] se cale sur `created_at` du dernier ticket non historique (temps simulé
    du flux rejoué) : les tickets rejoués n'étant jamais résolus, compter tous les tickets ouverts
    saturerait toutes les équipes. Sans ticket non historique : tous les tickets ouverts.
    """
    team = session.get(Team, team_name)
    if team is None:
        cat = category_for_team(team_name)
        capacity = get_config()["teams"][cat]["capacity"] if cat else 15
        offset = 0
    else:
        capacity, offset = team.capacity, team.load_offset
    latest = _latest_prediction_ids()
    query = (
        select(func.count(func.distinct(Ticket.id)))
        .join(Prediction, Prediction.ticket_id == Ticket.id)
        .join(latest, latest.c.pid == Prediction.id)
        .where(Ticket.status == "ouvert", Prediction.team == team_name)
    )
    window = _load_window(session)
    if window is not None:
        query = query.where(Ticket.created_at >= window[0], Ticket.created_at <= window[1])
    n_open = session.scalar(query) or 0
    if capacity <= 0:
        return 1.0
    return min(max((n_open + (offset or 0)) / capacity, 0.0), 1.0)


def recompute_priorities(session: Session) -> int:
    """Recalcule priority_score de la dernière prédiction de chaque ticket ouvert / en revue.

    Pour un ticket en revue (sans équipe), on utilise la charge de l'équipe de la catégorie prédite.
    Retourne le nombre de prédictions mises à jour.
    """
    latest = _latest_prediction_ids()
    preds = session.scalars(
        select(Prediction)
        .join(latest, latest.c.pid == Prediction.id)
        .join(Ticket, Ticket.id == Prediction.ticket_id)
        .where(Ticket.status.in_(OPEN_STATUSES))
    ).all()
    loads: dict[str, float] = {}
    for p in preds:
        team = p.team or team_for(p.category)
        if team not in loads:
            loads[team] = team_load(session, team)
        p.priority_score = priority_score(p.urgency, p.sentiment, loads[team])
    session.flush()
    return len(preds)
