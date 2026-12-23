"""Corrections humaines tracées [REQ-D-02, REQ-C1-02, REQ-C1-03].

Une correction (qui, quand, avant/après, motif) est enregistrée dans la table `corrections`, que le
ré-entraînement C1 consomme (`train(retrain=True)`). La dernière prédiction du ticket porte ensuite
l'état courant (valeur corrigée) ; la valeur initiale du modèle reste lisible dans `old_value` de la
première correction du champ. `auto_routed` n'est jamais modifié : il sert au taux de mauvais routage
(= tickets routés automatiquement ayant reçu une correction d'équipe / tickets routés automatiquement).

Corriger la catégorie d'un ticket déjà routé vers une autre équipe ajoute aussi une correction
`team` (déduite) : c'est un mauvais routage. Corriger la catégorie ou l'équipe valide le routage :
needs_review = False, statut `ouvert`.
"""
from __future__ import annotations

from sqlalchemy.orm import Session

from src.common.config import get_config, team_for
from src.common.db import Correction, Ticket
from src.service import integrations
from src.service.queries import corrections_for, latest_prediction

FIELDS = ("category", "urgency", "sentiment", "team")
REASONS = ("faible_confiance", "mauvais_routage", "autre")


def allowed_values(field: str) -> list[str]:
    cfg = get_config()
    if field == "category":
        return list(cfg["labels"]["categories"])
    if field == "urgency":
        return list(cfg["labels"]["urgencies"])
    if field == "sentiment":
        return list(cfg["labels"]["sentiments"])
    if field == "team":
        return [t["name"] for t in cfg["teams"].values()]
    raise ValueError(f"Field '{field}' cannot be corrected (expected: {', '.join(FIELDS)}).")


def record_correction(session: Session, ticket_id: str, field: str, new_value: str, agent: str,
                      reason: str | None = None) -> Correction:
    """Enregistre une correction et applique son effet sur le routage / la priorité."""
    if field not in FIELDS:
        raise ValueError(f"Field '{field}' cannot be corrected (expected: {', '.join(FIELDS)}).")
    if new_value not in allowed_values(field):
        raise ValueError(f"Invalid value '{new_value}' for {field} "
                         f"(expected: {', '.join(allowed_values(field))}).")
    if not agent or not str(agent).strip():
        raise ValueError("The agent name is required (traceability, REQ-D-02).")
    ticket = session.get(Ticket, ticket_id)
    if ticket is None:
        raise LookupError(f"Ticket {ticket_id} not found.")
    pred = latest_prediction(session, ticket_id)
    if pred is None:
        raise ValueError(f"Ticket {ticket_id} has not been classified yet.")

    old_value = getattr(pred, field)
    corr = Correction(ticket_id=ticket_id, field=field, old_value=old_value, new_value=new_value,
                      agent=agent, reason=reason)
    session.add(corr)
    setattr(pred, field, new_value)

    rt = integrations.routing()
    if field in ("category", "team"):
        new_team = team_for(new_value) if field == "category" else new_value
        if field == "category" and pred.team and pred.team != new_team:
            session.add(Correction(ticket_id=ticket_id, field="team", old_value=pred.team,
                                   new_value=new_team, agent=agent,
                                   reason=f"{reason or 'correction'} (déduit de la catégorie)"))
        pred.team = new_team
        pred.needs_review = False
        if ticket.status != "resolu":
            ticket.status = "ouvert"
    session.flush()
    team = pred.team or team_for(pred.category)
    pred.priority_score = rt.priority_score(pred.urgency, pred.sentiment, rt.team_load(session, team))
    if field in ("category", "team"):
        rt.recompute_priorities(session)  # la charge des équipes a changé
    session.flush()
    return corr


def validate_and_route(session: Session, ticket_id: str, agent: str, category: str,
                       urgency: str | None = None, sentiment: str | None = None,
                       reason: str = "faible_confiance") -> list[Correction]:
    """« Valider et router » depuis la file de revue (LIV-04 #1).

    La catégorie validée est toujours tracée (même inchangée : c'est une étiquette confirmée par un
    humain, utile au ré-entraînement) ; urgence et sentiment seulement s'ils changent.
    """
    pred = latest_prediction(session, ticket_id)
    if pred is None:
        raise LookupError(f"Ticket {ticket_id} not found or not classified.")
    out = []
    for field, value in (("urgency", urgency), ("sentiment", sentiment)):
        if value and value != getattr(pred, field):
            out.append(record_correction(session, ticket_id, field, value, agent, reason))
    out.append(record_correction(session, ticket_id, "category", category, agent, reason))
    return out


def history(session: Session, ticket_id: str | None = None, limit: int = 500) -> list[dict]:
    """Historique consultable des corrections (REQ-D-02), plus récentes d'abord."""
    return corrections_for(session, ticket_id, limit)
