"""Pipeline de traitement d'un ticket entrant [REQ-C1-01, REQ-C1-02, REQ-C1-03, REQ-C1-04].

ticket -> stockage (upsert) -> classification multi-tâche -> décision de routage (seuil de confiance)
-> score de priorité (urgence, sentiment, charge de l'équipe) -> Prediction (+ latence, version du modèle).
Sous le seuil : pas d'équipe, ticket en statut `en_revue` (file de revue humaine, LIV-04).
"""
from __future__ import annotations

import math
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Iterable

from sqlalchemy.orm import Session

from src.common.config import team_for
from src.common.db import Prediction, Ticket

from . import integrations

TICKET_FIELDS = ("subject", "text", "source", "resolution", "true_category", "true_urgency",
                 "true_sentiment", "topic", "scenario")


def _clean(v: Any) -> Any:
    """None pour les valeurs vides / NaN (lignes pandas)."""
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    if isinstance(v, str) and not v.strip():
        return None
    return v


def parse_dt(v: Any) -> datetime | None:
    """Horodatage naïf (temps simulé) depuis datetime, pandas.Timestamp ou chaîne ISO."""
    v = _clean(v)
    if v is None:
        return None
    if hasattr(v, "to_pydatetime"):
        v = v.to_pydatetime()
    if isinstance(v, str):
        v = datetime.fromisoformat(v.strip().replace("Z", "+00:00"))
    if isinstance(v, datetime) and v.tzinfo is not None:
        v = v.astimezone(timezone.utc).replace(tzinfo=None)
    return v


def upsert_ticket(session: Session, data: dict) -> Ticket:
    """Crée ou met à jour un ticket. id auto `T-<uuid8>`, created_at = maintenant, source = flux par défaut."""
    tid = _clean(data.get("id")) or f"T-{uuid.uuid4().hex[:8]}"
    tid = str(tid)
    ticket = session.get(Ticket, tid)
    if ticket is None:
        ticket = Ticket(id=tid, text=_clean(data.get("text")) or "",
                        created_at=parse_dt(data.get("created_at")) or datetime.now(),
                        source=_clean(data.get("source")) or "flux", status="ouvert")
        session.add(ticket)
    elif parse_dt(data.get("created_at")):
        ticket.created_at = parse_dt(data.get("created_at"))
    for f in TICKET_FIELDS:
        v = _clean(data.get(f))
        if v is not None:
            setattr(ticket, f, v)
    if ticket.text is None:
        ticket.text = ""
    return ticket


def process_batch(session: Session, tickets: Iterable[dict], classifier=None) -> list[Prediction]:
    """Traite une liste de tickets en une seule passe du classifieur (micro-lot du flux).

    La latence enregistrée est la durée d'inférence du lot divisée par le nombre de tickets.
    """
    tickets = list(tickets)
    if not tickets:
        return []
    clf = classifier or integrations.get_classifier()
    rt = integrations.routing()

    objs = [upsert_ticket(session, t) for t in tickets]
    session.flush()
    texts = [integrations.ticket_text(o.subject, o.text) for o in objs]
    t0 = time.perf_counter()
    preds = clf.predict(texts)
    latency_ms = (time.perf_counter() - t0) * 1000.0 / len(texts)

    loads: dict[str, float] = {}
    out: list[Prediction] = []
    for ticket, p in zip(objs, preds):
        decision = rt.decide_routing(p)
        load_team = decision["team"] or team_for(p["category"])
        if load_team not in loads:
            loads[load_team] = rt.team_load(session, load_team)
        confidence = p.get("confidence")
        if confidence is None:
            confidence = min(p["conf_category"], p["conf_urgency"])
        pred = Prediction(
            ticket_id=ticket.id, category=p["category"], urgency=p["urgency"], sentiment=p["sentiment"],
            conf_category=float(p["conf_category"]), conf_urgency=float(p["conf_urgency"]),
            conf_sentiment=float(p["conf_sentiment"]), confidence=float(confidence),
            model_version=str(getattr(clf, "version", "inconnue")), team=decision["team"],
            priority_score=rt.priority_score(p["urgency"], p["sentiment"], loads[load_team]),
            auto_routed=bool(decision["auto_routed"]), needs_review=bool(decision["needs_review"]),
            latency_ms=round(latency_ms, 2), created_at=datetime.now(),
        )
        ticket.status = "en_revue" if decision["needs_review"] else "ouvert"
        session.add(pred)
        out.append(pred)
    session.flush()
    return out


def process_ticket(session: Session, ticket: dict) -> Prediction:
    """Contrat CONTRACTS.md : stocke le ticket, classe, route, priorise (+ latence)."""
    return process_batch(session, [ticket])[0]
