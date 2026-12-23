"""Amorçage de la base pour la démo [ENV-01, REQ-C1-03, REQ-C2-02].

`python -m src.service.seed`          : tables, équipes, tickets historiques résolus, articles FAQ (idempotent)
`python -m src.service.seed --reset`  : en plus, remet la démo à zéro (`reset_demo`)
"""
from __future__ import annotations

import argparse

import pandas as pd
from sqlalchemy import delete, insert, select, update
from sqlalchemy.orm import Session

from src.common.config import data_path, get_config
from src.common.db import (
    Adoption, Alert, Correction, DriftRun, FaqArticle, FaqCandidate, Prediction, Suggestion, Team,
    Ticket, init_db, session_scope,
)

from .pipeline import _clean, parse_dt


def ensure_teams(session: Session) -> int:
    """Équipes de la config (ADR-07) : via C1 si disponible, sinon insertion directe."""
    try:
        from src.classification.routing import ensure_teams as c1_ensure
        return c1_ensure(session)
    except Exception:  # module C1 absent ou incomplet
        from .team_names import rename_legacy_teams
        rename_legacy_teams(session)
        existing = set(session.scalars(select(Team.name)).all())
        added = 0
        for cat, t in get_config()["teams"].items():
            if t["name"] not in existing:
                session.add(Team(name=t["name"], category=cat, capacity=int(t.get("capacity", 15)),
                                 load_offset=0))
                added += 1
        session.flush()
        return added


def load_historical(session: Session, chunk: int = 1000) -> int:
    """Tickets historiques résolus (source « historique », statut « resolu ») — insertion en masse."""
    csv = data_path("raw", "tickets_historiques.csv")
    if not csv.exists():
        print(f"[seed] {csv} absent : lancer d'abord `python -m src.data.generate` (make data).")
        return 0
    df = pd.read_csv(csv)
    existing = set(session.scalars(select(Ticket.id).where(Ticket.source == "historique")).all())
    rows = []
    for r in df.to_dict("records"):
        if str(r["id"]) in existing:
            continue
        rows.append(dict(
            id=str(r["id"]), subject=_clean(r.get("subject")), text=_clean(r.get("text")) or "",
            created_at=parse_dt(r.get("created_at")), source="historique", status="resolu",
            resolution=_clean(r.get("resolution")), true_category=_clean(r.get("true_category")),
            true_urgency=_clean(r.get("true_urgency")), true_sentiment=_clean(r.get("true_sentiment")),
            topic=_clean(r.get("topic")), scenario=_clean(r.get("scenario")),
        ))
    for i in range(0, len(rows), chunk):
        session.execute(insert(Ticket), rows[i:i + chunk])
    session.flush()
    return len(rows)


def load_faq(session: Session) -> int:
    """Articles FAQ initiaux (source « initial »)."""
    csv = data_path("raw", "faq.csv")
    if not csv.exists():
        print(f"[seed] {csv} absent : lancer d'abord `python -m src.data.generate` (make data).")
        return 0
    existing = set(session.scalars(select(FaqArticle.id)).all())
    n = 0
    for r in pd.read_csv(csv).to_dict("records"):
        if str(r["id"]) in existing:
            continue
        session.add(FaqArticle(id=str(r["id"]), title=r["title"], content=r["content"],
                               topic=_clean(r.get("topic")), source="initial"))
        n += 1
    session.flush()
    return n


def reset_demo(session: Session) -> dict:
    """Remet la démo à zéro : supprime les tickets non historiques et tout ce qui en dépend,
    les alertes, les candidats FAQ, les articles FAQ validés pendant la démo, les dérives « incident »,
    et remet `load_offset` des équipes à 0. L'historique et la FAQ initiale sont conservés."""
    non_hist = select(Ticket.id).where(Ticket.source != "historique")
    sugg_ids = select(Suggestion.id).where(Suggestion.ticket_id.in_(non_hist))
    counts = {
        "adoption": session.execute(delete(Adoption).where(Adoption.suggestion_id.in_(sugg_ids))).rowcount,
        "suggestions": session.execute(delete(Suggestion).where(Suggestion.ticket_id.in_(non_hist))).rowcount,
        "corrections": session.execute(delete(Correction).where(Correction.ticket_id.in_(non_hist))).rowcount,
        "predictions": session.execute(delete(Prediction).where(Prediction.ticket_id.in_(non_hist))).rowcount,
        "alerts": session.execute(delete(Alert)).rowcount,
        "faq_candidates": session.execute(delete(FaqCandidate)).rowcount,
        "faq_validees": session.execute(delete(FaqArticle).where(FaqArticle.source == "valide")).rowcount,
        "drift_incident": session.execute(delete(DriftRun).where(DriftRun.usage == "incident")).rowcount,
    }
    counts["tickets"] = session.execute(delete(Ticket).where(Ticket.source != "historique")).rowcount
    session.execute(update(Team).values(load_offset=0))
    session.flush()
    return counts


def seed() -> dict:
    init_db()
    with session_scope() as s:
        out = {"teams": ensure_teams(s), "historique": load_historical(s), "faq": load_faq(s)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Database seeding (ENV-01)")
    ap.add_argument("--reset", action="store_true", help="remet aussi la démo à zéro")
    args = ap.parse_args()
    out = seed()
    print(f"[seed] équipes ajoutées={out['teams']} tickets historiques ajoutés={out['historique']} "
          f"articles FAQ ajoutés={out['faq']}")
    if args.reset:
        with session_scope() as s:
            print(f"[seed] remise à zéro de la démo : {reset_demo(s)}")


if __name__ == "__main__":
    main()
