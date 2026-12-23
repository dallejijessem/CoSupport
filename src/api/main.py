"""API FastAPI du service de triage (port 8000, Swagger /docs).

Couvre : REQ-C1-02/03/04 (traitement, files, charge), REQ-C2-03/04 (suggestions, FAQ), REQ-C3-02
(alertes), REQ-D-02 (corrections), REQ-D-03 (adoption), REQ-D-04 (étiquetage), REQ-D-05 (vue agent),
LIV-04 (3 files), LIV-01 (jobs pilotés par Airflow, ADR-12), ENV-01.

Les modules C1/C2/C3 sont importés paresseusement : s'ils manquent, l'API démarre quand même et
les routes concernées répondent 503 avec un message explicite.
"""
from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Iterator, Optional

import requests
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from src.common.config import get_config, path, team_for
from src.common.db import Adoption, Alert, FaqCandidate, Prediction, Suggestion, Team, Ticket, init_db, session_scope
from src.feedback import corrections as fb
from src.service import integrations, jobs, queries
from src.service.integrations import ModuleIndisponible
from src.service.pipeline import parse_dt, process_batch, process_ticket

from . import schemas

log = logging.getLogger("triage.api")


# --------------------------------------------------------------------------- démarrage
def _warm_classifier() -> None:
    try:
        clf = integrations.get_classifier()
        log.info("Classifier loaded: %s", clf.version)
    except Exception as e:  # noqa: BLE001 — l'API reste utilisable sans modèle
        log.warning("Classifier not loaded at startup: %s", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    try:
        from src.service.seed import ensure_teams
        with session_scope() as s:
            ensure_teams(s)
    except Exception as e:  # noqa: BLE001
        log.warning("Teams not initialised: %s", e)
    threading.Thread(target=_warm_classifier, daemon=True, name="warm-classifier").start()
    yield


app = FastAPI(
    title="CoSupport — Incident Response copilot for ITSM",
    description="CoSupport ticket-processing API: multi-task classification, routing, prioritisation, "
                "RAG copilot, incident detection, human feedback loop and Airflow jobs.",
    version="1.0.0", lifespan=lifespan,
)


@app.exception_handler(ModuleIndisponible)
async def _module_missing(_: Request, exc: ModuleIndisponible):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(LookupError)
async def _not_found(_: Request, exc: LookupError):
    return JSONResponse(status_code=404, content={"detail": str(exc).strip("'\"")})


@app.exception_handler(ValueError)
async def _invalid(_: Request, exc: ValueError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


def get_session() -> Iterator[Session]:
    with session_scope() as s:
        yield s


def _ticket_or_404(session: Session, ticket_id: str) -> Ticket:
    t = session.get(Ticket, ticket_id)
    if t is None:
        raise HTTPException(404, f"Ticket {ticket_id} not found.")
    return t


def _pred_result(session: Session, p: Prediction) -> dict:
    t = session.get(Ticket, p.ticket_id)
    return {"ticket_id": p.ticket_id, "status": t.status if t else "?", "category": p.category,
            "urgency": p.urgency, "sentiment": p.sentiment, "conf_category": p.conf_category,
            "conf_urgency": p.conf_urgency, "conf_sentiment": p.conf_sentiment, "confidence": p.confidence,
            "team": p.team, "auto_routed": p.auto_routed, "needs_review": p.needs_review,
            "priority_score": p.priority_score, "latency_ms": p.latency_ms, "model_version": p.model_version}


# --------------------------------------------------------------------------- santé
@app.get("/health", tags=["System"], summary="Service health (database, model, index, Ollama)")
def health():
    out: dict = {"status": "ok"}
    try:
        with session_scope() as s:
            s.execute(text("SELECT 1"))
        out["db"] = True
    except Exception as e:  # noqa: BLE001
        out.update(db=False, db_error=str(e)[:200], status="degrade")
    out["model_version_current"] = integrations.current_model_version()
    out["model_version_loaded"] = integrations.loaded_model_version()
    out["index_present"] = (path("index_dir") / "index.faiss").exists()
    url = get_config()["rag"]["ollama_url"].rstrip("/")
    try:
        out["ollama"] = requests.get(f"{url}/api/tags", timeout=1.5).ok
    except requests.RequestException:
        out["ollama"] = False
    return out


# --------------------------------------------------------------------------- tickets (C1)
@app.post("/tickets", response_model=schemas.TicketResult, tags=["Tickets"],
          summary="Process one ticket: classification, routing, priority [REQ-C1-01..04]")
def post_ticket(ticket: schemas.TicketIn, session: Session = Depends(get_session)):
    pred = process_ticket(session, ticket.model_dump())
    session.commit()
    return _pred_result(session, pred)


@app.post("/tickets/batch", response_model=schemas.BatchResult, tags=["Tickets"],
          summary="Process a micro-batch of tickets (+ anomaly detection if detect=true) [REQ-C3-01]")
def post_batch(tickets: list[schemas.TicketIn], session: Session = Depends(get_session),
               detect: bool = Query(False, description="Run anomaly detection after the batch"),
               skip_existing: bool = Query(True, description="Skip tickets that were already ingested")):
    items = [t.model_dump() for t in tickets]
    skipped = 0
    if skip_existing:
        ids = [t["id"] for t in items if t.get("id")]
        existing = set(session.scalars(select(Ticket.id).where(Ticket.id.in_(ids))).all()) if ids else set()
        skipped = sum(1 for t in items if t.get("id") in existing)
        items = [t for t in items if t.get("id") not in existing]
    preds = process_batch(session, items) if items else []
    results = [_pred_result(session, p) for p in preds]
    session.commit()
    out = {"n_received": len(tickets), "n_processed": len(preds), "n_skipped": skipped,
           "n_review": sum(r["needs_review"] for r in results), "results": results, "alerts": []}
    if detect and items:
        now = max((parse_dt(t.get("created_at")) for t in items if t.get("created_at")), default=None)
        try:
            alerts = integrations.run_detection(session, now=now) or []
            session.commit()
            out["alerts"] = [queries.to_dict(a) for a in alerts]
        except Exception as e:  # noqa: BLE001 — le lot est déjà traité, on signale seulement
            session.rollback()
            out["detection_error"] = str(e)
    return out


@app.get("/tickets/{ticket_id}", tags=["Tickets"], summary="Ticket and its latest prediction")
def get_ticket(ticket_id: str, session: Session = Depends(get_session)):
    t = _ticket_or_404(session, ticket_id)
    p = queries.latest_prediction(session, ticket_id)
    return {"ticket": queries.to_dict(t), "prediction": queries.to_dict(p)}


@app.get("/tickets/{ticket_id}/vue-agent", tags=["Agent view"],
         summary="Single agent view: confidence + routing + RAG suggestion + alerts + corrections [REQ-D-05]")
def vue_agent(ticket_id: str, session: Session = Depends(get_session)):
    t = _ticket_or_404(session, ticket_id)
    p = queries.latest_prediction(session, ticket_id)
    cfg = get_config()
    routing = None
    alerts: list[dict] = []
    if p is not None:
        team = p.team or team_for(p.category)
        try:
            load = integrations.routing().team_load(session, team)
        except ModuleIndisponible:
            load = None
        routing = {"team": p.team, "suggested_team": team, "auto_routed": p.auto_routed,
                   "needs_review": p.needs_review, "priority_score": p.priority_score, "team_load": load}
        alerts = queries.list_alerts(session, team=team, category=p.category, open_only=True, limit=10)
    return {
        "ticket": queries.to_dict(t),
        "prediction": queries.to_dict(p),
        "threshold": float(cfg["classifier"]["confidence_threshold"]),
        "routing": routing,
        "suggestion": queries.suggestion_dict(session, queries.latest_suggestion(session, ticket_id)),
        "alerts": alerts,
        "corrections": fb.history(session, ticket_id),
    }


# --------------------------------------------------------------------------- files (LIV-04)
@app.get("/queues/revue", tags=["Queues"], summary="Review queue: tickets below the confidence threshold [REQ-C1-02]")
def queue_review(limit: int = 200, session: Session = Depends(get_session)):
    return queries.review_queue(session, limit)


@app.get("/queues/traitement", tags=["Queues"],
         summary="Processing queue sorted by priority (global or per team) [REQ-C1-04]")
def queue_treatment(team: Optional[str] = None, limit: int = 200, session: Session = Depends(get_session)):
    return queries.treatment_queue(session, team, limit)


@app.get("/queues/suggestions", tags=["Queues"], summary="Suggested answers awaiting validation [LIV-04]")
def queue_suggestions(limit: int = 100, session: Session = Depends(get_session)):
    return queries.suggestions_queue(session, limit)


@app.get("/queues/faq", tags=["Queues"], summary="FAQ article drafts awaiting validation [REQ-C2-04]")
def queue_faq(session: Session = Depends(get_session)):
    return queries.faq_queue(session)


# --------------------------------------------------------------------------- corrections (REQ-D-02)
@app.post("/tickets/{ticket_id}/correction", tags=["Feedback"],
          summary="Correct category / urgency / sentiment / team (traced) [REQ-D-02]")
def post_correction(ticket_id: str, body: schemas.CorrectionIn, session: Session = Depends(get_session)):
    _ticket_or_404(session, ticket_id)
    c = fb.record_correction(session, ticket_id, body.field, body.new_value, body.agent, body.reason)
    session.commit()
    return {"correction": queries.to_dict(c),
            "prediction": queries.to_dict(queries.latest_prediction(session, ticket_id))}


@app.post("/tickets/{ticket_id}/valider", tags=["Feedback"],
          summary="Validate and route a ticket from the review queue [REQ-C1-02, REQ-D-02]")
def post_validate(ticket_id: str, body: schemas.ValidationIn, session: Session = Depends(get_session)):
    _ticket_or_404(session, ticket_id)
    cs = fb.validate_and_route(session, ticket_id, body.agent, body.category, body.urgency, body.sentiment,
                               body.reason or "faible_confiance")
    session.commit()
    return {"corrections": [queries.to_dict(c) for c in cs],
            "prediction": queries.to_dict(queries.latest_prediction(session, ticket_id))}


@app.get("/corrections", tags=["Feedback"], summary="Correction history [REQ-D-02]")
def get_corrections(ticket_id: Optional[str] = None, limit: int = 500, session: Session = Depends(get_session)):
    return fb.history(session, ticket_id, limit)


# --------------------------------------------------------------------------- suggestions (C2)
@app.post("/tickets/{ticket_id}/suggestion", tags=["RAG copilot"],
          summary="Generate (or read from cache) the suggested answer with its sources [REQ-C2-03]")
def post_suggestion(ticket_id: str, force: bool = False, session: Session = Depends(get_session)):
    _ticket_or_404(session, ticket_id)
    s = integrations.suggest_for_ticket(session, ticket_id, force=force)
    session.commit()
    return queries.suggestion_dict(session, s)


@app.post("/suggestions/{suggestion_id}/action", tags=["RAG copilot"],
          summary="Agent action: send as is / edited, or reject [REQ-C2-03, REQ-D-03]")
def suggestion_action(suggestion_id: int, body: schemas.SuggestionActionIn, session: Session = Depends(get_session)):
    """The only path through which an answer is "sent" (simulation: no e-mail is actually sent)."""
    s = session.get(Suggestion, suggestion_id)
    if s is None:
        raise HTTPException(404, f"Suggestion {suggestion_id} not found.")
    if s.status != "en_attente":
        raise HTTPException(409, f"Suggestion {suggestion_id} has already been handled.")
    if not body.agent.strip():
        raise HTTPException(422, "The agent name is required.")
    if body.status == "modifiee" and not (body.final_text or "").strip():
        raise HTTPException(422, "The edited text is required for 'modifiee'.")
    final = s.answer if body.status == "telle_quelle" else body.final_text
    adoption = Adoption(suggestion_id=s.id, status=body.status, final_text=final, agent=body.agent)
    session.add(adoption)
    s.status = "traitee"
    sent = body.status in ("telle_quelle", "modifiee")
    ticket = session.get(Ticket, s.ticket_id)
    if sent and ticket is not None:
        ticket.status, ticket.resolution = "resolu", final
        session.flush()
        try:
            integrations.routing().recompute_priorities(session)  # la charge de l'équipe baisse
        except ModuleIndisponible:
            pass
    session.commit()
    return {"adoption": queries.to_dict(adoption), "envoye": sent,
            "message": ("Answer sent to the customer (simulation, no e-mail sent)." if sent
                        else "Suggestion rejected: nothing was sent.")}


# --------------------------------------------------------------------------- FAQ (REQ-C2-04)
@app.post("/faq/detect", tags=["FAQ"], summary="Detect recurring, poorly covered questions [REQ-C2-04]")
def faq_detect(session: Session = Depends(get_session)):
    cands = integrations.detect_faq_gaps(session) or []
    session.commit()
    return [queries.to_dict(c) for c in cands]


@app.post("/faq/{candidate_id}/validate", tags=["FAQ"], summary="Approve or reject an article draft [REQ-C2-04]")
def faq_validate(candidate_id: int, body: schemas.FaqValidationIn, session: Session = Depends(get_session)):
    c = session.get(FaqCandidate, candidate_id)
    if c is None:
        raise HTTPException(404, f"FAQ draft {candidate_id} not found.")
    if c.status != "en_attente":
        raise HTTPException(409, f"Draft {candidate_id} has already been handled ({c.status}).")
    integrations.validate_candidate(session, candidate_id, body.agent, body.approve,
                                    title=body.title, content=body.content)
    session.commit()
    session.refresh(c)
    return queries.to_dict(c)


# --------------------------------------------------------------------------- anomalies (C3)
@app.post("/anomaly/run", tags=["Incidents"], summary="Run detection on the sliding window [REQ-C3-01/02]")
def anomaly_run(now: Optional[datetime] = Query(None, description="Simulated time (default: handled by C3)"),
                session: Session = Depends(get_session)):
    alerts = integrations.run_detection(session, now=parse_dt(now) if now else None) or []
    session.commit()
    return [queries.to_dict(a) for a in alerts]


@app.get("/alerts", tags=["Incidents"], summary="Incident alerts (filterable by team) [REQ-C3-02]")
def get_alerts(team: Optional[str] = None, open: Optional[bool] = Query(None, description="true = exclude false alarms"),
               limit: int = 100, session: Session = Depends(get_session)):
    return queries.list_alerts(session, team=team, open_only=open, limit=limit)


@app.post("/alerts/{alert_id}/label", tags=["Incidents"], summary="Label an alert as true / false incident [REQ-D-04]")
def label_alert(alert_id: int, body: schemas.AlertLabelIn, session: Session = Depends(get_session)):
    if session.get(Alert, alert_id) is None:
        raise HTTPException(404, f"Alert {alert_id} not found.")
    integrations.label_alert(session, alert_id, body.label, body.agent)
    session.commit()
    return queries.to_dict(session.get(Alert, alert_id))


# --------------------------------------------------------------------------- équipes (REQ-C1-04)
@app.get("/teams", tags=["Teams"], summary="Teams, capacity, load and added load")
def get_teams(session: Session = Depends(get_session)):
    return queries.teams_state(session)


@app.post("/teams/{name}/load", tags=["Teams"],
          summary="Change a team's added load, then recompute priorities [REQ-C1-04]")
def set_team_load(name: str, body: schemas.TeamLoadIn, session: Session = Depends(get_session)):
    team = session.get(Team, name)
    if team is None:
        raise HTTPException(404, f"Team '{name}' not found.")
    team.load_offset = body.load_offset
    session.flush()
    n = integrations.routing().recompute_priorities(session)
    session.commit()
    return {"team": name, "load_offset": body.load_offset, "n_recalculees": n,
            "teams": queries.teams_state(session)}


# --------------------------------------------------------------------------- métriques
@app.get("/metrics/summary", tags=["System"], summary="Key figures for the interface header")
def metrics_summary(session: Session = Depends(get_session)):
    out = queries.metrics_summary(session)
    out["model_version"] = integrations.loaded_model_version() or integrations.current_model_version()
    return out


# --------------------------------------------------------------------------- démo (ENV-01)
@app.post("/demo/reset", tags=["System"], summary="Reset the demo (keeps the history and the initial FAQ)")
def demo_reset(session: Session = Depends(get_session)):
    from src.service.seed import reset_demo
    out = reset_demo(session)
    session.commit()
    return out


# --------------------------------------------------------------------------- jobs Airflow (ADR-12)
@app.post("/jobs/{name}", response_model=schemas.JobStarted, tags=["Airflow jobs"],
          summary="Start a background job: ingest | retrain | reindex | drift | faq_gaps | anomaly [LIV-01]")
def start_job(name: str, n: int = Query(200, description="ingest: number of stream tickets to ingest"),
              trigger: str = Query("planifie", description="retrain: planifie (scheduled) | derive (drift)"),
              now: Optional[str] = Query(None, description="anomaly: simulated time, ISO format")):
    params = {"ingest": {"n": n}, "retrain": {"trigger": trigger},
              "anomaly": {"now": now} if now else {}}.get(name, {})
    try:
        job, started = jobs.manager.start(name, params)
    except KeyError:
        raise HTTPException(404, f"Unknown job '{name}' (expected: {', '.join(jobs.JOBS)}).")
    return {"job_id": job["job_id"], "name": name, "status": job["status"], "already_running": not started}


@app.get("/jobs/{job_id}", response_model=schemas.Job, tags=["Airflow jobs"], summary="Job status")
def get_job(job_id: str):
    job = jobs.manager.get(job_id)
    if job is None:
        raise HTTPException(404, f"Job {job_id} not found (the API may have restarted).")
    return job


@app.get("/jobs", tags=["Airflow jobs"], summary="Recent jobs")
def list_jobs(limit: int = 50):
    return jobs.manager.recent(limit)
