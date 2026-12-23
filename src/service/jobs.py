"""Jobs déclenchés par Airflow via l'API (ADR-12) [LIV-01, REQ-D-01, REQ-D-02, REQ-C2-02, REQ-C2-04, REQ-C3-01].

`POST /jobs/{name}` lance le job dans un thread (un seul à la fois par nom) ; `GET /jobs/{job_id}`
renvoie son statut (running | success | failed). L'état est gardé en mémoire et chaque fin de job
est journalisée dans reports/jobs.jsonl.
"""
from __future__ import annotations

import json
import threading
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from sqlalchemy import select

from src.common.config import data_path, get_config, path
from src.common.db import Ticket, session_scope

from . import integrations
from .pipeline import parse_dt, process_batch


def jobs_log_path() -> Path:
    return path("reports_dir") / "jobs.jsonl"


# --------------------------------------------------------------------------- jobs
def job_ingest(n: int = 200, **_) -> dict:
    """Ingestion réelle : prochain lot de data/demo/flux_demo.csv pas encore ingéré -> process_batch."""
    csv = data_path("demo", "flux_demo.csv")
    if not csv.exists():
        raise FileNotFoundError(f"{csv} missing: run `python -m src.data.generate`.")
    df = pd.read_csv(csv)
    df["created_at"] = pd.to_datetime(df["created_at"])
    df = df.sort_values("created_at")
    with session_scope() as s:
        done = set(s.scalars(select(Ticket.id).where(Ticket.source == "flux")).all())
    pending = df[~df["id"].astype(str).isin(done)]
    records = pending.head(int(n)).to_dict("records")
    clf = integrations.get_classifier()
    n_review = 0
    for i in range(0, len(records), 50):
        with session_scope() as s:
            preds = process_batch(s, records[i:i + 50], classifier=clf)
            n_review += sum(p.needs_review for p in preds)
    return {"n_ingested": len(records), "n_review": n_review,
            "remaining": int(len(pending) - len(records)),
            "last_created_at": parse_dt(records[-1]["created_at"]).isoformat() if records else None}


def job_retrain(trigger: str = "planifie", **_) -> dict:
    """Ré-entraînement C1 (historique + corrections humaines), puis rechargement du classifieur."""
    c = get_config()["classifier"]
    res = integrations.train(retrain=True, epochs=c.get("retrain_epochs"),
                             max_samples=c.get("retrain_max_samples"), trigger=trigger)
    try:
        integrations.get_classifier()  # recharge la nouvelle version pointée par CURRENT
    except integrations.ModuleIndisponible:
        pass
    return res


def job_reindex(**_) -> dict:
    return integrations.build_index()


def job_drift(**_) -> dict:
    with session_scope() as s:
        run = integrations.weekly_drift_report(s, usage="maintenance")
        return {"drift_run_id": getattr(run, "id", None), "drift_score": getattr(run, "drift_score", None),
                "drift_detected": bool(getattr(run, "drift_detected", False)),
                "triggered_retrain": bool(getattr(run, "triggered_retrain", False)),
                "report_path": getattr(run, "report_path", None)}


def job_faq_gaps(**_) -> dict:
    with session_scope() as s:
        cands = integrations.detect_faq_gaps(s)
        return {"n_candidates": len(cands), "candidate_ids": [getattr(c, "id", None) for c in cands]}


def job_anomaly(now: str | None = None, **_) -> dict:
    with session_scope() as s:
        alerts = integrations.run_detection(s, now=parse_dt(now) if now else None)
        return {"n_alerts": len(alerts), "alert_ids": [getattr(a, "id", None) for a in alerts]}


JOBS: dict[str, Callable[..., Any]] = {
    "ingest": job_ingest, "retrain": job_retrain, "reindex": job_reindex,
    "drift": job_drift, "faq_gaps": job_faq_gaps, "anomaly": job_anomaly,
}


# --------------------------------------------------------------------------- exécution
class JobManager:
    def __init__(self, max_history: int = 200):
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}
        self._running: dict[str, str] = {}   # nom -> job_id en cours
        self._max = max_history

    def start(self, name: str, params: dict | None = None) -> tuple[dict, bool]:
        """Lance le job ; s'il tourne déjà, renvoie le job en cours (False = pas de nouveau lancement)."""
        if name not in JOBS:
            raise KeyError(name)
        with self._lock:
            if name in self._running:
                return self._jobs[self._running[name]], False
            job_id = f"{name}-{uuid.uuid4().hex[:10]}"
            job = {"job_id": job_id, "name": name, "params": params or {}, "status": "running",
                   "result": None, "error": None, "started_at": datetime.now().isoformat(),
                   "ended_at": None}
            self._jobs[job_id] = job
            self._running[name] = job_id
            if len(self._jobs) > self._max:
                for old in [k for k, v in self._jobs.items() if v["status"] != "running"][:len(self._jobs) - self._max]:
                    self._jobs.pop(old, None)
        threading.Thread(target=self._run, args=(job_id,), daemon=True, name=f"job-{job_id}").start()
        return job, True

    def _run(self, job_id: str) -> None:
        job = self._jobs[job_id]
        try:
            result = JOBS[job["name"]](**job["params"])
            job.update(status="success", result=_jsonable(result))
        except Exception as e:  # noqa: BLE001 — le statut porte l'erreur pour Airflow
            job.update(status="failed", error=f"{type(e).__name__} : {e}",
                       traceback=traceback.format_exc(limit=5))
        finally:
            job["ended_at"] = datetime.now().isoformat()
            with self._lock:
                self._running.pop(job["name"], None)
            try:
                with open(jobs_log_path(), "a", encoding="utf-8") as f:
                    f.write(json.dumps({k: v for k, v in job.items() if k != "traceback"},
                                       ensure_ascii=False, default=str) + "\n")
            except OSError:
                pass

    def get(self, job_id: str) -> dict | None:
        return self._jobs.get(job_id)

    def recent(self, limit: int = 50) -> list[dict]:
        return sorted(self._jobs.values(), key=lambda j: j["started_at"], reverse=True)[:limit]


def _jsonable(v: Any) -> Any:
    return json.loads(json.dumps(v, default=str))


manager = JobManager()
