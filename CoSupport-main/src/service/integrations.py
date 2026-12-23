"""Accès paresseux aux modules C1 / C2 / C3 (contrats de docs/CONTRACTS.md).

Les modules lourds (torch, FAISS, Evidently, HDBSCAN) ne sont importés qu'au premier appel, pour
que l'API démarre même si un module manque ou n'est pas encore prêt. Toute indisponibilité est
convertie en `ModuleIndisponible` (traduite en HTTP 503 par l'API, message en français).
"""
from __future__ import annotations

import importlib
from datetime import datetime
from typing import Any, Callable

from src.common.config import path


class ModuleIndisponible(RuntimeError):
    """Un module (classifieur, RAG, anomalies, monitoring) n'est pas disponible."""


def _attr(module: str, name: str, label: str) -> Callable[..., Any]:
    try:
        mod = importlib.import_module(module)
    except Exception as e:  # ImportError, mais aussi module à moitié écrit (SyntaxError...)
        raise ModuleIndisponible(
            f"{label} unavailable: cannot import {module} ({type(e).__name__}: {e}).") from e
    fn = getattr(mod, name, None)
    if fn is None:
        raise ModuleIndisponible(f"{label} unavailable: {module}.{name} does not exist yet.")
    return fn


def _call(label: str, module: str, name: str, *args, **kwargs):
    fn = _attr(module, name, label)
    try:
        return fn(*args, **kwargs)
    except (FileNotFoundError, ImportError, NotImplementedError) as e:
        raise ModuleIndisponible(f"{label} unavailable: {e}") from e


# --------------------------------------------------------------------------- C1
C1 = "Classifier (C1)"


def get_classifier():
    """Singleton du classifieur multi-tâche (REQ-C1-01)."""
    return _call(C1, "src.classification.predict", "get_classifier")


def ticket_text(subject: str | None, text: str | None) -> str:
    """Texte d'entrée du modèle : même formule que src.classification.predict.ticket_text
    (sujet + ". " + corps), recopiée pour ne pas importer torch."""
    subject = subject.strip() if isinstance(subject, str) else ""
    text = text.strip() if isinstance(text, str) else ""
    return f"{subject}. {text}" if subject else text


def routing():
    """Module de routage/priorisation C1 (léger : pas de torch)."""
    try:
        return importlib.import_module("src.classification.routing")
    except Exception as e:
        raise ModuleIndisponible(f"Routing (C1) unavailable: {type(e).__name__}: {e}") from e


def current_model_version() -> str | None:
    """Version pointée par models/classifier/CURRENT, sans importer torch."""
    f = path("classifier_dir") / "CURRENT"
    if not f.exists():
        return None
    return f.read_text(encoding="utf-8").strip() or None


def loaded_model_version() -> str | None:
    """Version effectivement chargée en mémoire (None si le classifieur n'est pas encore chargé)."""
    import sys
    mod = sys.modules.get("src.classification.predict")
    inst = getattr(mod, "_instance", None) if mod else None
    return getattr(inst, "version", None)


def train(**kwargs) -> dict:
    return _call(C1, "src.classification.train", "train", **kwargs)


# --------------------------------------------------------------------------- C2
C2 = "RAG copilot (C2)"


def suggest_for_ticket(session, ticket_id: str, force: bool = False):
    return _call(C2, "src.rag.suggest", "suggest_for_ticket", session, ticket_id, force=force)


def build_index() -> dict:
    return _call(C2, "src.rag.index", "build_index")


def detect_faq_gaps(session) -> list:
    return _call(C2, "src.rag.faq_gap", "detect_faq_gaps", session)


def validate_candidate(session, candidate_id: int, agent: str, approve: bool,
                       title: str | None = None, content: str | None = None) -> None:
    return _call(C2, "src.rag.faq_gap", "validate_candidate", session, candidate_id, agent, approve,
                 title=title, content=content)


# --------------------------------------------------------------------------- C3
C3 = "Anomaly detection (C3)"


def run_detection(session, now: datetime | None = None) -> list:
    return _call(C3, "src.anomaly.detector", "run_detection", session, now=now)


def label_alert(session, alert_id: int, label: str, agent: str) -> None:
    """REQ-D-04 : étiquetage vrai/faux. Repli local si C3 n'expose pas encore la fonction."""
    try:
        fn = _attr(C3, "src.anomaly.detector", "label_alert")
    except ModuleIndisponible:
        fn = _label_alert_local
    return fn(session, alert_id, label, agent)


def _label_alert_local(session, alert_id: int, label: str, agent: str) -> None:
    from src.common.db import Alert
    alert = session.get(Alert, alert_id)
    if alert is None:
        raise LookupError(f"Alert {alert_id} not found.")
    alert.human_label, alert.labeled_by, alert.labeled_at = label, agent, datetime.now()
    session.flush()


def weekly_drift_report(session, usage: str = "maintenance"):
    return _call("Drift monitoring (REQ-D-01)", "src.monitoring.drift", "weekly_drift_report",
                 session, usage=usage)
