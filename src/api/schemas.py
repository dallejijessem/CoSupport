"""Pydantic schemas of the API (documented in English in Swagger /docs)."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class TicketIn(BaseModel):
    """Incoming ticket (replayed stream, demo ticket or manual entry). Ticket text is French (French-speaking service desk)."""
    id: Optional[str] = Field(None, description="Identifier; generated (T-xxxxxxxx) if missing")
    subject: Optional[str] = Field(None, description="Ticket subject")
    text: str = Field(..., description="Ticket body")
    created_at: Optional[datetime] = Field(None, description="Timestamp (simulated time); now by default")
    source: Optional[str] = Field("flux", description="historique (history) | flux (stream) | demo")
    true_category: Optional[str] = Field(None, description="Ground truth (synthetic dataset, evaluation only)")
    true_urgency: Optional[str] = Field(None, description="Ground truth (evaluation only)")
    true_sentiment: Optional[str] = Field(None, description="Ground truth (evaluation only)")
    topic: Optional[str] = Field(None, description="Synthetic topic (evaluation only)")
    scenario: Optional[str] = Field(None, description="Demo scenario (normal, pic_...)")

    model_config = {"extra": "ignore", "json_schema_extra": {"example": {
        "id": "DEMO-CLAIR", "subject": "Double prélèvement",
        "text": "Bonjour, j'ai été prélevé deux fois pour mon abonnement ce mois-ci.", "source": "demo"}}}


class TicketResult(BaseModel):
    """Processing result: classification, routing, priority [REQ-C1-01..04]."""
    ticket_id: str
    status: str = Field(..., description="ouvert (routed) | en_revue (below the threshold)")
    category: str
    urgency: str
    sentiment: str
    conf_category: float
    conf_urgency: float
    conf_sentiment: float
    confidence: float = Field(..., description="Overall confidence = min(conf_category, conf_urgency)")
    team: Optional[str] = Field(None, description="Target team (None if in the review queue)")
    auto_routed: bool
    needs_review: bool
    priority_score: Optional[float]
    latency_ms: Optional[float]
    model_version: str


class BatchResult(BaseModel):
    n_received: int
    n_processed: int
    n_skipped: int = Field(..., description="Already-ingested tickets, skipped")
    n_review: int = Field(..., description="Tickets sent to the review queue")
    results: list[TicketResult]
    alerts: list[dict] = Field(default_factory=list, description="New alerts (if detect=true)")
    detection_error: Optional[str] = None


class CorrectionIn(BaseModel):
    field: Literal["category", "urgency", "sentiment", "team"] = Field(..., description="Corrected field")
    new_value: str = Field(..., description="New value (label or team name)")
    agent: str = Field(..., description="Agent who made the correction")
    reason: Optional[str] = Field("faible_confiance", description="faible_confiance (low confidence) | mauvais_routage (misrouting) | autre (other)")


class ValidationIn(BaseModel):
    """'Validate and route' a ticket from the review queue."""
    category: str
    urgency: Optional[str] = None
    sentiment: Optional[str] = None
    agent: str
    reason: Optional[str] = "faible_confiance"


class SuggestionActionIn(BaseModel):
    """Agent action on a suggested answer [REQ-C2-03, REQ-D-03]."""
    status: Literal["telle_quelle", "modifiee", "rejetee"] = Field(
        ..., description="telle_quelle (as is) / modifiee (edited) = answer sent (simulated); rejetee (rejected) = not sent")
    final_text: Optional[str] = Field(None, description="Sent text (required if modifiee)")
    agent: str


class FaqValidationIn(BaseModel):
    """Human validation of a FAQ article draft [REQ-C2-04]."""
    approve: bool
    title: Optional[str] = None
    content: Optional[str] = None
    agent: str


class AlertLabelIn(BaseModel):
    """Alert labelling by the team [REQ-D-04] (vrai = true incident, faux = false alarm)."""
    label: Literal["vrai", "faux"]
    agent: str


class TeamLoadIn(BaseModel):
    load_offset: int = Field(..., ge=0, description="Manually added load (tickets), REQ-C1-04 demo")


class JobStarted(BaseModel):
    job_id: str
    name: str
    status: str
    already_running: bool = False


class Job(BaseModel):
    job_id: str
    name: str
    status: Literal["running", "success", "failed"]
    params: dict[str, Any] = {}
    result: Any = None
    error: Optional[str] = None
    started_at: str
    ended_at: Optional[str] = None
