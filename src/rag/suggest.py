"""Réponse suggérée avec sources pour un ticket [REQ-C2-01, REQ-C2-03, REQ-D-03, ADR-06].

Rien n'est envoyé ici : la suggestion est stockée avec le statut `en_attente`. L'envoi exige une action
humaine enregistrée dans la table `adoption` (telle_quelle | modifiee | rejetee), gérée par l'API / l'interface.
Le même gabarit de prompt (`build_prompt`) sert à l'inférence et au jeu d'entraînement QLoRA
(`build_sft_dataset.py`) : le modèle affiné voit exactement le format qu'il rencontrera en production.
"""
from __future__ import annotations

import logging

from src.common.config import get_config

log = logging.getLogger(__name__)

PROMPT_SOURCE_CHARS = 350   # longueur max d'une source dans le prompt (inférence CPU : prompt court)
EXCERPT_CHARS = 400         # extrait stocké avec la suggestion (affiché à l'agent)

INSTRUCTION = (
    "Tu es un agent du support technique. Rédige en français la réponse au client ci-dessous "
    "en t'appuyant UNIQUEMENT sur les sources numérotées. Cite chaque source utilisée avec [1], [2]... "
    "Réponse courte : 120 mots maximum. Si les sources ne suffisent pas, dis-le et indique que la demande "
    "est transmise à l'équipe concernée."
)


def format_source(i: int, src: dict) -> str:
    kind = "Fiche FAQ" if src["type"] == "faq" else "Ticket résolu"
    passage = (src.get("passage") or src.get("text") or "")[:PROMPT_SOURCE_CHARS]
    return f"[{i}] ({kind} {src['doc_id']}) {passage}"


def build_prompt(subject: str | None, text: str, sources: list[dict]) -> str:
    """Prompt Gemma-2 (pas de rôle système : l'instruction est placée en tête du tour utilisateur)."""
    src_block = "\n".join(format_source(i + 1, s) for i, s in enumerate(sources)) or "(aucune source)"
    ticket = (f"Sujet : {subject}\n" if subject else "") + text.strip()
    return f"{INSTRUCTION}\n\nSources :\n{src_block}\n\nTicket client :\n{ticket}\n\nRéponse :"


def source_records(sources: list[dict]) -> list[dict]:
    """Sources stockées avec la suggestion (REQ-C2-03)."""
    return [dict(doc_id=s["doc_id"], type=s["type"], title=s.get("title", ""), score=round(float(s["score"]), 4),
                 text=(s.get("passage") or s.get("text") or "")[:EXCERPT_CHARS],
                 resolution=s.get("resolution"))
            for s in sources]


def cost_eur(tokens_in: int, tokens_out: int) -> float:
    """ADR-06 : coût estimé = tokens x tarif de référence configurable."""
    rag = get_config()["rag"]
    return round(tokens_in / 1000 * rag["price_per_1k_input_tokens_eur"]
                 + tokens_out / 1000 * rag["price_per_1k_output_tokens_eur"], 8)


def answer_query(subject: str | None, text: str, k: int | None = None,
                 exclude_ids: set[str] | None = None, use_llm: bool = True) -> dict:
    """Pipeline RAG sans base : recherche -> prompt -> génération -> grounding (réutilisé par l'évaluation)."""
    from src.rag.generator import extractive_answer, generate
    from src.rag.grounding import grounding
    from src.rag.retriever import get_retriever

    query = f"{subject or ''}\n{text}".strip()
    sources = get_retriever().search(query, k=k, exclude_ids=exclude_ids)
    prompt = build_prompt(subject, text, sources)
    if use_llm:
        gen = generate(prompt, fallback_sources=sources)
    else:
        ans = extractive_answer(sources)
        gen = dict(text=ans, tokens_in=len(prompt.split()), tokens_out=len(ans.split()), latency_ms=0.0,
                   model="repli-extractif")
    gr = grounding(gen["text"], source_records(sources))
    return dict(sources=sources, prompt=prompt, generation=gen, grounding=gr)


def suggest_for_ticket(session, ticket_id: str, force: bool = False):
    """Suggestion de réponse pour un ticket (cache : dernière suggestion réutilisée sauf `force`)."""
    from src.common.db import Suggestion, Ticket

    if not force:
        cached = (session.query(Suggestion).filter(Suggestion.ticket_id == ticket_id)
                  .order_by(Suggestion.created_at.desc(), Suggestion.id.desc()).first())
        if cached is not None:
            return cached
    ticket = session.get(Ticket, ticket_id)
    if ticket is None:
        raise KeyError(f"Unknown ticket: {ticket_id}")
    # le ticket lui-même (s'il est déjà résolu et indexé) ne doit pas servir de source
    r = answer_query(ticket.subject, ticket.text, exclude_ids={ticket_id})
    gen, gr = r["generation"], r["grounding"]
    sug = Suggestion(
        ticket_id=ticket_id, answer=gen["text"], sources=source_records(r["sources"]),
        tokens_in=gen["tokens_in"], tokens_out=gen["tokens_out"],
        cost_eur=cost_eur(gen["tokens_in"], gen["tokens_out"]), latency_ms=round(gen["latency_ms"], 1),
        grounding_score=gr["score"], grounded=gr["grounded"], model=gen["model"], status="en_attente",
    )
    session.add(sug)
    session.flush()
    log.info("Suggestion %s for %s (model %s, %.0f ms, grounding %.2f)",
             sug.id, ticket_id, sug.model, sug.latency_ms, sug.grounding_score)
    return sug
