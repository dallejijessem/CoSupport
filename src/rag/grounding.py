"""Grounding d'une réponse suggérée [REQ-D-03, ADR-13].

- La réponse est découpée en phrases (les marqueurs de citation [n] sont retirés). Sont ignorées car elles ne
  portent aucune affirmation vérifiable : les phrases de moins de 3 mots et les formules de politesse
  (« Bonjour », « Cordialement, le support », « N'hésitez pas à nous recontacter »...), ainsi que les renvois
  vers une source (« La fiche FAQ [4] décrit la marche à suivre »), qui désignent un document sans rien affirmer.
- Passages de référence : les sources **citées** ([n]) ; si la réponse ne cite rien, toutes les sources.
  Chaque passage est comparé entier et phrase par phrase (une phrase de réponse reprend souvent une seule
  phrase de la source).
- Une phrase est « soutenue » si son cosinus maximal (MiniLM) avec un passage >= `rag.grounding_threshold`.
- score = part des phrases soutenues ; grounded = score >= `rag.ungrounded_threshold`.
Limite assumée : similarité sémantique, pas d'implication logique (pas de NLI ni de juge LLM).
"""
from __future__ import annotations

import re

import numpy as np

from src.common.config import get_config

_CIT = re.compile(r"\[(\d+)\]")
_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
MIN_WORDS = 3
_COURTESY = re.compile(
    r"^(bonjour|bonsoir|madame|monsieur|cordialement|bien cordialement|merci (pour|de) votre|n['’]h[ée]sitez pas|"
    r"nous restons à votre disposition|si besoin, r[ée]pondez|bonne journ[ée]e|le support|l['’][ée]quipe (du )?support|"
    r"si vous rencontrez .{0,30}(difficult|probl)|"
    # formules d'accueil apprises par le modèle adapté (mêmes gabarits que src/rag/build_sft_dataset.py)
    r"merci de nous avoir contact|nous comprenons (la|votre) g[êe]ne|nous avons bien re[çc]u votre demande|"
    # renvois vers une source : ils désignent un document, ils n'affirment rien sur le problème
    r"vous trouverez le d[ée]tail .{0,40}fiche faq|la fiche faq\s*(\[\d+\]\s*)?d[ée]crit)", re.I)


def split_sentences(text: str) -> list[str]:
    out = []
    for s in _SPLIT.split(text or ""):
        s = _CIT.sub("", s).strip(" -•*\t")
        if len(s.split()) >= MIN_WORDS and not _COURTESY.match(s):
            out.append(s)
    return out


def cited_indices(answer: str, n_sources: int) -> list[int]:
    """Indices (0-based) des sources citées [n] valides."""
    return sorted({int(m) - 1 for m in _CIT.findall(answer or "") if 1 <= int(m) <= n_sources})


def _passage(src: dict) -> str:
    return src.get("passage") or src.get("text") or ""


def grounding(answer: str, sources: list[dict]) -> dict:
    """{"score": float, "grounded": bool, "sentences": [{"sentence","max_sim","best_source","supported"}], ...}"""
    from src.common.embeddings import encode

    rag = get_config()["rag"]
    thr, ungrounded_thr = rag["grounding_threshold"], rag["ungrounded_threshold"]
    sents = split_sentences(answer)
    cited = cited_indices(answer, len(sources))
    used = cited or list(range(len(sources)))
    if not sents or not used:
        return dict(score=0.0, grounded=False, sentences=[], cited=[i + 1 for i in cited],
                    threshold=thr)

    chunks, owner = [], []
    for i in used:
        p = _passage(sources[i])
        for c in [p] + [s for s in _SPLIT.split(p) if len(s.split()) >= MIN_WORDS]:
            chunks.append(c)
            owner.append(i)
    emb = encode(sents + chunks)
    sim = emb[: len(sents)] @ emb[len(sents):].T          # cosinus (vecteurs normalisés)
    best = sim.argmax(axis=1)
    details = []
    for j, s in enumerate(sents):
        m = float(sim[j, best[j]])
        details.append(dict(sentence=s, max_sim=round(m, 4), best_source=owner[best[j]] + 1, supported=m >= thr))
    score = float(np.mean([d["supported"] for d in details]))
    return dict(score=round(score, 4), grounded=score >= ungrounded_thr, sentences=details,
                cited=[i + 1 for i in cited], threshold=thr)
