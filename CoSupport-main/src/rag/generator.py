"""Génération par le SLM local (Gemma-2-2B via Ollama) [REQ-C2-01, REQ-C2-03, ADR-06].

`generate()` appelle Ollama `/api/generate` (non streamé) et renvoie le texte, les tokens d'entrée
(`prompt_eval_count`) et de sortie (`eval_count`), la latence et le modèle.
Si Ollama est injoignable ou dépasse le délai : **repli extractif explicite** (`model="repli-extractif"`) :
la réponse reprend la résolution de la meilleure source ; les tokens sont estimés (découpage sur les espaces).
Le modèle est configurable (`OLLAMA_MODEL`) : `gemma2:2b` (base) ou `support-gemma2` (adaptateur QLoRA fusionné).
"""
from __future__ import annotations

import logging
import os
import time

import requests

from src.common.config import get_config

log = logging.getLogger(__name__)

FALLBACK_MODEL = "repli-extractif"
DEFAULT_TIMEOUT_S = 120.0
KEEP_ALIVE = "30m"          # garde le modèle chargé entre deux suggestions (rechargement CPU : ~1-2 min)
CONNECT_TIMEOUT_S = 3.0


def _timeout() -> float:
    return float(os.environ.get("OLLAMA_TIMEOUT", get_config()["rag"].get("ollama_timeout_s", DEFAULT_TIMEOUT_S)))


def _n_tokens(text: str) -> int:
    """Estimation grossière (repli) : nombre de mots."""
    return len(text.split())


def extractive_answer(sources: list[dict] | None) -> str:
    """Réponse de repli construite à partir de la résolution de la meilleure source (citée [1])."""
    if not sources:
        return ("Aucune source pertinente n'a été trouvée et le modèle de langage est indisponible. "
                "Merci de traiter ce ticket manuellement.")
    best = sources[0]
    res = best.get("resolution") or best.get("passage") or best.get("text", "")
    return f"Bonjour,\n\n{res.strip()} [1]\n\nCordialement,\nLe support"


def generate(prompt: str, max_tokens: int | None = None, fallback_sources: list[dict] | None = None) -> dict:
    """Génère une réponse : {"text","tokens_in","tokens_out","latency_ms","model"} (+ "error" en cas de repli).

    `fallback_sources` (optionnel) : sources classées, utilisées seulement par le repli extractif.
    """
    rag = get_config()["rag"]
    model = rag["ollama_model"]
    max_tokens = max_tokens or rag["max_new_tokens"]
    t0 = time.perf_counter()
    try:
        r = requests.post(
            rag["ollama_url"].rstrip("/") + "/api/generate",
            json=dict(model=model, prompt=prompt, stream=False, keep_alive=os.environ.get("OLLAMA_KEEP_ALIVE", KEEP_ALIVE),
                      options=dict(num_predict=int(max_tokens), temperature=float(rag["temperature"]))),
            timeout=(CONNECT_TIMEOUT_S, _timeout()),
        )
        r.raise_for_status()
        js = r.json()
        return dict(text=js.get("response", "").strip(), tokens_in=int(js.get("prompt_eval_count") or 0),
                    tokens_out=int(js.get("eval_count") or 0),
                    latency_ms=(time.perf_counter() - t0) * 1000, model=model)
    except (requests.RequestException, ValueError) as e:
        log.warning("Ollama indisponible (%s) : repli extractif", e)
        text = extractive_answer(fallback_sources)
        return dict(text=text, tokens_in=_n_tokens(prompt), tokens_out=_n_tokens(text),
                    latency_ms=(time.perf_counter() - t0) * 1000, model=FALLBACK_MODEL,
                    error=type(e).__name__)


def is_available(timeout: float = 3.0) -> bool:
    """Ollama répond-il et le modèle configuré est-il présent ?"""
    rag = get_config()["rag"]
    try:
        r = requests.get(rag["ollama_url"].rstrip("/") + "/api/tags", timeout=timeout)
        names = {m.get("name") for m in r.json().get("models", [])}
        m = rag["ollama_model"]
        return m in names or f"{m}:latest" in names
    except (requests.RequestException, ValueError):
        return False
