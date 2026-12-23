"""Inférence du classifieur multi-tâche + score de confiance [REQ-C1-01, REQ-C1-02].

`get_classifier()` renvoie un singleton qui se recharge quand `models/classifier/CURRENT` change
(ex. après un ré-entraînement Airflow, REQ-D-02). Confiance globale = min(conf_category,
conf_urgency) (ADR-09) : le sentiment n'empêche pas le routage.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import torch

from src.common.config import path

from .model import TASKS, MultiTaskClassifier


def models_root() -> Path:
    return path("classifier_dir")


def current_version() -> str | None:
    """Version pointée par models/classifier/CURRENT (None si aucun modèle entraîné)."""
    f = models_root() / "CURRENT"
    if not f.exists():
        return None
    v = f.read_text(encoding="utf-8").strip()
    return v or None


class Classifier:
    """Enveloppe d'inférence (CPU par défaut, CUDA si CLASSIFIER_DEVICE=cuda)."""

    def __init__(self, version: str, device: str | None = None, batch_size: int = 32):
        self.version = version
        self.device = device or os.environ.get("CLASSIFIER_DEVICE", "cpu")
        self.batch_size = batch_size
        self.model, self.tokenizer, meta = MultiTaskClassifier.load(models_root() / version, device=self.device)
        self.labels: dict[str, list[str]] = meta["labels"]
        self.max_len = int(meta.get("max_len", 128))
        if self.device == "cpu":
            torch.set_num_threads(max(1, min(os.cpu_count() or 1, 8)))

    @torch.no_grad()
    def predict(self, texts: list[str]) -> list[dict]:
        """Prédit catégorie, urgence, sentiment + probabilités pour une liste de textes."""
        results: list[dict] = []
        texts = [t if isinstance(t, str) and t.strip() else "(vide)" for t in texts]
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i:i + self.batch_size]
            enc = self.tokenizer(chunk, truncation=True, max_length=self.max_len, padding=True,
                                 return_tensors="pt").to(self.device)
            logits = self.model(enc["input_ids"], enc["attention_mask"])
            probs = {t: torch.softmax(logits[t].float(), dim=-1).cpu().numpy() for t in TASKS}
            for j in range(len(chunk)):
                row: dict = {"probs": {}}
                for t in TASKS:
                    p = probs[t][j]
                    k = int(p.argmax())
                    row[t] = self.labels[t][k]
                    row[f"conf_{t}"] = float(p[k])
                    row["probs"][t] = {lab: float(p[n]) for n, lab in enumerate(self.labels[t])}
                row["confidence"] = min(row["conf_category"], row["conf_urgency"])
                results.append(row)
        return results


_lock = threading.Lock()
_instance: Classifier | None = None


def get_classifier() -> Classifier:
    """Singleton ; recharge le modèle si CURRENT pointe vers une autre version."""
    global _instance
    version = current_version()
    if version is None:
        raise FileNotFoundError(
            f"No model in {models_root()}: run `python -m src.classification.train`.")
    with _lock:
        if _instance is None or _instance.version != version:
            _instance = Classifier(version)
        return _instance


def ticket_text(subject: str | None, text: str | None) -> str:
    """Texte d'entrée du modèle (identique à l'entraînement) : sujet + ". " + corps."""
    subject = subject if isinstance(subject, str) else ""
    text = text if isinstance(text, str) else ""
    subject, text = subject.strip(), text.strip()
    return f"{subject}. {text}" if subject else text
