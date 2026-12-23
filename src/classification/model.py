"""Modèle multi-tâche : UN encodeur CamemBERT partagé + 3 têtes linéaires [REQ-C1-01].

Têtes : catégorie (5 classes), urgence (4), sentiment/frustration (3) ; listes d'étiquettes lues
dans `configs/config.yaml > labels`. Sauvegarde sous forme de répertoire :

    <dir>/encoder/        encodeur (save_pretrained)
    <dir>/tokenizer/      tokenizer (save_pretrained)
    <dir>/heads.pt        state_dict des 3 têtes
    <dir>/labels.json     étiquettes + hyperparamètres utiles à l'inférence (max_len)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from torch import nn

from src.common.config import get_config, path

TASKS = ("category", "urgency", "sentiment")


def default_labels() -> dict[str, list[str]]:
    """Étiquettes par tâche, dans l'ordre de la config."""
    lab = get_config()["labels"]
    return {"category": list(lab["categories"]), "urgency": list(lab["urgencies"]),
            "sentiment": list(lab["sentiments"])}


def _hf_cache() -> str:
    cache = str(path("hf_cache"))
    os.environ.setdefault("HF_HOME", cache)
    return cache


class MultiTaskClassifier(nn.Module):
    """Encodeur partagé ; chaque tête lit la représentation du token <s> (CLS)."""

    def __init__(self, encoder: nn.Module, labels: dict[str, list[str]], dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        self.labels = labels
        hidden = encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleDict({t: nn.Linear(hidden, len(labels[t])) for t in TASKS})

    @classmethod
    def from_pretrained_base(cls, base_model: str | None = None,
                             labels: dict[str, list[str]] | None = None) -> "MultiTaskClassifier":
        """Initialise depuis l'encodeur pré-entraîné (ex. camembert-base) avec des têtes neuves."""
        from transformers import AutoModel

        base_model = base_model or get_config()["classifier"]["base_model"]
        # pas de couche de pooling : seules les têtes lisent le token <s> (économie de mémoire GPU)
        encoder = AutoModel.from_pretrained(base_model, cache_dir=_hf_cache(), add_pooling_layer=False)
        return cls(encoder, labels or default_labels())

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_vec = self.dropout(out.last_hidden_state[:, 0])
        return {t: head(cls_vec) for t, head in self.heads.items()}

    # ------------------------------------------------------------------ persistance
    def save(self, directory: str | Path, tokenizer=None, extra: dict | None = None) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(d / "encoder")
        if tokenizer is not None:
            tokenizer.save_pretrained(d / "tokenizer")
        torch.save(self.heads.state_dict(), d / "heads.pt")
        meta = {"labels": self.labels, **(extra or {})}
        (d / "labels.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path, device: str = "cpu"):
        """Recharge (modèle, tokenizer, méta) depuis un répertoire de version."""
        from transformers import AutoModel, AutoTokenizer

        d = Path(directory)
        meta = json.loads((d / "labels.json").read_text(encoding="utf-8"))
        encoder = AutoModel.from_pretrained(d / "encoder", add_pooling_layer=False)
        model = cls(encoder, meta["labels"])
        model.heads.load_state_dict(torch.load(d / "heads.pt", map_location=device, weights_only=True))
        tokenizer = AutoTokenizer.from_pretrained(d / "tokenizer")
        model.to(device).eval()
        return model, tokenizer, meta
