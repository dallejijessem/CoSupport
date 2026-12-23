"""Chargement de la configuration centrale (configs/config.yaml) + surcharges par variables d'environnement."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
CONFIG_PATH = Path(os.environ.get("CONFIG_PATH", ROOT / "configs" / "config.yaml"))


@lru_cache(maxsize=1)
def get_config() -> dict[str, Any]:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # Surcharges d'environnement (docker compose, tests)
    if os.environ.get("DATABASE_URL"):
        cfg["database"]["url"] = os.environ["DATABASE_URL"]
    if os.environ.get("OLLAMA_URL"):
        cfg["rag"]["ollama_url"] = os.environ["OLLAMA_URL"]
    if os.environ.get("OLLAMA_MODEL"):
        cfg["rag"]["ollama_model"] = os.environ["OLLAMA_MODEL"]
    if os.environ.get("CONFIDENCE_THRESHOLD"):
        cfg["classifier"]["confidence_threshold"] = float(os.environ["CONFIDENCE_THRESHOLD"])
    return cfg


def path(key: str) -> Path:
    """Chemin absolu d'une entrée de la section `paths`."""
    p = ROOT / get_config()["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p


def data_path(*parts: str) -> Path:
    p = path("data_dir").joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def team_for(category: str) -> str:
    """REQ-C1-03 : table de correspondance catégorie -> équipe."""
    return get_config()["teams"][category]["name"]


def category_for_team(team_name: str) -> str | None:
    for cat, t in get_config()["teams"].items():
        if t["name"] == team_name:
            return cat
    return None
