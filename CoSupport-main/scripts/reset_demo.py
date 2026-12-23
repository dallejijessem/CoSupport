"""Remet la démo à zéro : supprime les tickets du flux/démo et leurs traces, garde l'historique, le modèle et l'index."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.db import session_scope  # noqa: E402
from src.service.seed import reset_demo  # noqa: E402

if __name__ == "__main__":
    with session_scope() as s:
        reset_demo(s)
    print("Démo réinitialisée.")
