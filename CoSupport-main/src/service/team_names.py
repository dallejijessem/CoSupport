"""Renommage des équipes (noms français historiques -> noms anglais CoSupport) [REQ-C1-03].

Idempotent : sans effet si la base utilise déjà les nouveaux noms. Appelé par `ensure_teams`
(pour ne jamais créer de doublons après le changement de config) et par `scripts/rename_teams.py`.
Les colonnes concernées n'ont pas de clé étrangère : on met à jour chaque table explicitement.
"""
from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.orm import Session

LEGACY_TEAM_NAMES: dict[str, str] = {
    "Équipe Facturation": "Billing Team",
    "Équipe Réseau & Infra": "Network & Infra Team",
    "Équipe Identité & Accès": "Identity & Access Team",
    "Équipe Applications": "Applications Team",
    "Équipe Support Matériel": "Hardware Support Team",
}

# (table, colonne, condition supplémentaire)
TEAM_COLUMNS = [
    ("predictions", "team", ""),
    ("alerts", "team", ""),
    ("corrections", "old_value", " AND field = 'team'"),
    ("corrections", "new_value", " AND field = 'team'"),
]


def rename_legacy_teams(session: Session) -> dict[str, int]:
    """Renomme anciens -> nouveaux noms dans toutes les tables. Retourne le nombre de lignes modifiées."""
    counts: dict[str, int] = {}

    def add(key: str, n: int) -> None:
        if n:
            counts[key] = counts.get(key, 0) + n

    for old, new in LEGACY_TEAM_NAMES.items():
        p = {"old": old, "new": new}
        has_old = session.execute(text("SELECT 1 FROM teams WHERE name = :old"), p).first()
        if has_old:
            if session.execute(text("SELECT 1 FROM teams WHERE name = :new"), p).first():
                # la nouvelle équipe existe déjà : on garde sa ligne, on reporte la charge ajoutée
                session.execute(text("UPDATE teams SET load_offset = load_offset + "
                                     "(SELECT load_offset FROM teams WHERE name = :old) WHERE name = :new"), p)
                add("teams", session.execute(text("DELETE FROM teams WHERE name = :old"), p).rowcount or 0)
            else:
                add("teams", session.execute(text("UPDATE teams SET name = :new WHERE name = :old"), p).rowcount or 0)
        for table, col, cond in TEAM_COLUMNS:
            n = session.execute(text(f"UPDATE {table} SET {col} = :new WHERE {col} = :old{cond}"), p).rowcount
            add(f"{table}.{col}", n or 0)
        n = session.execute(text("UPDATE alerts SET message = REPLACE(message, :old, :new) "
                                 "WHERE message LIKE :pat"), {**p, "pat": f"%{old}%"}).rowcount
        add("alerts.message", n or 0)
    if counts:
        session.flush()
    return counts
