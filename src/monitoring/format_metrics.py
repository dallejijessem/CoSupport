"""Métriques custom de format / complétude des tickets [LIV-03, REQ-D-01].

Ces métriques complètent la dérive des embeddings dans le rapport Evidently hebdomadaire :
une dégradation du format (tickets vides, sans sujet, en anglais...) dégrade aussi le classifieur (C1)
et la recherche (C2), sans forcément se voir dans les embeddings.

- `row_format_features(df)` : colonnes par ticket (utilisées comme colonnes Evidently dans le rapport) ;
- `format_metrics(df)`      : agrégats (dict) stockés dans `DriftRun.format_metrics`.

Heuristique de langue : ratio de mots-outils français vs anglais (aucune dépendance lourde).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# Seuil « très court » (caractères) : en dessous, le ticket est inexploitable pour C1/C2.
SHORT_CHARS = 15

# Identifiants métier : facture, commande, codes d'erreur (« erreur 809 », « code 500 »...).
ID_PATTERN = re.compile(r"\bF-\d+\b|\bCMD-\d+\b|\b(?:erreur|error|code)\s*\d{2,}\b", re.IGNORECASE)

FR_STOPWORDS = frozenset("""
le la les un une des du de d l au aux et ou mais donc car ni que qui quoi dont où ce cet cette ces
je j tu il elle on nous vous ils elles me m te t se s mon ma mes ton ta tes son sa ses notre nos votre vos leur leurs
est sont suis es être a ai as avons avez ont avoir pas ne n plus très bien aussi depuis pour par sur dans avec sans
sous chez entre vers en y ça cela ceci merci bonjour bonsoir cordialement impossible toujours encore tout tous toute
""".split())

EN_STOPWORDS = frozenset("""
the a an and or but of to in on at for with from by is are was were be been being have has had do does did
not no my your his her its our their this that these those it i you he she we they me him us them please help
hello hi thanks thank since working broken
""".split())

_TOKEN = re.compile(r"[a-zàâäçéèêëîïôöùûüÿœæ]+", re.IGNORECASE)
_EXCESS_PUNCT = re.compile(r"[!?]{2,}")


def _is_french(text: str) -> bool:
    """Heuristique : plus de mots-outils FR que EN (à défaut, présence d'accents)."""
    toks = [t.lower() for t in _TOKEN.findall(text)]
    if not toks:
        return False
    fr = sum(t in FR_STOPWORDS for t in toks)
    en = sum(t in EN_STOPWORDS for t in toks)
    if fr == en == 0:
        return bool(re.search(r"[àâçéèêëîïôùûœ]", text.lower()))
    return fr > en


def _is_shouting(text: str) -> bool:
    """Texte majoritairement en majuscules (>= 60 % des lettres, >= 10 lettres) ou ponctuation excessive (!!, ??)."""
    letters = [c for c in text if c.isalpha()]
    caps = len(letters) >= 10 and sum(c.isupper() for c in letters) / len(letters) >= 0.6
    return caps or bool(_EXCESS_PUNCT.search(text))


def row_format_features(df: pd.DataFrame) -> pd.DataFrame:
    """Colonnes de format par ticket (une ligne par ticket) [LIV-03].

    Attend au minimum une colonne `text` ; `subject` est optionnelle (absente = sujet manquant).
    Les colonnes booléennes sont codées 0/1 pour être exploitables par Evidently (dérive / résumé de colonne).
    """
    text = df["text"].fillna("").astype(str) if "text" in df else pd.Series([""] * len(df))
    if "subject" in df:
        subj = df["subject"]
        missing_subject = subj.isna() | (subj.fillna("").astype(str).str.strip() == "")
    else:
        missing_subject = pd.Series([True] * len(df), index=df.index)
    stripped = text.str.strip()
    out = pd.DataFrame(index=df.index)
    out["longueur_caracteres"] = stripped.str.len().astype(float)
    out["longueur_mots"] = stripped.str.split().str.len().fillna(0).astype(float)
    out["vide_ou_court"] = (out["longueur_caracteres"] < SHORT_CHARS).astype(int)
    out["sujet_manquant"] = missing_subject.astype(int).values
    out["identifiant_present"] = stripped.str.contains(ID_PATTERN).astype(int)
    out["langue_fr"] = stripped.map(_is_french).astype(int)
    out["majuscules_ponctuation"] = stripped.map(_is_shouting).astype(int)
    return out


def format_metrics(df: pd.DataFrame) -> dict:
    """Agrégats de format / complétude d'un lot de tickets [LIV-03].

    Retourne un dict JSON-sérialisable :
    n, longueur moyenne/médiane (caractères, mots), part vides/très courts (< 15 car.), part sujet manquant,
    part avec identifiant (F-…, CMD-…, « erreur NNN »), part détectée en français, part majuscules/ponctuation excessive.
    """
    feats = row_format_features(df)
    n = int(len(feats))
    if n == 0:
        return {"n": 0}

    def share(col: str) -> float:
        return round(float(feats[col].mean()), 4)

    return {
        "n": n,
        "longueur_moyenne_caracteres": round(float(feats["longueur_caracteres"].mean()), 1),
        "longueur_mediane_caracteres": round(float(np.median(feats["longueur_caracteres"])), 1),
        "longueur_moyenne_mots": round(float(feats["longueur_mots"].mean()), 1),
        "longueur_mediane_mots": round(float(np.median(feats["longueur_mots"])), 1),
        "part_vide_ou_court": share("vide_ou_court"),
        "part_sujet_manquant": share("sujet_manquant"),
        "part_identifiant_present": share("identifiant_present"),
        "part_francais": share("langue_fr"),
        "part_majuscules_ponctuation": share("majuscules_ponctuation"),
    }


# Libellés FR pour l'affichage (rapport HTML, Grafana)
LABELS = {
    "n": "Nombre de tickets",
    "longueur_moyenne_caracteres": "Longueur moyenne (caractères)",
    "longueur_mediane_caracteres": "Longueur médiane (caractères)",
    "longueur_moyenne_mots": "Longueur moyenne (mots)",
    "longueur_mediane_mots": "Longueur médiane (mots)",
    "part_vide_ou_court": f"Part vides / très courts (< {SHORT_CHARS} car.)",
    "part_sujet_manquant": "Part sans sujet",
    "part_identifiant_present": "Part avec identifiant (facture, commande, code erreur)",
    "part_francais": "Part détectée en français",
    "part_majuscules_ponctuation": "Part majuscules / ponctuation excessive",
}
