"""Jeu d'instructions pour l'adaptation QLoRA de Gemma-2-2B [REQ-C2-01].

Chaque exemple = (instruction, réponse) :
- instruction : exactement le prompt d'inférence (`suggest.build_prompt`) : ticket + 3 sources récupérées
  dans l'index (le ticket lui-même exclu) ;
- réponse : réponse d'agent en français dérivée de la résolution historique du ticket, qui cite la source
  du même sujet ([n]) ; si aucune source récupérée ne traite le sujet, la réponse le dit et annonce une
  transmission à l'équipe (on apprend au modèle à ne pas inventer).

Sorties : data/processed/sft.jsonl (~800) et data/processed/sft_eval.jsonl (~100), graine fixe.
Usage : python -m src.rag.build_sft_dataset [--n-train 800] [--n-eval 100]
Prérequis : index construit (python -m src.rag.index).
"""
from __future__ import annotations

import argparse
import json
import logging
import random

import pandas as pd

from src.common.config import data_path, get_config, team_for
from src.rag.suggest import build_prompt

log = logging.getLogger(__name__)
K_CONTEXT = 3

OPENINGS = [
    "Bonjour,\n\nMerci pour votre message.",
    "Bonjour,\n\nNous avons bien reçu votre demande.",
    "Bonjour,\n\nMerci de nous avoir contactés.",
    "Bonjour,\n\nNous comprenons la gêne occasionnée.",
]
CLOSINGS = [
    "N'hésitez pas à nous recontacter si le problème persiste.\n\nCordialement,\nLe support",
    "Nous restons à votre disposition.\n\nCordialement,\nLe support",
    "Si besoin, répondez simplement à ce message.\n\nCordialement,\nLe support",
]
FAQ_POINTER = ["Vous trouverez le détail de la procédure dans la fiche FAQ [{n}].",
               "La fiche FAQ [{n}] décrit également la marche à suivre."]


def make_answer(row, sources: list[dict], rng: random.Random) -> tuple[str, bool]:
    """Réponse cible + indicateur « appuyée par une source du même sujet »."""
    same = [i + 1 for i, s in enumerate(sources) if s.get("topic") and s["topic"] == row.topic]
    if not same:
        team = team_for(row.true_category) if row.true_category in get_config()["teams"] else "équipe concernée"
        return (f"{rng.choice(OPENINGS)} Les informations dont nous disposons ne couvrent pas précisément votre "
                f"situation. Votre demande est transmise à l'{team}, qui reviendra vers vous rapidement.\n\n"
                f"{rng.choice(CLOSINGS)}"), False
    ticket_refs = [n for n in same if sources[n - 1]["type"] == "ticket"]
    faq_refs = [n for n in same if sources[n - 1]["type"] == "faq"]
    main = (ticket_refs or faq_refs)[0]
    body = f"{row.resolution.strip()} [{main}]"
    if faq_refs and faq_refs[0] != main:
        body += " " + rng.choice(FAQ_POINTER).format(n=faq_refs[0])
    return f"{rng.choice(OPENINGS)} {body}\n\n{rng.choice(CLOSINGS)}", True


def build(n_train: int = 800, n_eval: int = 100) -> dict:
    from src.rag.retriever import get_retriever

    seed = get_config()["seed"]
    rng = random.Random(seed)
    df = pd.read_csv(data_path("raw", "tickets_historiques.csv"))
    df = df[df["resolution"].notna()].sample(n=n_train + n_eval, random_state=seed).reset_index(drop=True)
    retr = get_retriever()
    rows, n_supported = [], 0
    for r in df.itertuples(index=False):
        subject = r.subject if isinstance(r.subject, str) else None
        sources = retr.search(f"{subject or ''}\n{r.text}", k=K_CONTEXT, exclude_ids={str(r.id)})
        answer, supported = make_answer(r, sources, rng)
        n_supported += supported
        rows.append(dict(id=str(r.id), topic=r.topic, instruction=build_prompt(subject, r.text, sources),
                         output=answer, supported=supported))
    train, ev = rows[:n_train], rows[n_train:]
    out = {}
    for name, part in (("sft.jsonl", train), ("sft_eval.jsonl", ev)):
        p = data_path("processed", name)
        with open(p, "w", encoding="utf-8") as f:
            for x in part:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        out[name] = len(part)
    out["share_supported"] = round(n_supported / max(len(rows), 1), 3)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=800)
    ap.add_argument("--n-eval", type=int, default=100)
    a = ap.parse_args()
    print(json.dumps(build(a.n_train, a.n_eval), ensure_ascii=False))
