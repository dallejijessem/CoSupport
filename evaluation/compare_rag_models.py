"""Comparaison modèle de base / modèle adapté QLoRA sur le pipeline RAG complet [REQ-C2-01, REQ-D-03].

Relit les réponses enregistrées par `evaluation.eval_rag` pour chaque modèle (mêmes 30 tickets, mêmes sources),
recalcule le grounding avec la version courante de `src.rag.grounding` (même métrique pour les deux) et écrit
`reports/rag/comparaison_modeles.md`.

    python -m evaluation.compare_rag_models \
        --base reports/rag/eval_rag_gemma2_base.json --adapte reports/rag/eval_rag.json
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from src.common.config import ROOT, get_config
from src.rag.grounding import grounding


def rescore(report: dict, docs: dict[str, dict]) -> dict:
    rows = []
    for d in report["details"]:
        sources = [docs[s] for s in d["sources"] if s in docs]
        g = grounding(d["answer"], sources)
        rows.append(dict(score=g["score"], grounded=g["grounded"], latency_s=d["latency_ms"] / 1000,
                         tokens_out=d["tokens_out"], cites=bool(g["cited"]), model=d["model"]))
    n = len(rows)
    lat = sorted(r["latency_s"] for r in rows)
    return dict(
        model=rows[0]["model"] if rows else "?", n=n,
        grounding=statistics.mean(r["score"] for r in rows),
        ungrounded=sum(not r["grounded"] for r in rows) / n,
        citation=sum(r["cites"] for r in rows) / n,
        latency=statistics.mean(lat), p95=lat[int(0.95 * (n - 1))],
        tokens_out=statistics.mean(r["tokens_out"] for r in rows),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="reports/rag/eval_rag_gemma2_base.json")
    ap.add_argument("--adapte", default="reports/rag/eval_rag.json")
    ap.add_argument("--out", default="reports/rag/comparaison_modeles.md")
    a = ap.parse_args()

    docs = {d["doc_id"]: d for d in json.loads((ROOT / "models" / "index" / "docs.json").read_text(encoding="utf-8"))}
    res = [rescore(json.loads((ROOT / p).read_text(encoding="utf-8")), docs) for p in (a.base, a.adapte)]
    nb = ROOT / "models" / "qlora_adapter" / "eval_avant_apres.json"
    nb_eval = json.loads(nb.read_text(encoding="utf-8")) if nb.exists() else None
    thr = get_config()["rag"]

    L = ["# Modèle de base vs modèle adapté QLoRA (REQ-C2-01, REQ-D-03)", "",
         f"Pipeline RAG complet, {res[0]['n']} tickets historiques tenus à l'écart de la recherche, mêmes sources top-4 "
         f"pour les deux modèles. Grounding recalculé avec la même métrique (cos ≥ {thr['grounding_threshold']}, "
         f"non ancrée si score < {thr['ungrounded_threshold']}).", "",
         f"| Métrique | {res[0]['model']} (base) | {res[1]['model']} (adapté) |", "|---|---|---|",
         f"| Grounding moyen | {res[0]['grounding']:.1%} | {res[1]['grounding']:.1%} |",
         f"| Réponses non ancrées | {res[0]['ungrounded']:.1%} | {res[1]['ungrounded']:.1%} |",
         f"| Réponses citant une source [n] | {res[0]['citation']:.0%} | {res[1]['citation']:.0%} |",
         f"| Latence moyenne (CPU, Docker) | {res[0]['latency']:.1f} s | {res[1]['latency']:.1f} s |",
         f"| Latence p95 | {res[0]['p95']:.1f} s | {res[1]['p95']:.1f} s |",
         f"| Tokens générés (moyenne) | {res[0]['tokens_out']:.0f} | {res[1]['tokens_out']:.0f} |"]
    if nb_eval:
        b, af = nb_eval["before"], nb_eval["after"]
        L += ["", f"Évaluation du notebook Colab ({nb_eval['n_eval']} tickets d'évaluation, réponse de référence) :", "",
              "| | Base | Adapté |", "|---|---|---|",
              f"| ROUGE-L | {b['rouge_l']:.3f} | {af['rouge_l']:.3f} |",
              f"| Taux de citation | {b['citation_rate']:.0%} | {af['citation_rate']:.0%} |"]
    L += ["", "## Lecture",
          "- Le modèle adapté suit le format appris (accueil, réponse issue de la source citée, renvoi FAQ, formule de fin) :",
          "  ROUGE-L nettement plus haut et citation systématique.",
          "- Les formules d'accueil et les renvois vers une source ne sont pas des affirmations : la métrique de grounding",
          "  les ignore (ADR-13), sinon elle pénaliserait le format appris sans rapport avec la fidélité aux sources.",
          "- Données synthétiques : les deux modèles reprennent surtout la résolution de la source, l'écart de fidélité reste faible."]
    out = ROOT / a.out
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:13]))
    print(f"\n-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
