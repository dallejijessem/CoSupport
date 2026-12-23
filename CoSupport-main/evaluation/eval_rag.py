"""Évaluation du RAG [REQ-D-03, ADR-13].

Métriques :
(a) accuracy de recherche = hit@k (un document récupéré a le même sujet que le ticket ; les fiches FAQ portent
    leur sujet) + MRR (rang du premier document du bon sujet) ;
(b) grounding moyen des réponses générées (SLM via Ollama, ou repli extractif avec --no-llm) ;
(c) taux de réponses non ancrées (grounding < rag.ungrounded_threshold) ;
(d) taux d'adoption lus dans la table `adoption` (telle_quelle / modifiee / rejetee ; 0 si vide) ;
+ latence moyenne, tokens moyens et coût estimé (ADR-06).

Échantillon : tickets historiques tirés avec la graine fixe ; chacun est exclu de la recherche (doc_id),
ce qui en fait un jeu « tenu à l'écart » sans reconstruire l'index.
Usage : python -m evaluation.eval_rag [--n 40] [--no-llm]
Sorties : reports/rag/eval_rag.json et reports/rag/eval_rag.md
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime

import numpy as np
import pandas as pd

from src.common.config import data_path, get_config, path

log = logging.getLogger(__name__)


def retrieval_metrics(topic: str, hits: list[dict]) -> tuple[int, float]:
    ranks = [i + 1 for i, h in enumerate(hits) if h.get("topic") == topic]
    return (1 if ranks else 0), (1.0 / ranks[0] if ranks else 0.0)


def adoption_rates() -> dict:
    """Taux d'adoption par statut (REQ-D-03) ; 0 si la table est vide ou la base injoignable."""
    out = dict(n=0, telle_quelle=0.0, modifiee=0.0, rejetee=0.0, source="db")
    try:
        from sqlalchemy import func

        from src.common.db import Adoption, session_scope

        with session_scope() as s:
            counts = dict(s.query(Adoption.status, func.count()).group_by(Adoption.status).all())
    except Exception as e:
        log.warning("Adoption : base indisponible (%s)", e)
        out["source"] = "indisponible"
        return out
    n = sum(counts.values())
    out["n"] = n
    for k in ("telle_quelle", "modifiee", "rejetee"):
        out[k] = round(counts.get(k, 0) / n, 4) if n else 0.0
    return out


def evaluate(n: int = 40, use_llm: bool = True) -> dict:
    from src.rag.generator import is_available
    from src.rag.retriever import get_retriever
    from src.rag.suggest import answer_query, cost_eur

    cfg = get_config()
    k = cfg["rag"]["top_k"]
    df = pd.read_csv(data_path("raw", "tickets_historiques.csv"))
    sample = df[df["resolution"].notna()].sample(n=n, random_state=cfg["seed"] + 1)
    retr = get_retriever()
    llm_up = use_llm and is_available()
    if use_llm and not llm_up:
        log.warning("Ollama/modèle indisponible : les réponses utiliseront le repli extractif")
    rows = []
    t_start = time.perf_counter()
    for i, r in enumerate(sample.itertuples(index=False)):
        subject = r.subject if isinstance(r.subject, str) else None
        res = answer_query(subject, r.text, k=k, exclude_ids={str(r.id)}, use_llm=llm_up)
        hit, rr = retrieval_metrics(r.topic, res["sources"])
        g, gr = res["generation"], res["grounding"]
        rows.append(dict(ticket_id=r.id, topic=r.topic, hit=hit, rr=rr,
                         n_faq_in_topk=sum(s["type"] == "faq" for s in res["sources"]),
                         grounding=gr["score"], grounded=gr["grounded"], latency_ms=g["latency_ms"],
                         tokens_in=g["tokens_in"], tokens_out=g["tokens_out"], model=g["model"],
                         answer=g["text"], sources=[s["doc_id"] for s in res["sources"]]))
        log.info("[%d/%d] %s hit=%d grounding=%.2f %.0f ms (%s)", i + 1, n, r.id, hit, gr["score"],
                 g["latency_ms"], g["model"])
    d = pd.DataFrame(rows)
    models = sorted(d["model"].unique().tolist())
    report = dict(
        date=datetime.now().isoformat(timespec="seconds"), n=n, top_k=k,
        index=retr.meta, llm_requested=use_llm, models=models,
        retrieval=dict(hit_at_k=round(d["hit"].mean(), 4), mrr=round(d["rr"].mean(), 4),
                       share_with_faq=round((d["n_faq_in_topk"] > 0).mean(), 4)),
        generation=dict(grounding_mean=round(d["grounding"].mean(), 4),
                        ungrounded_rate=round(1 - d["grounded"].mean(), 4),
                        grounding_threshold=cfg["rag"]["grounding_threshold"],
                        ungrounded_threshold=cfg["rag"]["ungrounded_threshold"],
                        latency_ms_mean=round(d["latency_ms"].mean(), 1),
                        latency_ms_p95=round(float(np.percentile(d["latency_ms"], 95)), 1),
                        tokens_in_mean=round(d["tokens_in"].mean(), 1),
                        tokens_out_mean=round(d["tokens_out"].mean(), 1),
                        cost_eur_mean=cost_eur(d["tokens_in"].mean(), d["tokens_out"].mean())),
        adoption=adoption_rates(),
        hit_by_topic=d.groupby("topic")["hit"].mean().round(3).to_dict(),
        wall_time_s=round(time.perf_counter() - t_start, 1),
        examples=rows[:3],
    )
    out_dir = path("reports_dir") / "rag"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_rag.json").write_text(json.dumps(dict(report, details=rows), ensure_ascii=False, indent=2,
                                                      default=str), encoding="utf-8")
    (out_dir / "eval_rag.md").write_text(to_markdown(report), encoding="utf-8")
    return report


def to_markdown(r: dict) -> str:
    ret, gen, ad = r["retrieval"], r["generation"], r["adoption"]
    lines = [
        "# Évaluation RAG (REQ-D-03)", "",
        f"Date : {r['date']} — échantillon : {r['n']} tickets historiques tenus à l'écart de la recherche "
        f"— top-k = {r['top_k']} — modèle(s) : {', '.join(r['models'])}", "",
        "| Métrique | Valeur |", "|---|---|",
        f"| Accuracy de recherche (hit@{r['top_k']}, même sujet) | {ret['hit_at_k']:.1%} |",
        f"| MRR | {ret['mrr']:.3f} |",
        f"| Part des top-k contenant une fiche FAQ | {ret['share_with_faq']:.1%} |",
        f"| Grounding moyen (cos ≥ {gen['grounding_threshold']}) | {gen['grounding_mean']:.1%} |",
        f"| Taux de réponses non ancrées (grounding < {gen['ungrounded_threshold']}) | {gen['ungrounded_rate']:.1%} |",
        f"| Adoption telle quelle | {ad['telle_quelle']:.1%} |",
        f"| Adoption modifiée | {ad['modifiee']:.1%} |",
        f"| Rejet | {ad['rejetee']:.1%} |",
        f"| Nombre d'actions d'adoption enregistrées | {ad['n']} |",
        f"| Latence moyenne par réponse | {gen['latency_ms_mean'] / 1000:.1f} s (p95 {gen['latency_ms_p95'] / 1000:.1f} s) |",
        f"| Tokens moyens entrée / sortie | {gen['tokens_in_mean']:.0f} / {gen['tokens_out_mean']:.0f} |",
        f"| Coût estimé moyen (tarif de référence, ADR-06) | {gen['cost_eur_mean']:.6f} € |",
        "",
        "## Lecture", "",
        "- Accuracy = hit@k : un document du même sujet figure dans les k sources (ADR-13). Données synthétiques : "
        "les résolutions d'un même sujet sont proches, le score est donc optimiste.",
        "- Grounding = part des phrases de la réponse dont la similarité cosinus (MiniLM) avec une source citée "
        "dépasse le seuil ; mesure sémantique, pas une vérification logique.",
        "- Adoption : lue dans la table `adoption`, alimentée par les actions des agents dans l'interface "
        "(0 tant qu'aucune action n'a été enregistrée).",
        "- `repli-extractif` = Ollama indisponible : la réponse reprend la résolution de la meilleure source.",
        "",
        "## Exemples", "",
    ]
    for e in r["examples"]:
        lines += [f"**{e['ticket_id']}** ({e['topic']}) — sources {', '.join(e['sources'])} — grounding "
                  f"{e['grounding']:.2f} — {e['latency_ms'] / 1000:.1f} s", "", "> " + e["answer"].replace("\n", "\n> "), ""]
    return "\n".join(lines) + "\n"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Évaluation RAG (REQ-D-03)")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--no-llm", action="store_true", help="réponses extractives (sans Ollama)")
    a = ap.parse_args()
    r = evaluate(a.n, use_llm=not a.no_llm)
    print(json.dumps({k: r[k] for k in ("retrieval", "generation", "adoption", "models", "wall_time_s")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
