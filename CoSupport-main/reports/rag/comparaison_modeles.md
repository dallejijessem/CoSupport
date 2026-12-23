# Modèle de base vs modèle adapté QLoRA (REQ-C2-01, REQ-D-03)

Pipeline RAG complet, 30 tickets historiques tenus à l'écart de la recherche, mêmes sources top-4 pour les deux modèles. Grounding recalculé avec la même métrique (cos ≥ 0.55, non ancrée si score < 0.5).

| Métrique | gemma2:2b (base) | support-gemma2 (adapté) |
|---|---|---|
| Grounding moyen | 76.2% | 100.0% |
| Réponses non ancrées | 3.3% | 0.0% |
| Réponses citant une source [n] | 100% | 100% |
| Latence moyenne (CPU, Docker) | 38.7 s | 29.5 s |
| Latence p95 | 51.4 s | 32.5 s |
| Tokens générés (moyenne) | 78 | 76 |

Évaluation du notebook Colab (20 tickets d'évaluation, réponse de référence) :

| | Base | Adapté |
|---|---|---|
| ROUGE-L | 0.499 | 0.756 |
| Taux de citation | 90% | 100% |

## Lecture
- Le modèle adapté suit le format appris (accueil, réponse issue de la source citée, renvoi FAQ, formule de fin) :
  ROUGE-L nettement plus haut et citation systématique.
- Les formules d'accueil et les renvois vers une source ne sont pas des affirmations : la métrique de grounding
  les ignore (ADR-13), sinon elle pénaliserait le format appris sans rapport avec la fidélité aux sources.
- Données synthétiques : les deux modèles reprennent surtout la résolution de la source, l'écart de fidélité reste faible.
