# Évaluation RAG (REQ-D-03)

Date : 2026-12-16T02:21:03 — échantillon : 30 tickets historiques tenus à l'écart de la recherche — top-k = 4 — modèle(s) : repli-extractif

| Métrique | Valeur |
|---|---|
| Accuracy de recherche (hit@4, même sujet) | 100.0% |
| MRR | 0.983 |
| Part des top-k contenant une fiche FAQ | 96.7% |
| Grounding moyen (cos ≥ 0.55) | 100.0% |
| Taux de réponses non ancrées (grounding < 0.5) | 0.0% |
| Adoption telle quelle | 0.0% |
| Adoption modifiée | 0.0% |
| Rejet | 0.0% |
| Nombre d'actions d'adoption enregistrées | 0 |
| Latence moyenne par réponse | 0.0 s (p95 0.0 s) |
| Tokens moyens entrée / sortie | 228 / 25 |
| Coût estimé moyen (tarif de référence, ADR-06) | 0.000049 € |

## Lecture

- Accuracy = hit@k : un document du même sujet figure dans les k sources (ADR-13). Données synthétiques : les résolutions d'un même sujet sont proches, le score est donc optimiste.
- Grounding = part des phrases de la réponse dont la similarité cosinus (MiniLM) avec une source citée dépasse le seuil ; mesure sémantique, pas une vérification logique.
- Adoption : lue dans la table `adoption`, alimentée par les actions des agents dans l'interface (0 tant qu'aucune action n'a été enregistrée).
- `repli-extractif` = Ollama indisponible : la réponse reprend la résolution de la meilleure source.

## Exemples

**H05763** (clavier_souris) — sources H04815, H05426, H05288, KB023 — grounding 1.00 — 0.0 s

> Bonjour,
> 
> Un périphérique de remplacement est disponible à l'accueil informatique sur présentation de votre badge. [1]
> 
> Cordialement,
> Le support

**H00902** (synchronisation) — sources H00012, H03469, H01438, KB018 — grounding 1.00 — 0.0 s

> Bonjour,
> 
> Forcez une synchronisation depuis Paramètres > Synchronisation > Tout resynchroniser. Les données du serveur font foi. [1]
> 
> Cordialement,
> Le support

**H01739** (batterie) — sources H03239, H02213, H03413, KB024 — grounding 1.00 — 0.0 s

> Bonjour,
> 
> Arrêtez d'utiliser l'appareil si la batterie gonfle. Un remplacement de batterie est planifié en priorité par le support matériel. [1]
> 
> Cordialement,
> Le support

