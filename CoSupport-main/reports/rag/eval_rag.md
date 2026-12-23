# Évaluation RAG (REQ-D-03)

Date : 2026-12-16T22:31:10 — échantillon : 30 tickets historiques tenus à l'écart de la recherche — top-k = 4 — modèle(s) : support-gemma2

| Métrique | Valeur |
|---|---|
| Accuracy de recherche (hit@4, même sujet) | 100.0% |
| MRR | 0.983 |
| Part des top-k contenant une fiche FAQ | 96.7% |
| Grounding moyen (cos ≥ 0.55) | 51.7% |
| Taux de réponses non ancrées (grounding < 0.5) | 6.7% |
| Adoption telle quelle | 0.0% |
| Adoption modifiée | 100.0% |
| Rejet | 0.0% |
| Nombre d'actions d'adoption enregistrées | 1 |
| Latence moyenne par réponse | 29.5 s (p95 32.7 s) |
| Tokens moyens entrée / sortie | 390 / 76 |
| Coût estimé moyen (tarif de référence, ADR-06) | 0.000104 € |

## Lecture

- Accuracy = hit@k : un document du même sujet figure dans les k sources (ADR-13). Données synthétiques : les résolutions d'un même sujet sont proches, le score est donc optimiste.
- Grounding = part des phrases de la réponse dont la similarité cosinus (MiniLM) avec une source citée dépasse le seuil ; mesure sémantique, pas une vérification logique.
- Adoption : lue dans la table `adoption`, alimentée par les actions des agents dans l'interface (0 tant qu'aucune action n'a été enregistrée).
- `repli-extractif` = Ollama indisponible : la réponse reprend la résolution de la meilleure source.

## Exemples

**H05763** (clavier_souris) — sources H04815, H05426, H05288, KB023 — grounding 0.33 — 34.3 s

> Bonjour,
> 
> Nous comprenons la gêne occasionnée. Un périphérique de remplacement est disponible à l'accueil informatique sur présentation de votre badge. [1] La fiche FAQ [4] décrit également la marche à suivre.
> 
> N'hésitez pas à nous recontacter si le problème persiste.
> 
> Cordialement,
> Le support

**H00902** (synchronisation) — sources H00012, H03469, H01438, KB018 — grounding 0.50 — 26.4 s

> Bonjour,
> 
> Merci de nous avoir contactés. Forcez une synchronisation depuis Paramètres > Synchronisation > Tout resynchroniser. Les données du serveur font foi. [1] La fiche FAQ [4] décrit également la marche à suivre.
> 
> Si besoin, répondez simplement à ce message.
> 
> Cordialement,
> Le support

**H01739** (batterie) — sources H03239, H02213, H03413, KB024 — grounding 0.50 — 27.2 s

> Bonjour,
> 
> Nous comprenons la gêne occasionnée. Arrêtez d'utiliser l'appareil si la batterie gonfle. Un remplacement de batterie est planifié en priorité par le support matériel. [1] Vous trouverez le détail de la procédure dans la fiche FAQ [4].
> 
> Si besoin, répondez simplement à ce message.
> 
> Cordialement,
> Le support

