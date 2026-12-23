# Évaluation RAG (REQ-D-03)

Date : 2026-12-16T03:00:04 — échantillon : 30 tickets historiques tenus à l'écart de la recherche — top-k = 4 — modèle(s) : gemma2:2b

| Métrique | Valeur |
|---|---|
| Accuracy de recherche (hit@4, même sujet) | 100.0% |
| MRR | 0.983 |
| Part des top-k contenant une fiche FAQ | 96.7% |
| Grounding moyen (cos ≥ 0.55) | 75.1% |
| Taux de réponses non ancrées (grounding < 0.5) | 3.3% |
| Adoption telle quelle | 0.0% |
| Adoption modifiée | 0.0% |
| Rejet | 0.0% |
| Nombre d'actions d'adoption enregistrées | 0 |
| Latence moyenne par réponse | 38.7 s (p95 53.9 s) |
| Tokens moyens entrée / sortie | 390 / 78 |
| Coût estimé moyen (tarif de référence, ADR-06) | 0.000105 € |

## Lecture

- Accuracy = hit@k : un document du même sujet figure dans les k sources (ADR-13). Données synthétiques : les résolutions d'un même sujet sont proches, le score est donc optimiste.
- Grounding = part des phrases de la réponse dont la similarité cosinus (MiniLM) avec une source citée dépasse le seuil ; mesure sémantique, pas une vérification logique.
- Adoption : lue dans la table `adoption`, alimentée par les actions des agents dans l'interface (0 tant qu'aucune action n'a été enregistrée).
- `repli-extractif` = Ollama indisponible : la réponse reprend la résolution de la meilleure source.

## Exemples

**H05763** (clavier_souris) — sources H04815, H05426, H05288, KB023 — grounding 0.50 — 21.2 s

> Bonjour, 
> 
> Nous avons résolu votre problème concernant votre souris sans fil. Un périphérique de remplacement est disponible à l'accueil informatique sur présentation de votre badge.  [1]
> 
> Cordialement, 
> 
> L'équipe support technique.

**H00902** (synchronisation) — sources H00012, H03469, H01438, KB018 — grounding 0.33 — 41.2 s

> Bonjour, 
> 
> Nous avons vérifié votre ticket et nous constatons que les modifications effectuées hier n'ont pas été synchronisées.  Pour résoudre ce problème, veuillez suivre ces étapes:
> 
> 1. **Allez dans Paramètres > Synchronisation > Tout resynchroniser.** Les données du serveur sont la source de vérité. [1] 
>  
> Si vous rencontrez toujours des difficultés, merci de nous contacter et nous pourrons vous aider plus précisément.  
> 
> Cordialement,
> 
> [Votre nom]

**H01739** (batterie) — sources H03239, H02213, H03413, KB024 — grounding 0.86 — 56.7 s

> Bonjour, 
> 
> Concernant votre problème de batterie, nous vous invitons à arrêter d'utiliser l'appareil si la batterie gonfle. Un remplacement de batterie est planifié en priorité par le support matériel [1].  
> 
> Veuillez noter que pour des questions plus spécifiques sur votre appareil, n'hésitez pas à consulter notre FAQ KB024 [4]. 
> 
> Cordialement,
> [Votre nom]
> 
> 
> **Sources:**
> [1] (Ticket résolu H03239) Batterie — Résolution : Arrêtez d'utiliser l'appareil si la batterie gonfle. Un remplacement de batterie est planifié en priorité par le support matériel.
> [4] (Fiche FAQ KB024) Batterie : que faire ? — Symptômes fréquents : la batterie de mon portable ne tient plus que 30 minutes; mon ordinateur ne charge plus; la batterie gonfle et le clavier se soulève.

