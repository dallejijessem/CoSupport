# Rapport d'évaluation du classifieur — v20261216-212009

Exigences : REQ-C1-01 (modèle multi-tâche, F1 macro, matrices de confusion), REQ-C1-02 (seuil de confiance), REQ-D-02 (ré-entraînement avec corrections).

## Contexte

- Modèle : `camembert-base` — un encodeur partagé + 3 têtes (catégorie, urgence, sentiment) — initialisé depuis `v20261216-021822`
- Déclencheur : `recette` — ré-entraînement : oui
- Exemples : 2003 entraînement (dont 3 issus de 2 corrections humaines), 600 validation, 600 test
- Époques : 1 — taille de lot : 16 — lr : 3e-05 — max_len : 128
- Matériel : `cpu` — durée d'entraînement : 903 s
- Jeu de test : 10 % de l'historique, stratifié par catégorie, identique entre versions (graine fixe).

## Résultats par tâche (jeu de test)

| Tâche | Exactitude | F1 macro |
|---|---|---|
| Catégorie | 0.953 | 0.954 |
| Urgence | 0.892 | 0.898 |
| Sentiment / frustration | 0.942 | 0.939 |

### Catégorie

| Classe | Précision | Rappel | F1 | Support |
|---|---|---|---|---|
| facturation | 0.982 | 0.974 | 0.978 | 115 |
| reseau | 0.981 | 0.922 | 0.951 | 115 |
| compte_acces | 0.938 | 0.955 | 0.946 | 110 |
| applicatif | 0.926 | 0.958 | 0.942 | 118 |
| materiel | 0.944 | 0.958 | 0.951 | 142 |

![Matrice de confusion Catégorie](confusion_category_v20261216-212009.png)

### Urgence

| Classe | Précision | Rappel | F1 | Support |
|---|---|---|---|---|
| basse | 0.847 | 0.881 | 0.864 | 151 |
| moyenne | 0.858 | 0.900 | 0.878 | 249 |
| haute | 0.979 | 0.897 | 0.936 | 156 |
| critique | 0.974 | 0.864 | 0.916 | 44 |

![Matrice de confusion Urgence](confusion_urgency_v20261216-212009.png)

### Sentiment / frustration

| Classe | Précision | Rappel | F1 | Support |
|---|---|---|---|---|
| neutre | 0.907 | 1.000 | 0.951 | 341 |
| insatisfait | 1.000 | 0.838 | 0.912 | 167 |
| frustre | 1.000 | 0.913 | 0.955 | 92 |

![Matrice de confusion Sentiment / frustration](confusion_sentiment_v20261216-212009.png)

## Analyse du seuil de confiance (REQ-C1-02, ADR-09)

Confiance = min(probabilité max catégorie, probabilité max urgence). Sous le seuil, le ticket n'est pas routé automatiquement et part en file de revue humaine.

| Seuil | Part en revue | Tickets routés auto | Routage correct (auto) | Urgence correcte (auto) | Routage correct (revue) |
|---|---|---|---|---|---|
| 0.40 | 0.3% | 598 | 0.953 | 0.895 | 1.000 |
| 0.45 | 1.0% | 594 | 0.955 | 0.897 | 0.833 |
| 0.50 | 3.8% | 577 | 0.955 | 0.906 | 0.913 |
| 0.55 | 6.3% | 562 | 0.954 | 0.920 | 0.947 |
| 0.60 **(retenu)** | 8.7% | 548 | 0.953 | 0.925 | 0.962 |
| 0.65 | 10.3% | 538 | 0.952 | 0.933 | 0.968 |
| 0.70 | 14.5% | 513 | 0.951 | 0.945 | 0.966 |
| 0.75 | 18.0% | 492 | 0.949 | 0.947 | 0.972 |
| 0.80 | 22.7% | 464 | 0.950 | 0.963 | 0.963 |
| 0.85 | 33.7% | 398 | 0.955 | 0.980 | 0.951 |
| 0.90 | 50.3% | 298 | 0.953 | 0.983 | 0.954 |

Lecture : de 0.40 à 0.90, la part en revue passe de 0.3% à 50.3% ; l'exactitude de l'urgence sur les tickets routés automatiquement passe de 0.895 à 0.983 et celle du routage (catégorie) de 0.953 à 0.953. Une erreur de catégorie qui ne baisse pas avec le seuil vient surtout du bruit d'étiquetage injecté (5 %, ADR-01) : ces tickets sont prédits avec confiance mais leur étiquette est fausse. Le seuil retenu limite la charge de revue tout en filtrant les tickets ambigus.

Limite : données synthétiques (ADR-01), les scores sont optimistes par rapport à des tickets réels.
