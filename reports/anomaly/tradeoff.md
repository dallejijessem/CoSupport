# Arbitrage faux positifs vs délai de détection (REQ-D-04, REQ-C3-02)

Généré le 2026-12-16 02:18 par `python -m evaluation.eval_anomaly`.

**Protocole.** Rejeu hors ligne du flux de démo (`data/demo/flux_demo.csv`, 578 tickets sur 8 h,
pic « vpn_panne_globale » à partir de 13:00, catégorie `reseau`,
92 tickets de pic) avec une fenêtre glissante de 30 min et un pas de
5 min en temps simulé ; même cœur de détection que la production (`simulate_offline` /
`run_detection`). Catégories : repli par centroïdes historiques (aucune utilisation de la vérité terrain).
Trafic calme : deux flux de 8 h générés avec d'autres graines (101, 202) sans pic ; flux « 303 » : autre graine avec pic.

- **Faux positif** : alerte émise avant le début du pic, ou sur une catégorie autre que celle du pic.
- **Délai** : instant simulé de la première vraie alerte − début du pic.
- **% vol. final du pic** : part des tickets du pic déjà arrivés au moment de la détection (« avant l'explosion du volume »).
- **% débit max** : tickets du pic dans la fenêtre au moment de la détection / maximum atteint plus tard.

| Réglage | Alertes (démo) | FP (démo) | Délai (min) | 1er signal | % vol. final du pic à la détection | % débit max du pic | FP trafic calme (16 h) | FP flux 303 | Délai flux 303 (min) |
|---|---|---|---|---|---|---|---|---|---|
| volume z>=2.0 | 6 | 3 | 75 | volume_categorie | 20.7 | 50 | 4 | 3 | 81 |
| volume z>=2.5 | 3 | 1 | 80 | volume_categorie | 29.3 | 71.4 | 0 | 2 | 81 |
| volume z>=3.0 | 2 | 0 | 80 | volume_categorie | 29.3 | 71.4 | 0 | 1 | 86 |
| volume z>=3.5 | 2 | 0 | 80 | volume_categorie | 29.3 | 71.4 | 0 | 0 | 86 |
| volume z>=4.0 | 2 | 0 | 80 | volume_categorie | 29.3 | 71.4 | 0 | 0 | 86 |
| volume z>=5.0 | 1 | 0 | 80 | volume_categorie | 29.3 | 71.4 | 0 | 0 | 86 |
| cluster mcs=4 nouv>=0.18 | 3 | 0 | 30 | cluster_emergent | 4.3 | 14.3 | 0 | 0 | 66 |
| cluster mcs=4 nouv>=0.2 | 3 | 0 | 30 | cluster_emergent | 4.3 | 14.3 | 0 | 0 | 66 |
| cluster mcs=4 nouv>=0.25 | 2 | 0 | 50 | cluster_emergent | 7.6 | 21.4 | 0 | 0 | 66 |
| cluster mcs=5 nouv>=0.2 | 3 | 0 | 30 | cluster_emergent | 4.3 | 14.3 | 0 | 0 | 66 |
| derive >=0.2 | 3 | 0 | 75 | derive_vocabulaire | 20.7 | 50 | 3 | 1 | 81 |
| derive >=0.25 | 3 | 0 | 75 | derive_vocabulaire | 20.7 | 50 | 0 | 0 | 86 |
| derive >=0.3 | 2 | 0 | 80 | derive_vocabulaire | 29.3 | 71.4 | 0 | 0 | 86 |
| derive >=0.4 | 2 | 0 | 85 | derive_vocabulaire | 33.7 | 82.1 | 0 | 0 | 86 |
| combine z>=2.0 + cluster(4, 0.20) + derive>=0.3 | 11 | 3 | 30 | cluster_emergent | 4.3 | 14.3 | 4 | 3 | 66 |
| combine z>=2.5 + cluster(4, 0.20) + derive>=0.3 | 8 | 1 | 30 | cluster_emergent | 4.3 | 14.3 | 0 | 2 | 66 |
| combine z>=3.0 + cluster(4, 0.20) + derive>=0.3 | 7 | 0 | 30 | cluster_emergent | 4.3 | 14.3 | 0 | 1 | 66 |
| combine z>=3.5 + cluster(4, 0.20) + derive>=0.3 **(recommandé)** | 7 | 0 | 30 | cluster_emergent | 4.3 | 14.3 | 0 | 0 | 66 |
| combine z>=4.0 + cluster(4, 0.20) + derive>=0.3 | 7 | 0 | 30 | cluster_emergent | 4.3 | 14.3 | 0 | 0 | 66 |
| combine z>=5.0 + cluster(4, 0.20) + derive>=0.3 | 6 | 0 | 30 | cluster_emergent | 4.3 | 14.3 | 0 | 0 | 66 |

## Recommandation

Réglage retenu : **combine z>=3.5 + cluster(4, 0.20) + derive>=0.3** — délai 30 min, 0 faux positif sur la démo,
0 sur 16 h de trafic calme ; à la détection, 4.3 % seulement du
volume final du pic est arrivé (14.3 % du débit maximal) : l'alerte précède l'explosion du volume.

Lecture : abaisser le seuil de z-score avance peu la détection mais fait apparaître des faux positifs sur trafic
calme ; le signal `cluster_emergent` (HDBSCAN sur les tickets éloignés des sujets historiques) est le plus précoce car il
réagit au **contenu** nouveau avant que le volume de la catégorie ne sorte du bruit ; le z-score de volume et la dérive de
vocabulaire confirment ensuite l'incident (et alertent si le sujet n'est pas nouveau).

## Validation semi-supervisée (étiquettes humaines)

Aucune alerte étiquetée en base pour l'instant : la précision humaine sera calculée dès que les agents auront qualifié des alertes (interface de revue, `label_alert`).

## Temps de calcul

Rejeu complet du flux de démo (≈96 fenêtres, 2 réglages HDBSCAN, dérive Evidently à chaque fenêtre) : 24.0 s, soit ≈ 0.12 s par fenêtre (CPU, embeddings pré-calculés). Évaluation totale : 134 s.
