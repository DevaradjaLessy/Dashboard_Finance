# Moteur de prévision : rapport de validation

_Généré par `python -m research.engine_lab`. 254 actifs, cours jusqu'au 2026-12-22, tests hors échantillon depuis 2010 : à chaque date de test, une méthode ne voit que le passé._

Limites communes à tout ce qui suit : les actifs testés existent encore aujourd'hui (biais de survivance), la période est globalement haussière, et les prévisions d'un même mois se ressemblent d'un actif à l'autre — les tests de signification sont donc calculés par blocs de temps, pas observation par observation.

## Phase A — Quelle prévision de volatilité ?

Volatilité des 21 séances suivantes, 16 actifs. « t face à l'EWMA » : au-dessus de 2, le modèle fait significativement mieux que le lissage exponentiel simple.

| Modèle | Erreur (points) | Gain face à l'étalon | QLIKE | Biais (points) | t face à l'EWMA |
|---|---|---|---|---|---|
| Volatilité du mois écoulé (étalon) | 11.35 | +0.0 % | 0.4555 | -0.08 | -4.01 |
| Lissage exponentiel (EWMA) | 10.66 | +6.1 % | 0.3701 | 0.38 | 0.0 |
| EWMA avec retour vers l'habituel | 10.33 | +9.0 % | 0.3256 | 1.06 | 3.81 |
| GARCH(1,1) | 10.81 | +4.8 % | 0.2978 | 2.57 | -0.59 |
| GJR-GARCH (asymétrique) | 10.91 | +3.9 % | 0.2952 | 2.78 | -0.9 |
| EGARCH (asymétrique) | 10.62 | +6.5 % | 0.298 | 3.02 | 0.19 |
| Moyenne EWMA + GJR | 10.41 | +8.3 % | 0.3037 | 1.58 | 2.09 |

**Décision.** Le lissage exponentiel avec retour vers la volatilité habituelle est retenu : meilleure erreur, gain significatif, et aucun paramètre à estimer. Les modèles GARCH asymétriques (GJR, EGARCH) n'apportent pas de gain d'erreur qui justifie une dépendance et une estimation de plus ; ils restent dans le laboratoire.

## Phases A et B — Fourchettes de cours à 80 %

Le score d'intervalle récompense une fourchette à la fois juste et étroite (plus bas = mieux). « Gain » et « t » se lisent face à la méthode en place avant ce travail (passé de l'actif seul).

| Horizon | Méthode | Prévisions | Couverture | Sous la borne basse | Au-dessus | Largeur moyenne | Score | Gain | t |
|---|---|---|---|---|---|---|---|---|---|
| 1 semaine | Loi normale, volatilité du moment | 215140 | 80.6 % | 8.9 % | 10.5 % | 9.1 % | 13.17 | -0.1 % | -0.62 |
| 1 semaine | Passé de l'actif seul, volatilité du moment | 215140 | 79.3 % | 10.4 % | 10.2 % | 8.8 % | 13.15 | +0.0 % | 0.0 |
| 1 semaine | Passé de l'actif + référence, volatilité du moment | 215140 | 79.3 % | 10.4 % | 10.2 % | 8.8 % | 13.15 | +0.0 % | 3.61 |
| 1 semaine | Passé de l'actif + référence, retour vers la volatilité habituelle | 215140 | 79.2 % | 10.5 % | 10.3 % | 8.7 % | 13.12 | +0.3 % | 8.9 |
| 1 semaine | Idem, bornes par régime de volatilité | 215140 | 78.7 % | 10.7 % | 10.6 % | 8.5 % | 13.08 | +0.5 % | 3.67 |
| 1 semaine | Historique brut de l'actif (sans volatilité prévue) | 215140 | 83.8 % | 8.1 % | 8.1 % | 9.5 % | 13.77 | -4.7 % | -5.17 |
| 1 mois | Loi normale, volatilité du moment | 53667 | 78.8 % | 8.4 % | 12.8 % | 18.6 % | 27.48 | -0.4 % | -1.13 |
| 1 mois | Passé de l'actif seul, volatilité du moment | 53667 | 77.7 % | 10.7 % | 11.5 % | 18.2 % | 27.37 | +0.0 % | 0.0 |
| 1 mois | Passé de l'actif + référence, volatilité du moment | 53667 | 77.8 % | 10.7 % | 11.4 % | 18.2 % | 27.31 | +0.2 % | 4.31 |
| 1 mois | Passé de l'actif + référence, retour vers la volatilité habituelle | 53667 | 77.3 % | 10.9 % | 11.8 % | 17.6 % | 27.03 | +1.2 % | 5.54 |
| 1 mois | Idem, bornes par régime de volatilité | 53667 | 76.9 % | 11.0 % | 12.1 % | 17.0 % | 26.9 | +1.7 % | 3.63 |
| 1 mois | Historique brut de l'actif (sans volatilité prévue) | 53667 | 82.3 % | 8.3 % | 9.3 % | 19.2 % | 27.68 | -1.1 % | -1.4 |
| 3 mois | Loi normale, volatilité du moment | 53032 | 78.1 % | 6.5 % | 15.4 % | 32.3 % | 47.99 | -1.8 % | -2.67 |
| 3 mois | Passé de l'actif seul, volatilité du moment | 53032 | 77.7 % | 10.0 % | 12.3 % | 31.7 % | 47.13 | +0.0 % | 0.0 |
| 3 mois | Passé de l'actif + référence, volatilité du moment | 53032 | 78.2 % | 10.1 % | 11.7 % | 31.7 % | 46.6 | +1.1 % | 3.8 |
| 3 mois | Passé de l'actif + référence, retour vers la volatilité habituelle | 53032 | 77.2 % | 10.2 % | 12.6 % | 29.7 % | 45.57 | +3.3 % | 4.97 |
| 3 mois | Idem, bornes par régime de volatilité | 53032 | 77.1 % | 10.2 % | 12.7 % | 29.1 % | 45.55 | +3.3 % | 4.99 |
| 3 mois | Historique brut de l'actif (sans volatilité prévue) | 53032 | 82.4 % | 8.0 % | 9.6 % | 33.3 % | 46.78 | +0.7 % | 0.61 |
| 6 mois | Loi normale, volatilité du moment | 52236 | 76.3 % | 5.1 % | 18.6 % | 45.4 % | 72.12 | -1.5 % | -1.92 |
| 6 mois | Passé de l'actif seul, volatilité du moment | 52236 | 76.6 % | 6.7 % | 16.7 % | 45.7 % | 71.07 | +0.0 % | 0.0 |
| 6 mois | Passé de l'actif + référence, volatilité du moment | 52236 | 78.7 % | 9.3 % | 12.0 % | 46.3 % | 68.41 | +3.6 % | 2.87 |
| 6 mois | Passé de l'actif + référence, retour vers la volatilité habituelle | 52236 | 77.4 % | 9.1 % | 13.5 % | 42.7 % | 66.8 | +5.9 % | 5.68 |
| 6 mois | Idem, bornes par régime de volatilité | 52236 | 77.5 % | 9.2 % | 13.3 % | 42.8 % | 67.17 | +5.4 % | 5.57 |
| 6 mois | Historique brut de l'actif (sans volatilité prévue) | 52236 | 81.8 % | 7.8 % | 10.4 % | 48.7 % | 69.8 | +1.7 % | 1.33 |
| 12 mois | Loi normale, volatilité du moment | 50636 | 71.5 % | 4.0 % | 24.5 % | 64.0 % | 121.67 | +0.0 % | 0.0 |
| 12 mois | Passé de l'actif seul, volatilité du moment | 50636 | 71.5 % | 4.0 % | 24.5 % | 64.0 % | 121.67 | +0.0 % | 0.0 |
| 12 mois | Passé de l'actif + référence, volatilité du moment | 50636 | 79.4 % | 7.9 % | 12.7 % | 70.8 % | 108.73 | +10.6 % | 3.78 |
| 12 mois | Passé de l'actif + référence, retour vers la volatilité habituelle | 50636 | 77.7 % | 7.6 % | 14.7 % | 64.8 % | 107.39 | +11.7 % | 5.16 |
| 12 mois | Idem, bornes par régime de volatilité | 50636 | 78.0 % | 7.5 % | 14.5 % | 64.9 % | 108.06 | +11.2 % | 5.13 |
| 12 mois | Historique brut de l'actif (sans volatilité prévue) | 50636 | 80.8 % | 7.1 % | 12.0 % | 75.0 % | 115.6 | +5.0 % | 2.09 |

### Par régime de volatilité

Une méthode unique donne des fourchettes trop étroites par temps calme et trop larges en crise. Les bornes par régime corrigent ce défaut jusqu'à trois mois.

| Horizon | Régime | Couverture — Méthode précédente | Couverture — Sans régime | Couverture — Par régime |
|---|---|---|---|---|
| 1 semaine | calme | 76.4 % | 76.6 % | 78.1 % |
| 1 semaine | tendu | 83.0 % | 82.4 % | 79.3 % |
| 1 semaine | crise | 88.7 % | 88.0 % | 82.1 % |
| 1 mois | calme | 73.1 % | 73.8 % | 75.8 % |
| 1 mois | tendu | 83.8 % | 81.6 % | 78.3 % |
| 1 mois | crise | 92.2 % | 89.9 % | 81.6 % |
| 3 mois | calme | 71.9 % | 73.9 % | 75.1 % |
| 3 mois | tendu | 85.5 % | 81.3 % | 79.5 % |
| 3 mois | crise | 94.4 % | 89.9 % | 83.2 % |
| 6 mois | calme | 70.9 % | 75.4 % | 75.0 % |
| 6 mois | tendu | 84.5 % | 79.6 % | 81.0 % |
| 6 mois | crise | 93.2 % | 87.3 % | 84.0 % |
| 12 mois | calme | 65.2 % | 77.1 % | 75.6 % |
| 12 mois | tendu | 80.7 % | 78.7 % | 81.9 % |
| 12 mois | crise | 88.9 % | 79.5 % | 81.2 % |

### Modèle retenu (champion)

Volatilité avec retour vers l'habituel ; bornes par régime jusqu'à trois mois, bornes simples au-delà.

| Horizon | Couverture | Sous la borne basse | Au-dessus | Couverture par actif (1er décile / médiane / 9e décile) |
|---|---|---|---|---|
| 1 semaine | 78.7 % | 10.7 % | 10.6 % | 76.8 % / 78.8 % / 80.6 % |
| 1 mois | 76.9 % | 11.0 % | 12.1 % | 72.8 % / 77.0 % / 81.2 % |
| 3 mois | 77.1 % | 10.2 % | 12.7 % | 71.9 % / 77.1 % / 82.1 % |
| 6 mois | 77.4 % | 9.1 % | 13.5 % | 71.0 % / 77.8 % / 83.6 % |
| 12 mois | 77.7 % | 7.6 % | 14.7 % | 68.1 % / 78.2 % / 86.6 % |

**Lecture honnête.** La couverture réelle va de 76.9 à 78.7 % pour 80 % annoncés : l'objectif du plan (78 à 82 % à tous les horizons) est approché, pas atteint partout. Le manque vient du haut de la fourchette, dépassé plus souvent que prévu sur une période haussière ; la borne basse, celle qui compte pour le risque, est franchie environ 1 fois sur 10 comme annoncé jusqu'à six mois, et moins souvent à douze mois. D'un actif à l'autre la couverture varie de plusieurs points : le journal des prévisions suit cet écart en conditions réelles.

### Actifs à l'historique court

Dates de test où l'actif avait moins de 40 fenêtres indépendantes : la référence multi-actifs remplace avantageusement la loi normale à partir d'un mois.

| Horizon | Méthode | Prévisions | Couverture | Sous la borne basse | Score |
|---|---|---|---|---|---|
| 1 semaine | Passé de l'actif seul, volatilité du moment | 657 | 81.3 % | 7.9 % | 23.35 |
| 1 semaine | Passé de l'actif + référence, retour vers la volatilité habituelle | 657 | 77.2 % | 11.1 % | 23.71 |
| 1 mois | Passé de l'actif seul, volatilité du moment | 818 | 77.6 % | 6.2 % | 44.46 |
| 1 mois | Passé de l'actif + référence, retour vers la volatilité habituelle | 818 | 77.6 % | 9.3 % | 42.47 |
| 3 mois | Passé de l'actif seul, volatilité du moment | 4555 | 77.3 % | 6.5 % | 64.78 |
| 3 mois | Passé de l'actif + référence, retour vers la volatilité habituelle | 4555 | 78.9 % | 9.7 % | 60.31 |
| 6 mois | Passé de l'actif seul, volatilité du moment | 35652 | 75.9 % | 5.6 % | 70.81 |
| 6 mois | Passé de l'actif + référence, retour vers la volatilité habituelle | 35652 | 77.6 % | 9.2 % | 65.55 |
| 12 mois | Passé de l'actif seul, volatilité du moment | 50636 | 71.5 % | 4.0 % | 121.67 |
| 12 mois | Passé de l'actif + référence, retour vers la volatilité habituelle | 50636 | 77.7 % | 7.6 % | 107.39 |

## Phase C — Perte à un jour du portefeuille

« Perte dépassée 1 jour sur 20 » : elle doit l'être 5 % du temps, et pas par grappes. Le test de Kupiec juge le premier point (conforme si p > 0,01).

| Portefeuille | Méthode | Jours testés | Dépassements | p (Kupiec) | Dépassement le lendemain d'un dépassement | Pire mois |
|---|---|---|---|---|---|---|
| 60 % actions, 40 % obligations | Historique brut (3 ans) | 4268 | 4.78 % | 0.5061 | 15.7 % | 8 dépassements |
| 60 % actions, 40 % obligations | Ajustée à la volatilité du moment | 4268 | 4.99 % | 0.9776 | 9.4 % | 5 dépassements |
| Technologie américaine | Historique brut (3 ans) | 4268 | 4.69 % | 0.3418 | 8.0 % | 9 dépassements |
| Technologie américaine | Ajustée à la volatilité du moment | 4268 | 5.13 % | 0.6953 | 5.5 % | 5 dépassements |
| Grandes valeurs françaises | Historique brut (3 ans) | 4344 | 4.51 % | 0.1337 | 15.3 % | 8 dépassements |
| Grandes valeurs françaises | Ajustée à la volatilité du moment | 4344 | 5.06 % | 0.8458 | 12.7 % | 5 dépassements |
| Diversifié mondial | Historique brut (3 ans) | 4268 | 4.29 % | 0.0288 | 12.0 % | 8 dépassements |
| Diversifié mondial | Ajustée à la volatilité du moment | 4268 | 5.01 % | 0.9664 | 7.5 % | 5 dépassements |
| Vingt actions au hasard | Historique brut (3 ans) | 4103 | 4.17 % | 0.0119 | 16.4 % | 9 dépassements |
| Vingt actions au hasard | Ajustée à la volatilité du moment | 4103 | 4.85 % | 0.658 | 10.6 % | 5 dépassements |

**Décision.** La mesure ajustée à la volatilité du moment est retenue : 4.85 à 5.13 % de dépassements sur les cinq portefeuilles, et des mauvaises journées moins regroupées. Les grappes ne disparaissent pas : après un dépassement, un autre reste plus probable que 5 %.

## Phase D — Retour sur le sens du cours

Protocole fixé avant de regarder les résultats : deux horizons, deux modèles, seuil t > 2.5 (quatre tests). Les comptes des sociétés ne sont pas utilisés : la source gratuite ne les fournit pas « tels que connus à la date », et les employer ferait regarder le futur.

### 6 mois — Hausse du cours (principal)

| Modèle | Observations | Erreur (Brier) | Gain face à l'étalon | t | Blocs gagnants | Bon sens |
|---|---|---|---|---|---|---|
| Taux de base de l'actif (étalon) | 49565 | 0.2272 | +0.00 % | 0.0 | 0 sur 34 | 65.5 % |
| Régression logistique, cours seuls | 49565 | 0.2271 | +0.02 % | -0.11 | 17 sur 34 | 65.9 % |
| Régression logistique, cours + macro | 49565 | 0.2313 | -1.82 % | -1.39 | 16 sur 34 | 63.9 % |

### 6 mois — Mieux que la médiane (exploratoire)

| Modèle | Observations | Erreur (Brier) | Gain face à l'étalon | t | Blocs gagnants | Bon sens |
|---|---|---|---|---|---|---|
| Taux de base de l'actif (étalon) | 49565 | 0.252 | +0.00 % | 0.0 | 0 sur 34 | 51.8 % |
| Régression logistique, cours seuls | 49565 | 0.2491 | +1.16 % | 1.95 | 19 sur 34 | 52.5 % |
| Régression logistique, cours + macro | 49565 | 0.2489 | +1.23 % | 1.98 | 19 sur 34 | 52.7 % |

### 12 mois — Hausse du cours (principal)

| Modèle | Observations | Erreur (Brier) | Gain face à l'étalon | t | Blocs gagnants | Bon sens |
|---|---|---|---|---|---|---|
| Taux de base de l'actif (étalon) | 48041 | 0.2138 | +0.00 % | 0.0 | 0 sur 17 | 69.7 % |
| Régression logistique, cours seuls | 48041 | 0.2105 | +1.57 % | 1.46 | 11 sur 17 | 70.7 % |
| Régression logistique, cours + macro | 48041 | 0.2153 | -0.70 % | 0.41 | 9 sur 17 | 69.4 % |

### 12 mois — Mieux que la médiane (exploratoire)

| Modèle | Observations | Erreur (Brier) | Gain face à l'étalon | t | Blocs gagnants | Bon sens |
|---|---|---|---|---|---|---|
| Taux de base de l'actif (étalon) | 48041 | 0.2569 | +0.00 % | 0.0 | 0 sur 17 | 51.8 % |
| Régression logistique, cours seuls | 48041 | 0.2487 | +3.19 % | 2.5 | 12 sur 17 | 53.4 % |
| Régression logistique, cours + macro | 48041 | 0.2486 | +3.23 % | 2.53 | 12 sur 17 | 53.2 % |

**Décision.** Sur la cible principale, aucun modèle ne bat le taux de base de façon significative (meilleur résultat : +1.57 %, t = 1.46). Le critère du plan n'est pas rempli : le produit n'affichera pas de pronostic de sens, et la phase E (apprentissage profond) n'est pas engagée. Ajouter des variables macroéconomiques dégrade le résultat.

**Piste exploratoire, non admise.** Prévoir si un actif fera mieux que la médiane des autres donne un gain faible mais régulier à douze mois. Ce test n'était pas le test principal et son seuil est tout juste atteint : il devra être confirmé sur des données nouvelles avant toute utilisation.

## Ce que le produit utilise

- Fourchettes de cours : modèle champion `fourchettes-v2` (forecasting.py), référence multi-actifs dans `engine_reference.json`.
- Modèles en observation (challengers), enregistrés chaque soir sans être affichés : `fourchettes-v1` (méthode précédente) et `fourchettes-v2-sans-regime`.
- Risque du portefeuille : perte à un jour ajustée à la volatilité du moment (portfolio_risk.py).
- Surveillance : chaque fourchette émise est jugée à l'échéance (forecast_journal.py) ; un écart durable aux 80 % annoncés déclenche une alerte de dérive. Remplacer le champion reste une décision humaine.
