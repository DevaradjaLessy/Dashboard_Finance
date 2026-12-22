# Rapport de validation des modèles de prévision

_Généré le 2026-12-22 16:24 UTC par `python -m research.lab`. Cours réels (Yahoo Finance), 16 actifs, du 2000-01-03 au 2026-12-21._

## Protocole

- **Validation glissante** : pour chaque année de test depuis 2010, les modèles sont entraînés uniquement sur les données antérieures, avec une marge de purge égale à l'horizon.
- **Une observation toutes les 5 séances** par actif, pour limiter le recouvrement des fenêtres.
- **Étalon** : le taux de base de l'actif (sens) ; la volatilité du mois écoulé (volatilité).
- **Signification** : test sur les gains moyens par mois civil, réduit pour les horizons longs dont les fenêtres se recouvrent ; seuil t > 2.
- **Hors champ** : frais, glissement et liquidité (on mesure ici la qualité d'une prévision, pas une stratégie) ; biais de survivance (les actifs retenus existent encore aujourd'hui, ce qui flatte les taux de base).

## 1. Prévoir le sens du cours

Erreur = score de Brier (plus bas = mieux). Gain = amélioration relative face à l'étalon ; négatif = pire.

### Horizon : 1 semaine

| Modèle | Observations | Erreur (Brier) | Gain face à l'étalon | t | Significatif | Bon sens | Erreur de calibration |
|---|---|---|---|---|---|---|---|
| Taux de base (étalon) | 13688 | 0.2474 | +0.00 % | +0.00 | non | 55.3 % | 0.4 % |
| Tendance (moyenne 200 jours) | 13688 | 0.2481 | -0.28 % | -2.56 | non | 54.6 % | 0.9 % |
| Régression logistique | 13688 | 0.2477 | -0.13 % | -0.75 | non | 55.5 % | 0.3 % |
| Gradient boosting | 13688 | 0.2477 | -0.13 % | -0.92 | non | 55.2 % | 0.6 % |
| Moyenne des modèles | 13688 | 0.2473 | +0.04 % | +0.54 | non | 55.5 % | 0.2 % |

### Horizon : 1 mois

| Modèle | Observations | Erreur (Brier) | Gain face à l'étalon | t | Significatif | Bon sens | Erreur de calibration |
|---|---|---|---|---|---|---|---|
| Taux de base (étalon) | 13634 | 0.2427 | +0.00 % | +0.00 | non | 59.0 % | 1.5 % |
| Tendance (moyenne 200 jours) | 13634 | 0.2446 | -0.77 % | -3.56 | non | 58.4 % | 3.5 % |
| Régression logistique | 13634 | 0.2445 | -0.73 % | -2.56 | non | 58.8 % | 3.3 % |
| Gradient boosting | 13634 | 0.2454 | -1.11 % | -3.03 | non | 57.7 % | 3.9 % |
| Moyenne des modèles | 13634 | 0.2433 | -0.26 % | -1.71 | non | 59.0 % | 1.7 % |

### Horizon : 3 mois

| Modèle | Observations | Erreur (Brier) | Gain face à l'étalon | t | Significatif | Bon sens | Erreur de calibration |
|---|---|---|---|---|---|---|---|
| Taux de base (étalon) | 13500 | 0.2314 | +0.00 % | +0.00 | non | 65.1 % | 4.0 % |
| Tendance (moyenne 200 jours) | 13500 | 0.2358 | -1.89 % | -2.56 | non | 62.7 % | 6.2 % |
| Régression logistique | 13500 | 0.2329 | -0.62 % | -0.75 | non | 64.3 % | 3.0 % |
| Gradient boosting | 13500 | 0.2375 | -2.63 % | -2.10 | non | 62.7 % | 5.0 % |
| Moyenne des modèles | 13500 | 0.2326 | -0.49 % | -0.92 | non | 64.7 % | 3.9 % |

### Horizon : 6 mois

| Modèle | Observations | Erreur (Brier) | Gain face à l'étalon | t | Significatif | Bon sens | Erreur de calibration |
|---|---|---|---|---|---|---|---|
| Taux de base (étalon) | 13298 | 0.2221 | +0.00 % | +0.00 | non | 68.9 % | 5.6 % |
| Tendance (moyenne 200 jours) | 13298 | 0.2286 | -2.90 % | -1.65 | non | 66.0 % | 7.7 % |
| Régression logistique | 13298 | 0.221 | +0.52 % | +0.22 | non | 68.0 % | 4.6 % |
| Gradient boosting | 13298 | 0.231 | -4.02 % | -1.55 | non | 65.4 % | 8.9 % |
| Moyenne des modèles | 13298 | 0.2228 | -0.30 % | -0.21 | non | 68.2 % | 4.8 % |

### Horizon : 12 mois

| Modèle | Observations | Erreur (Brier) | Gain face à l'étalon | t | Significatif | Bon sens | Erreur de calibration |
|---|---|---|---|---|---|---|---|
| Taux de base (étalon) | 12895 | 0.2053 | +0.00 % | +0.00 | non | 74.3 % | 9.7 % |
| Tendance (moyenne 200 jours) | 12895 | 0.2135 | -3.99 % | -1.19 | non | 71.8 % | 13.4 % |
| Régression logistique | 12895 | 0.1984 | +3.35 % | +1.25 | non | 74.1 % | 5.4 % |
| Gradient boosting | 12895 | 0.2153 | -4.89 % | -0.89 | non | 70.0 % | 11.4 % |
| Moyenne des modèles | 12895 | 0.204 | +0.63 % | +0.47 | non | 73.9 % | 9.3 % |

## 2. Prévoir la volatilité du mois suivant

| Modèle | Observations | Erreur (points de volatilité) | Gain face à l'étalon | QLIKE | Biais (points) | Couverture d'une fourchette « 80 % » |
|---|---|---|---|---|---|---|
| Volatilité du mois écoulé (étalon) | 3223 | 11.35 | +0.0 % | 0.4555 | -0.08 | 78.3 % |
| Moyenne sur un an | 3223 | 11.4 | -0.4 % | 0.4125 | +1.46 | 83.9 % |
| Lissage exponentiel (EWMA) | 3223 | 10.66 | +6.1 % | 0.3701 | +0.38 | 80.5 % |
| GARCH(1,1) | 3223 | 10.81 | +4.8 % | 0.2978 | +2.57 | 85.8 % |
| Moyenne EWMA + GARCH | 3223 | 10.49 | +7.6 % | 0.3116 | +1.47 | 83.3 % |

**Fourchette calibrée** (Moyenne EWMA + GARCH, quantiles estimés sur le passé de chaque actif) : couverture réelle de 77.0 % pour 80 % visés, sur 2647 prévisions ; le cours est passé sous la borne basse dans 11.1 % des cas (10 % visés).

### Les fourchettes tiennent-elles à tous les horizons ?

Fourchette annoncée à 80 %, construite avec la volatilité EWMA et la racine du temps. Fenêtres sans recouvrement ; 10 % des cas sont attendus sous la borne basse.

| Horizon | Prévisions | Couverture, centrée sur le cours actuel | Couverture, avec la dérive passée | Sous la borne basse |
|---|---|---|---|---|
| 1 semaine | 13591 | 81.1 % | 81.4 % | 10.1 % |
| 1 mois | 3233 | 80.2 % | 80.3 % | 10.7 % |
| 3 mois | 1068 | 77.0 % | 79.1 % | 11.6 % |
| 6 mois | 528 | 72.0 % | 75.0 % | 13.3 % |
| 12 mois | 258 | 66.3 % | 71.3 % | 12.0 % |

## 3. Conclusions

- Sens du cours : aucun modèle, du plus simple au plus élaboré, ne bat de façon significative le simple taux de base hors échantillon, à aucun horizon. Ajouter de la complexité (réseaux de neurones, transformers) à ce stade augmenterait le risque de surapprentissage sans base mesurée.
- Le modèle le plus souple n'est pas le meilleur : pire résultat mesuré, Gradient boosting (-4.89 % face à l'étalon).
- Volatilité : elle se prévoit. Moyenne EWMA + GARCH réduit l'erreur de 7.6 % face à la simple reconduction du mois écoulé.
- Fourchettes de cours à un mois : annoncée à 80 %, la fourchette construite avec « Lissage exponentiel (EWMA) » contient réellement le cours 80.5 % du temps. La recalibrer par quantiles historiques n'apporte rien (77.0 %).
- Fourchettes selon l'horizon : couverture réelle à moins de 4 points des 80 % annoncés pour 1 semaine, 1 mois, 3 mois ; écart plus grand pour 6 mois (75.0 %), 12 mois (71.3 %). Une fourchette dit jusqu'où le cours peut aller, pas dans quel sens.
- Conséquence pour le produit : l'effort d'ingénierie doit porter sur le risque (volatilité, fourchettes, pertes extrêmes, taille de position), où la prévision a une valeur mesurée, et non sur un pronostic de sens.

## Actifs utilisés

SPY (Actions États-Unis (ETF)), QQQ (Technologie États-Unis (ETF)), IWM (Petites valeurs États-Unis (ETF)), EFA (Actions développées hors États-Unis (ETF)), EEM (Actions émergentes (ETF)), TLT (Obligations d'État longues (ETF)), GLD (Or (ETF)), ^FCHI (CAC 40), ^GDAXI (DAX), AAPL (Apple), MSFT (Microsoft), JPM (JPMorgan), XOM (ExxonMobil), MC.PA (LVMH), AIR.PA (Airbus), BTC-USD (Bitcoin)
