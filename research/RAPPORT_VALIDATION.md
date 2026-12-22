# Rapport de validation des modèles de prévision

_Généré le 2026-12-22 16:56 UTC par `python -m research.lab`. Cours réels (Yahoo Finance), 16 actifs, du 2000-01-03 au 2026-12-22._

## Protocole

- **Validation glissante** : pour chaque année de test depuis 2010, les modèles sont entraînés uniquement sur les données antérieures, avec une marge de purge égale à l'horizon.
- **Une observation toutes les 5 séances** par actif, pour limiter le recouvrement des fenêtres.
- **Étalon** : le taux de base de l'actif (sens) ; la volatilité du mois écoulé (volatilité).
- **Signification** : test sur les gains moyens par mois civil, réduit pour les horizons longs dont les fenêtres se recouvrent ; seuil t > 2.
- **Hors champ** : frais, glissement et liquidité (on mesure ici la qualité d'une prévision, pas une stratégie).
- **Biais connus** : les actifs retenus existent encore aujourd'hui, ce qui flatte les taux de base ; la période de test est globalement haussière.

## 1. Prévoir le sens du cours

Erreur = score de Brier (plus bas = mieux). Gain = amélioration relative face à l'étalon ; négatif = pire.

### Horizon : 1 semaine

| Modèle | Observations | Erreur (Brier) | Gain face à l'étalon | t | Significatif | Bon sens | Erreur de calibration |
|---|---|---|---|---|---|---|---|
| Taux de base (étalon) | 13688 | 0.2474 | +0.00 % | +0.00 | non | 55.3 % | 0.4 % |
| Tendance (moyenne 200 jours) | 13688 | 0.2481 | -0.28 % | -2.56 | non | 54.6 % | 0.9 % |
| Régression logistique | 13688 | 0.2477 | -0.13 % | -0.75 | non | 55.5 % | 0.3 % |
| Gradient boosting | 13688 | 0.2477 | -0.12 % | -0.90 | non | 55.2 % | 0.5 % |
| Moyenne des modèles | 13688 | 0.2473 | +0.04 % | +0.54 | non | 55.5 % | 0.2 % |

### Horizon : 1 mois

| Modèle | Observations | Erreur (Brier) | Gain face à l'étalon | t | Significatif | Bon sens | Erreur de calibration |
|---|---|---|---|---|---|---|---|
| Taux de base (étalon) | 13634 | 0.2427 | +0.00 % | +0.00 | non | 59.0 % | 1.5 % |
| Tendance (moyenne 200 jours) | 13634 | 0.2446 | -0.77 % | -3.56 | non | 58.4 % | 3.5 % |
| Régression logistique | 13634 | 0.2445 | -0.73 % | -2.56 | non | 58.8 % | 3.3 % |
| Gradient boosting | 13634 | 0.2453 | -1.10 % | -2.99 | non | 57.7 % | 4.0 % |
| Moyenne des modèles | 13634 | 0.2433 | -0.26 % | -1.69 | non | 59.0 % | 1.8 % |

### Horizon : 3 mois

| Modèle | Observations | Erreur (Brier) | Gain face à l'étalon | t | Significatif | Bon sens | Erreur de calibration |
|---|---|---|---|---|---|---|---|
| Taux de base (étalon) | 13503 | 0.2314 | +0.00 % | +0.00 | non | 65.1 % | 4.0 % |
| Tendance (moyenne 200 jours) | 13503 | 0.2358 | -1.89 % | -2.56 | non | 62.7 % | 6.2 % |
| Régression logistique | 13503 | 0.2329 | -0.62 % | -0.75 | non | 64.3 % | 3.0 % |
| Gradient boosting | 13503 | 0.2376 | -2.66 % | -2.13 | non | 62.6 % | 5.1 % |
| Moyenne des modèles | 13503 | 0.2326 | -0.50 % | -0.93 | non | 64.7 % | 3.9 % |

### Horizon : 6 mois

| Modèle | Observations | Erreur (Brier) | Gain face à l'étalon | t | Significatif | Bon sens | Erreur de calibration |
|---|---|---|---|---|---|---|---|
| Taux de base (étalon) | 13298 | 0.2221 | +0.00 % | +0.00 | non | 68.9 % | 5.6 % |
| Tendance (moyenne 200 jours) | 13298 | 0.2286 | -2.90 % | -1.65 | non | 66.0 % | 7.7 % |
| Régression logistique | 13298 | 0.221 | +0.52 % | +0.22 | non | 68.0 % | 4.6 % |
| Gradient boosting | 13298 | 0.2311 | -4.06 % | -1.56 | non | 65.4 % | 8.7 % |
| Moyenne des modèles | 13298 | 0.2228 | -0.30 % | -0.21 | non | 68.2 % | 4.8 % |

### Horizon : 12 mois

| Modèle | Observations | Erreur (Brier) | Gain face à l'étalon | t | Significatif | Bon sens | Erreur de calibration |
|---|---|---|---|---|---|---|---|
| Taux de base (étalon) | 12896 | 0.2053 | +0.00 % | +0.00 | non | 74.3 % | 9.7 % |
| Tendance (moyenne 200 jours) | 12896 | 0.2134 | -3.99 % | -1.19 | non | 71.8 % | 13.4 % |
| Régression logistique | 12896 | 0.1984 | +3.35 % | +1.25 | non | 74.1 % | 5.4 % |
| Gradient boosting | 12896 | 0.2153 | -4.90 % | -0.89 | non | 70.0 % | 11.3 % |
| Moyenne des modèles | 12896 | 0.204 | +0.63 % | +0.47 | non | 73.9 % | 9.3 % |

## 2. Prévoir la volatilité du mois suivant

| Modèle | Observations | Erreur (points de volatilité) | Gain face à l'étalon | QLIKE | Biais (points) | Couverture d'une fourchette « 80 % » |
|---|---|---|---|---|---|---|
| Volatilité du mois écoulé (étalon) | 3223 | 11.35 | +0.0 % | 0.4555 | -0.08 | 78.3 % |
| Moyenne sur un an | 3223 | 11.4 | -0.4 % | 0.4125 | +1.46 | 83.9 % |
| Lissage exponentiel (EWMA) | 3223 | 10.66 | +6.1 % | 0.3701 | +0.38 | 80.5 % |
| GARCH(1,1) | 3223 | 10.81 | +4.8 % | 0.2978 | +2.57 | 85.8 % |
| Moyenne EWMA + GARCH | 3223 | 10.49 | +7.6 % | 0.3116 | +1.47 | 83.3 % |

**Fourchette calibrée** (Moyenne EWMA + GARCH, quantiles estimés sur le passé de chaque actif) : couverture réelle de 77.0 % pour 80 % visés, sur 2647 prévisions ; le cours est passé sous la borne basse dans 11.1 % des cas (10 % visés).

### Les fourchettes affichées par l'application tiennent-elles ?

Fourchette annoncée à 80 %, construite comme dans `opportunity.price_ranges`. Fenêtres sans recouvrement ; 10 % des cas sont attendus sous la borne basse.

| Horizon | Prévisions | Couverture réelle | Sous la borne basse | Actif le moins bien couvert | Avec une loi normale : couverture | sous la borne basse | actif le moins bien couvert |
|---|---|---|---|---|---|---|---|
| 1 semaine | 13442 (16 actifs) | 79.3 % | 10.5 % | XOM (77.3 %) | 80.8 % | 8.7 % | QQQ (78.9 %) |
| 1 mois | 3155 (16 actifs) | 79.0 % | 10.1 % | MC.PA (74.6 %) | 80.6 % | 7.6 % | BTC-USD (70.6 %) |
| 3 mois | 959 (16 actifs) | 77.8 % | 9.8 % | XOM (71.6 %) | 78.7 % | 6.0 % | AAPL (68.7 %) |

## 3. Conclusions

- Sens du cours, de 1 semaine à 3 mois : aucun des modèles testés ne bat le taux de base hors échantillon. À ces horizons, le nombre d'observations est suffisant pour qu'un signal modeste ait été détecté s'il existait dans ces variables.
- Sens du cours, à 6 et 12 mois : résultat NON CONCLUANT, et non « absence de signal ». Les fenêtres se recouvrent trop pour trancher ; le meilleur écart mesuré (Régression logistique, +3.35 %, t = 1.25) n'est pas significatif mais mérite un test sur un univers plus large.
- Le modèle le plus souple n'est pas le meilleur : pire résultat mesuré, Gradient boosting (-4.90 % face à l'étalon).
- Volatilité : elle se prévoit. Moyenne EWMA + GARCH réduit l'erreur de 7.6 % face à la simple reconduction du mois écoulé.
- Fourchettes de cours annoncées à 80 %, calibrées sur le passé de chaque actif : couverture réelle — 1 semaine : 79.3 % (sous la borne basse 10.5 %, pire actif XOM (77.3 %)), 1 mois : 79.0 % (sous la borne basse 10.1 %, pire actif MC.PA (74.6 %)), 3 mois : 77.8 % (sous la borne basse 9.8 %, pire actif XOM (71.6 %)). Elles disent jusqu'où le cours peut aller, pas dans quel sens ; la couverture varie d'un actif à l'autre, et un actif à l'historique court est moins bien servi.
- Portée de ces résultats : seize actifs qui existent encore aujourd'hui (biais de survivance), une période de test 2010-2026 globalement haussière, des variables tirées des seuls cours, aucun réglage d'hyperparamètres. Les critères fondamentaux et de valorisation n'ont pas été testés.
- Conséquence pour le produit : l'effort porte sur le risque (volatilité, fourchettes, pertes extrêmes, taille de position), où la prévision a une valeur mesurée ; aucun pronostic de sens n'est affiché.

## Actifs utilisés

SPY (Actions États-Unis (ETF)), QQQ (Technologie États-Unis (ETF)), IWM (Petites valeurs États-Unis (ETF)), EFA (Actions développées hors États-Unis (ETF)), EEM (Actions émergentes (ETF)), TLT (Obligations d'État longues (ETF)), GLD (Or (ETF)), ^FCHI (CAC 40), ^GDAXI (DAX), AAPL (Apple), MSFT (Microsoft), JPM (JPMorgan), XOM (ExxonMobil), MC.PA (LVMH), AIR.PA (Airbus), BTC-USD (Bitcoin)
