# Moteur de prévision : audit de l'existant et plan

_Document de conception. Il répond à la demande d'un « moteur de prédiction de niveau
avancé » en partant de ce qui a été mesuré, pas de la réputation des modèles. Les
résultats cités viennent de `research/RAPPORT_VALIDATION.md` (validation glissante,
16 actifs, cours réels depuis 2000)._

## 1. Ce que la mesure impose

| Objet de la prévision | Résultat hors échantillon | Décision |
|---|---|---|
| Sens du cours, 1 semaine à 3 mois | Aucun des modèles testés ne bat le taux de base. Le gradient boosting et la règle de tendance font moins bien que lui. | Pas de pronostic de sens dans le produit. La seule probabilité de hausse affichée est le taux de base. |
| Sens du cours, 6 et 12 mois | Non concluant : les fenêtres se recouvrent trop pour trancher. Meilleur indice : régression logistique à 12 mois, +3,35 % d'erreur en moins, non significatif (t = 1,25). | Question ouverte, à reprendre sur un univers élargi (phase D). |
| Volatilité à 1 mois | Elle se prévoit : EWMA et GARCH réduisent l'erreur de 5 à 8 % face à la reconduction du mois écoulé ; leur moyenne est la meilleure. | Le moteur prédictif est d'abord un moteur de volatilité. |
| Fourchette de cours à 80 %, calibrée sur le passé de chaque actif | Couverture réelle de 79 % (1 semaine), 79 % (1 mois), 78 % (3 mois) ; borne basse franchie 10 % du temps, comme annoncé. Selon l'actif, la couverture va de 72 à 85 %. Avec une simple loi normale, le bitcoin tombait à 71 %. | Fourchettes affichées jusqu'à 3 mois. Au-delà, méthode à construire avant affichage. |

Conséquence : « prévoir » veut dire ici annoncer une fourchette et un risque
calibrés, et vérifier ensuite qu'ils l'étaient. Un moteur qui annoncerait des hausses
« à 68 % » serait plus impressionnant et moins vrai.

## 2. Audit de l'existant face aux douze livrables demandés

| Livrable | État | Où |
|---|---|---|
| 1. Moteur prédictif fonctionnel | Partiel : fourchettes à 1 semaine, 1 mois, 3 mois | `opportunity.py` |
| 2. Plusieurs modèles complémentaires | Partiel : quatre modèles de sens et quatre de volatilité, dans le laboratoire seulement | `research/lab.py` |
| 3. Comparaison des modèles | Fait, même protocole pour tous | `research/lab.py` |
| 4. Prévision probabiliste | Partiel : fourchettes et probabilité de perte de 10 % ; queues de distribution supposées normales | `opportunity.py` |
| 5. Régimes de marché | Absent (seule une étiquette de tendance existe) | — |
| 6. Gestion des risques | Fait pour l'essentiel : VaR, CVaR, pire baisse, bêta, corrélations, quatre scénarios | `portfolio_risk.py` |
| 7. Scanner d'opportunités | Fait, sous forme de grille de lecture explicable | `opportunity.py` |
| 8. Backtesting | Fait pour les prévisions (validation glissante, test glissant par actif) ; absent pour des stratégies de trading, volontairement | `agents/backtest.py`, `research/lab.py` |
| 9. Laboratoire de recherche | Fait, extensible par simple ajout d'une fonction | `research/lab.py` |
| 10. Interface simple | Fait : fiche d'un actif en page d'accueil | `views/opportunites.py` |
| 11. Documentation | Fait | `README.md`, ce document |
| 12. Rapport de validation | Fait, régénérable | `research/RAPPORT_VALIDATION.md` |
| Surveillance des modèles (dérive, versions) | Absent pour les fourchettes ; présent pour les verdicts (jugement à 7 et 30 jours) | `database.py` |

## 3. Évaluation des familles de modèles

« Testé » = mesuré dans le laboratoire. « Non testé » = jugement de conception, à
confirmer par la mesure avant toute intégration.

| Famille | Testé ? | Constat ou attente | Coût et données | Décision |
|---|---|---|---|---|
| Taux de base | Oui | Étalon ; bien calibré à court terme | Nul | Retenu |
| Moyennes mobiles, tendance | Oui | Moins bon que l'étalon à tous les horizons | Nul | Écarté comme prévision ; gardé comme description |
| Configurations similaires | Oui (test glissant par actif) | Pas mieux que l'étalon sur SPY, BTC, or, Airbus | Faible | Gardé pour illustrer, sans crédit prédictif |
| Régression logistique régularisée | Oui | Non significatif ; seul indice de signal à 12 mois | Faible | À retester sur un univers élargi (phase D) |
| Gradient boosting (scikit-learn ; XGBoost, LightGBM et CatBoost sont de la même famille) | Oui | Le plus mauvais des modèles testés : il apprend du bruit | Moyen | Écarté tant qu'aucune variable nouvelle n'apporte de signal |
| Moyenne de modèles | Oui | Aucun gain : moyenner des modèles sans signal ne crée pas de signal | Faible | Pondération dynamique réservée aux modèles validés |
| GARCH(1,1), EWMA | Oui | Gain de 5 à 8 % sur la volatilité ; meilleur score QLIKE pour GARCH | Faible | Retenus |
| EGARCH, GJR-GARCH | Non | Captent l'asymétrie (la volatilité monte plus après une baisse) ; gain attendu modeste | Faible | À tester (phase A) |
| ARIMA, SARIMA, lissage exponentiel, filtre de Kalman sur les rendements | Non | Les rendements quotidiens sont proches d'un bruit blanc : gain improbable sur le sens | Faible | Test de confirmation peu coûteux, priorité basse |
| VAR, séries multivariées | Non | Utile pour la volatilité et les corrélations conjointes, pas pour le sens | Moyen | Phase C, côté risque |
| Modèles de Markov cachés, régimes | Non | Pertinents pour adapter les fourchettes à l'état du marché | Moyen | Phase B, jugés sur la calibration |
| LSTM, GRU, CNN, Transformers, TFT, N-BEATS, N-HiTS | Non | Environ 20 000 observations et aucun signal trouvé par des modèles simples : fort risque de surapprentissage | Élevé (GPU, réglages, maintenance) | Différés ; condition d'entrée en phase E |
| Sentiment, NLP sur l'actualité | Non mesuré | Présent (agent actualités), sans historique pour le valider | Moyen | Enregistrer le score chaque jour, mesurer après six mois |
| Monte-Carlo | Présent | Remélange par blocs de rendements réels | Faible | Retenu |
| Parité de risque, variance minimale | Non | Allocation robuste : n'exige aucune prévision de rendement | Faible | Phase C |
| Moyenne-variance, Black-Litterman | Non | Très sensibles aux rendements espérés, que rien ici ne sait prévoir | Moyen | Écartés, sauf vues explicites de l'utilisateur |
| VaR, CVaR, tests de résistance | Présents (historiques) | À rendre conditionnels à la volatilité prévue | Faible | Phase C |

## 4. Architecture cible

```
registre de modèles (nom, version, horizon, objet prévu)
      │
      ├── prévisions émises ──► journal (SQLite) : fourchette, date, version
      │                               │
      │                               ▼
      │                 contrôle a posteriori : le cours est-il resté dans la fourchette ?
      │                               │
      ▼                               ▼
pondération entre modèles validés ◄── couverture réelle, dérive, alerte de dégradation
      │
      ▼
fiche de l'actif : fourchettes par horizon, risque, désaccord entre modèles affiché
```

Règles de fonctionnement :

- **Admission** : un modèle n'entre dans le produit que s'il bat son étalon en validation glissante, sur des périodes qu'il n'a pas vues.
- **Champion et challenger** : une nouvelle version tourne en parallèle sans être affichée, et ne remplace l'ancienne qu'après validation explicite.
- **Désaccord visible** : quand deux modèles validés divergent, la fiche montre les deux fourchettes.
- **Surveillance** : la couverture réelle des fourchettes émises est suivie en continu ; un écart durable aux 80 % annoncés déclenche une alerte de dérive.

## 5. Plan par phases, dans l'ordre

| Phase | Contenu | Critère de réussite mesurable |
|---|---|---|
| A. Volatilité et fourchettes | EGARCH et GJR ; queues épaisses (loi de Student ou simulation historique filtrée) ; méthode propre pour 6 et 12 mois ; journal des fourchettes émises | Couverture entre 78 et 82 % à tous les horizons ; fréquence sous la borne basse proche de 10 % |
| B. Régimes de marché | Deux ou trois états (calme, tendu, crise) par modèle de Markov caché ou seuils de volatilité ; fourchettes conditionnelles au régime | Meilleure couverture dans chaque régime qu'avec un modèle unique |
| C. Risque du portefeuille | VaR et CVaR conditionnelles ; scénarios à −5, −10, −20 et −30 %, hausse des taux, choc sectoriel ; parité de risque et variance minimale | Nombre de dépassements de la VaR conforme au niveau annoncé |
| D. Retour sur le sens du cours | Univers d'au moins 200 actifs, sociétés disparues comprises si une source le permet ; variables fondamentales et macroéconomiques ; horizons de 6 et 12 mois | Gain significatif face au taux de base, sinon abandon définitif |
| E. Apprentissage profond | Seulement si la phase D trouve un signal | Battre la régression logistique en validation glissante |
| F. Surveillance | Dérive des données et des modèles, versions, tableau de bord de calibration | Détection d'une dégradation simulée |

## 6. Technologies

| Outil | Décision | Raison |
|---|---|---|
| pandas, NumPy, scikit-learn, arch | Gardés | Déjà en place, suffisants pour les phases A à D |
| statsmodels | À ajouter en phase A ou B | ARIMA, modèles à changement de régime |
| hmmlearn | À ajouter en phase B | Modèles de Markov cachés |
| Optuna | Phase D seulement | Réglage d'hyperparamètres, sous validation imbriquée pour ne pas surapprendre |
| Darts, Nixtla, sktime | Phase E seulement | Utiles pour tester en lot N-BEATS, N-HiTS, TFT |
| PyTorch, TensorFlow | Différés | Aucun signal à exploiter pour l'instant |
| MLflow | Écarté | Disproportionné pour un usage personnel ; un registre SQLite suffit |
| VectorBT, Backtrader | Écartés | Outils de stratégies de trading ; ici on valide des prévisions, pas des ordres |
| Prophet | Écarté | Conçu pour des séries à saisonnalité forte, pas pour des rendements financiers |

## 7. Limites qui ne disparaîtront pas

- **Biais de survivance** : l'univers testé ne contient que des actifs encore cotés.
- **Données fondamentales historiques** : les comptes « tels que connus à la date » sont une donnée payante ; sans elle, la phase D risque de regarder le futur.
- **Régimes inédits** : toute calibration repose sur le passé ; un krach sans précédent sort des fourchettes.
- **Intrajournalier** : hors de portée des données gratuites, et sans intérêt pour des décisions à plusieurs semaines.

## 8. Bilan d'exécution (2026-12-23)

Détail chiffré dans `research/RAPPORT_MOTEUR.md`.

| Phase | Résultat | Critère du plan |
|---|---|---|
| A. Volatilité et fourchettes | Volatilité avec retour vers l'habituel (gain significatif, sans paramètre à estimer) ; bornes tirées du passé de l'actif et d'une référence multi-actifs ; fourchettes étendues à 6 et 12 mois ; journal des prévisions en service. GJR et EGARCH testés, non retenus. | Approché : couverture de 76,9 à 78,7 % pour 78 à 82 % visés ; borne basse conforme. |
| B. Régimes | Trois régimes par seuils de volatilité. Les bornes par régime corrigent des fourchettes trop étroites par temps calme et trop larges en crise. | Rempli jusqu'à 3 mois ; non rempli à 6 et 12 mois, où la règle simple est gardée. |
| C. Risque du portefeuille | Perte à un jour ajustée à la volatilité du moment ; scénarios à −5, −10, −20, −30 %, hausse des taux, choc sectoriel ; parts de risque, repères « risque égal » et « variance minimale ». | Rempli : 4,85 à 5,13 % de dépassements pour 5 % annoncés. |
| D. Sens du cours | 254 actifs, variables macroéconomiques, 6 et 12 mois : aucun gain significatif sur la cible principale. Univers sans sociétés disparues et sans comptes historiques, faute de source. | Non rempli : pronostic de sens abandonné. |
| E. Apprentissage profond | Non engagée, la phase D n'ayant pas trouvé de signal. | Sans objet. |
| F. Surveillance | Journal, contrôle à l'échéance, verdict de dérive, modèles champion et challengers, page « Fiabilité du moteur », calibration sur la page web. La dérive des données d'entrée n'est pas surveillée séparément. | Rempli pour les modèles : une dégradation simulée est détectée (tests). |

Reste ouvert : la piste exploratoire « faire mieux que la médiane de l'univers » à douze mois,
à confirmer sur des données nouvelles ; un modèle de Markov caché comme alternative aux seuils
de volatilité ; un univers incluant les sociétés disparues.

