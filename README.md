# Copilote d'investissement personnel

Outil personnel d'aide à la décision pour les actions, ETF, cryptos et matières
premières. Il suit un portefeuille, mesure son risque, analyse un actif (comptes,
tendance, fourchettes de cours), confronte une thèse à un contradicteur, et
**vérifie lui-même, après coup, si ses conclusions étaient bonnes**.

Il n'exécute aucun ordre et ne se connecte à aucun courtier.

## Ce que l'outil sait faire, et ce qu'il ne sait pas faire

Un laboratoire intégré (`research/`) a comparé plusieurs familles de modèles sur
des cours réels depuis 2000, avec des tests hors échantillon de 2010 à 2026. Ses résultats (`research/RAPPORT_VALIDATION.md`) fixent
ce que l'outil affiche :

| Question | Ce que la mesure dit | Conséquence dans l'outil |
|---|---|---|
| Le cours va-t-il monter ? | De 1 semaine à 3 mois, aucun modèle testé (tendance, régression, gradient boosting, configurations similaires) ne bat le simple taux de base de l'actif. À 6 et 12 mois, le test n'est pas concluant. | Aucune « probabilité de hausse » maison : seul le taux de base historique est affiché, et la confiance est plafonnée. |
| Jusqu'où peut-il aller ? | La volatilité se prévoit. Une fourchette annoncée à 80 %, calibrée sur le passé de l'actif, contient le cours 79 % du temps à 1 semaine et 1 mois, 78 % à 3 mois ; le cours passe sous la borne basse environ 1 fois sur 10, comme annoncé. La couverture varie selon l'actif (de 72 à 85 %). | Fourchettes de cours, risque de perte, taille de position : c'est le cœur de l'outil. |

L'outil est donc d'abord un instrument de discipline (risque, diversification,
frais, contradiction, journal vérifiable), pas un générateur de signaux.

## Les pages

Lancement : `streamlit run app.py`

| Rubrique | Page | Contenu |
|---|---|---|
| Décider | Opportunités et alertes | Fiche simple d'un actif (conclusion, fourchettes, risque, scénarios d'entrée), scanner d'une liste, alertes |
| Décider | Analyse détaillée d'un actif | Statistiques, test glissant, simulation d'un achat ou d'une vente, rapport des quatre agents, historique des conseils |
| Décider | Fondamentaux | Comptes et ratios, comparaison entre sociétés |
| Décider | Assistant | Questions libres ; les réponses s'appuient sur les données de l'outil |
| Piloter | Portefeuille | Positions, performance face à un indice, risque, taille de position |
| Piloter | ETF et simulateur | Comparaison d'ETF, projection d'épargne, stratégies d'entrée, Monte-Carlo |

## Architecture

```
données (yfinance, ccxt, flux RSS)
   │
   ├─ calcul, sans LLM ──────────────────────────────────────────────┐
   │   quant_agent · backtest · market_context · fundamentals        │
   │   opportunity · portfolio · portfolio_risk · etf · simulator    │
   │                                                                 │
   ├─ agents LLM (sorties structurées) ── news → risque → CIO        │
   │        garde-fous Python : confiance plafonnée, prix            │
   │        d'invalidation et taille calculés, textes neutralisés    │
   │                                                                 │
   └─ assistant (boucle d'outils) : n'utilise que les calculs ───────┘

sorties : Streamlit · page HTML · Telegram · SQLite (journal vérifiable)
```

### Garde-fous sur les LLM

- **Aucun chiffre inventé.** Les tableaux du rapport sont écrits par Python. Tout chiffre cité par un modèle qu'on ne retrouve ni dans le calcul ni dans les titres de presse est signalé dans les limites du rapport (garde-fou partiel : il ne détecte pas une affirmation fausse écrite sans chiffre).
- **Prix d'invalidation** choisi dans une liste de niveaux calculés (2 ATR, plus bas ou plus haut de 20 séances, moyenne 200 jours).
- **Confiance plafonnée** : 50 si moins de 20 configurations similaires ; 60 tant qu'aucun avantage n'est statistiquement établi, confirmé par le test glissant et orienté dans le sens du verdict ; 85 sinon.
- **Taille de position** : pour un achat, règle du risque fixe, que le modèle peut seulement réduire. Pour une vente, la « taille » est la part de la position existante à alléger (quart, moitié, totalité).
- **Textes neutralisés** avant insertion : un modèle ne peut pas fabriquer un faux titre ou une fausse ligne de tableau.

### Précautions statistiques

- Configurations similaires choisies dans l'ordre chronologique (premier jour de chaque épisode), pour ne pas se servir de la suite.
- Valeur p calculée sur les seules fenêtres sans chevauchement ; l'intervalle de confiance garde la fréquence observée sur toutes les configurations mais utilise cette taille d'échantillon réduite.
- Seuil de signification divisé par le nombre d'horizons testés.
- Chaque actif passe un test glissant de la méthode sur environ 240 dates passées ; sans gain significatif, la probabilité retenue est le taux de base.

## Installation

Python 3.11 ou plus récent.

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
cp .env.example .env
```

Identifiants Anthropic, au choix :

```bash
ant auth login   # ou renseigner ANTHROPIC_API_KEY dans .env — CLI ant : https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

Ne mettez jamais une clé dans le dépôt Git : `.env` est ignoré par Git, et le
workflow lit ses clés dans les secrets GitHub.

## Utilisation en ligne de commande

Sans LLM, donc gratuit :

```bash
python main.py SPY --quant-only
```

```bash
python main.py NVDA MC.PA IWDA.AS --scan
```

```bash
python main.py --evaluate --stats
```

```bash
python main.py --alerts --telegram
```

Avec les agents LLM (trois appels par actif) :

```bash
python main.py SPY BTC-USD --telegram
```

```bash
python main.py --watchlist --html
```

Tests (sans réseau ni clé) et laboratoire :

```bash
python -m pytest tests -q
```

```bash
pip install -r requirements-research.txt
```

```bash
python -m research.lab
```

Symboles acceptés : ceux de Yahoo Finance (`SPY`, `AIR.PA`, `BTC-USD`, `GC=F`,
`EURUSD=X`) et les paires d'échange via ccxt (`BTC/USDT`).

## Données personnelles

- **`portfolio.db`** (positions et transactions) reste sur votre machine : il est exclu de Git et le workflow ne le voit jamais.
- **`predictions_log.db`** (conseils et alertes : symboles et seuils, pas de positions) est enregistré dans le dépôt par le workflow, comme la page `docs/index.html`. Si le dépôt est public, ils le sont aussi. Le workflow ne voit une alerte créée sur votre machine qu'une fois ce fichier envoyé sur GitHub.
- **Une page GitHub Pages est publique**, même depuis un dépôt privé (hors offre Enterprise).
- L'assistant envoie au modèle le résultat des outils qu'il appelle, y compris votre portefeuille si la question porte dessus.

## Auto-évaluation des conseils

Chaque recommandation est enregistrée, puis jugée 7 et 30 jours calendaires plus tard.

| Verdict | Gagnant si, à l'échéance… |
|---|---|
| INVESTIR | le cours a monté **et** l'invalidation n'a jamais été touchée |
| VENDRE | le cours a baissé **et** l'invalidation n'a jamais été touchée |
| ATTENDRE | le mouvement est resté dans la bande neutre (mouvement absolu médian de l'actif sur cet horizon) |

- Une seule recommandation par actif et par séance.
- Le rendement se mesure entre deux clôtures de la série retéléchargée ; le seuil d'invalidation est remis à la même échelle, car les cours passés sont recalculés après un dividende ou une division d'actions.
- La bougie d'une séance en cours est écartée (heure de clôture réelle de l'actif) : le cours d'entrée est toujours une clôture définitive.
- Un taux de réussite sur quelques conseils ne signifie rien : comptez plusieurs dizaines d'évaluations.

## Workflow GitHub Actions

`.github/workflows/daily_analysis.yml`, chaque jour à 21 h 37 UTC : évaluation des
conseils échus, alertes, analyse de la liste de suivi, page HTML, puis
enregistrement de la base et de la page. Il ne s'exécute que depuis la branche par
défaut du dépôt.

| Type | Nom | Rôle |
|---|---|---|
| Secret | `ANTHROPIC_API_KEY` | obligatoire pour l'analyse ; l'évaluation et les alertes s'en passent |
| Secret | `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | facultatifs |
| Secret | `ANTHROPIC_API_KEY_NEWS`, `_RISK`, `_CIO` | facultatifs : une clé par agent |
| Variable | `WATCHLIST` | par exemple `SPY,BTC-USD,GC=F` |
| Variable | `MODEL_NEWS`, `MODEL_RISK`, `MODEL_CIO`, `DISPLAY_MODE` | facultatives |

## Configuration

Tout se règle dans `.env` (liste complète dans `.env.example`).

| Variable | Défaut | Effet |
|---|---|---|
| `MODEL_NEWS` / `MODEL_RISK` / `MODEL_CIO` / `MODEL_ASSISTANT` | `claude-sonnet-5-6` / `claude-opus-5-6` / `claude-opus-5-6` / `claude-opus-5-6` | modèle de chaque rôle |
| `DISPLAY_MODE` | `verdict` | `neutre` remplace le verdict par un scénario central, sans recommandation |
| `BASE_CURRENCY` | `EUR` | devise de valorisation du portefeuille |
| `BENCHMARK` | `IWDA.AS` | indice de référence (« et si j'avais simplement acheté cet ETF ? ») |
| `RISK_PER_TRADE_PCT` | `1.0` | perte acceptée si l'invalidation est touchée, en % du capital |
| `MAX_POSITION_PCT` | `20.0` | plafond d'un titre individuel, en % du capital |
| `ROUND_TRIP_COST_PCT` | `0.2` | coût d'un aller-retour dans les simulations |

`claude-opus-5-6` exige une rétention des données de 30 jours côté Anthropic. Le
repli automatique en cas de refus du modèle est activé (`ANTHROPIC_FALLBACKS=off`
pour le couper).

## Limites à connaître

- **Aucun avantage prédictif sur le sens du cours**, mesuré et remesuré : voir le rapport de validation.
- **Données gratuites.** Cours de clôture, parfois en retard de plusieurs séances sur un actif (l'outil le signale). Yahoo Finance est une source non officielle, à usage personnel, qui peut changer sans préavis.
- **Comptes annuels.** Les trimestres manquent souvent hors États-Unis ; la devise des comptes n'est pas vérifiable ; secteur, zone et frais d'un ETF se saisissent à la main.
- **Actualités lues par leurs titres**, sans le texte des articles.
- **Pas de calendrier de résultats, pas de flux institutionnels, pas de carnet d'ordres** : aucune source gratuite fiable.
- **Division d'actions** : les opérations antérieures sont converties automatiquement d'après les divisions connues de la source ; vérifiez la note affichée.
- **Certificats de dépôt et doubles cotations** (comptes dans une autre devise que la cotation) : la valorisation n'est pas calculée.
- **La grille de lecture n'est pas validée** : ses critères de tendance n'ont pas battu le taux de base, et ceux de comptes, de valorisation et de contexte n'ont pas été testés.
- **Fiscalité** : un taux unique paramétrable dans les simulations, pas un calcul selon votre pays ou votre enveloppe.
- **Exécution.** Un cours de clôture n'est pas un cours obtenu ; une ouverture en gap sous l'invalidation coûte plus que le risque prévu.
- **Biais de survivance.** Le laboratoire porte sur des actifs qui existent encore, ce qui flatte les taux de base.
- **Ce n'est pas un conseil en investissement.**

## Arborescence

```
.
├── app.py                     point d'entrée Streamlit (navigation)
├── views/                     les six pages
├── main.py                    ligne de commande
├── agents/
│   ├── quant_agent.py         statistiques, niveaux, plafond de confiance
│   ├── backtest.py            test glissant de la méthode sur chaque actif
│   ├── market_context.py      corrélations inter-marchés
│   ├── news_agent.py          actualités (LLM)
│   ├── risk_agent.py          avocat du diable (LLM)
│   ├── cio_agent.py           verdict et garde-fous (LLM)
│   └── llm_client.py          appel Anthropic, sorties structurées
├── orchestrator.py            enchaînement des agents
├── assistant.py               assistant à questions libres (boucle d'outils)
├── opportunity.py             fourchettes, grille de lecture, scénarios d'entrée
├── fundamentals.py            comptes et ratios
├── portfolio.py               journal, positions, performance
├── portfolio_risk.py          risque du portefeuille, taille de position
├── etf.py                     comparaison d'ETF
├── simulator.py               projection, stratégies d'entrée, Monte-Carlo
├── simulation.py              achat ou vente rejoué sur trajectoires passées
├── alerts.py                  alertes paramétrables
├── database.py                journal des conseils et auto-évaluation
├── report.py · html_report.py · charts.py · telegram_notifier.py
├── data_provider.py           cours (yfinance, ccxt), cache, séances en cours
├── config.py                  paramètres (.env)
├── research/
│   ├── lab.py                 laboratoire : validation glissante des modèles
│   └── RAPPORT_VALIDATION.md  rapport de validation
├── tests/                     tests sans réseau
├── .github/workflows/daily_analysis.yml
├── requirements.txt · requirements-research.txt
└── .env.example
```
