# ai-market-analyst

Système multi-agents d'aide à la décision financière, à usage strictement personnel.
Pour un actif (action, ETF, crypto, matière première), il calcule de vraies
statistiques sur l'historique, confronte une thèse haussière à un contradicteur,
rend un verdict argumenté et **vérifie lui-même, 7 et 30 jours plus tard, si ce
verdict était bon**.

Il n'exécute aucun ordre et ne se connecte à aucun courtier.

## Principe

```
 quant (Python)  ->  actualités (LLM)  ->  avocat du diable (LLM)  ->  CIO (LLM)
       |                                                                 |
 tous les chiffres                          garde-fous Python : confiance plafonnée,
                                            prix d'invalidation et taille calculés
                                                                         |
                          rapport (Markdown, Streamlit, HTML, Telegram) + SQLite
```

| Agent | Fichier | Rôle |
|---|---|---|
| Quant | `agents/quant_agent.py`, `agents/market_context.py`, `agents/backtest.py` | Indicateurs, configurations similaires, probabilités à 7 et 30 jours, test glissant de la méthode, risque, corrélations inter-marchés, niveaux d'invalidation. Aucun LLM. |
| Actualités | `agents/news_agent.py` | Lit les titres récents (Google Actualités, flux RSS fr.investing.com), en tire sentiment, lecture macro, catalyseurs et risques. |
| Avocat du diable | `agents/risk_agent.py` | Cherche tout ce qui invalide la thèse d'achat : fragilité des statistiques, risques de queue, biais, coûts. |
| CIO | `agents/cio_agent.py` | Arbitre et rend le verdict : INVESTIR, VENDRE ou ATTENDRE. |

### Ce que le LLM n'a pas le droit de faire

- **Inventer un chiffre.** Tous les tableaux du rapport sont écrits par Python à partir du calcul.
- **Fixer un prix d'invalidation.** Il choisit une clé dans une liste de niveaux calculés (2 ATR, plus bas/haut 20 séances, moyenne 200 jours).
- **Dépasser le plafond de confiance.** 50 si moins de 20 configurations similaires ; 60 tant qu'aucun avantage n'est statistiquement établi dans le sens du verdict ; 85 sinon.
- **Augmenter la taille de position.** Elle vient de la règle du risque fixe ; il ne peut que la réduire.
- **Mettre en forme un faux résultat.** Ses textes sont aplatis avant insertion (pas de titre ni de tableau), et tout pourcentage qu'il cite sans qu'il figure dans le calcul est signalé dans les limites du rapport.

### La méthode se teste elle-même

Avant d'afficher une probabilité, le système rejoue sa propre méthode sur environ
240 dates passées de l'actif (`agents/backtest.py`), en n'utilisant à chaque date
que ce qui était connu ce jour-là, et compare son erreur à celle du simple taux de
base. Il en tire :

- une conclusion en clair, affichée dans le rapport (« la méthode n'a pas fait mieux que le taux de base ») ;
- une **probabilité retenue**, qui n'accorde aux configurations similaires que le crédit que ce test justifie (à 0 %, elle est égale au taux de base) ;
- un verrou sur la confiance : pas de plafond à 85 sans pouvoir prédictif démontré sur cet actif.

Sans gain significatif, le crédit est nul et la probabilité retenue est le taux de base. Quand il existe, il est ajusté sur ces mêmes dates passées (un seul paramètre par horizon) : c'est une estimation, pas une garantie.

### Précautions statistiques

- Les configurations similaires sont choisies dans l'ordre chronologique (premier jour de chaque épisode), pour ne pas se servir de ce qui s'est passé ensuite.
- Le test de signification et l'intervalle de confiance ne comptent que les périodes qui ne se chevauchent pas.
- Le seuil de signification est divisé par le nombre d'horizons testés.
- Pour chaque niveau d'invalidation, le rapport donne la fréquence historique de réussite au sens exact de l'auto-évaluation (bon sens à l'échéance **et** niveau jamais touché), toujours plus basse que la simple probabilité de hausse.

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

Ne mettez jamais une clé dans le dépôt Git : le fichier `.env` est ignoré par Git,
et le workflow lit ses clés dans les secrets GitHub.

## Utilisation

```bash
python main.py SPY --quant-only          # statistiques seules : gratuit, sans LLM
```

```bash
python main.py SPY                       # analyse complète (trois appels LLM)
```

```bash
python main.py SPY BTC-USD --telegram    # plusieurs actifs, rapport envoyé sur Telegram
```

```bash
python main.py --watchlist --html        # liste de suivi + page docs/index.html
```

```bash
python main.py --evaluate --stats        # contrôle des conseils échus et taux de réussite
```

```bash
streamlit run app.py                     # tableau de bord interactif
```

```bash
python -m pytest tests -q                # tests (sans réseau ni clé API)
```

Symboles acceptés : ceux de Yahoo Finance (`SPY`, `AIR.PA`, `BTC-USD`, `GC=F`) et
les paires d'échange via ccxt (`BTC/USDT`).

## Auto-évaluation

Chaque recommandation est enregistrée dans `predictions_log.db`, avec deux
contrôles programmés.

| Verdict | Gagnant si, à l'échéance… |
|---|---|
| INVESTIR | le cours a monté **et** l'invalidation n'a jamais été touchée en route |
| VENDRE | le cours a baissé **et** l'invalidation n'a jamais été touchée en route |
| ATTENDRE | le mouvement est resté dans la bande neutre (mouvement absolu médian de l'actif sur cet horizon : un ATTENDRE donné au hasard gagne une fois sur deux) |

- Les horizons sont en jours calendaires ; si le marché est fermé à l'échéance, la séance suivante fait foi.
- Une seule recommandation par actif et par séance est comptée.
- Tables : `predictions` (une ligne par conseil) et `evaluations` (deux lignes par conseil) ; la vue `v_performance` donne le taux de réussite par verdict et par horizon.

Un taux de réussite calculé sur quelques conseils ne signifie rien : comptez
plusieurs dizaines d'évaluations, donc plusieurs mois, avant d'en tirer une conclusion.

## Automatisation GitHub Actions

Le workflow `.github/workflows/daily_analysis.yml` tourne chaque jour à 21 h 37 UTC :
il évalue les conseils échus, analyse la liste de suivi, envoie les rapports sur
Telegram, régénère `docs/index.html`, puis enregistre la base et la page dans le dépôt.

À régler une fois dans Settings → Secrets and variables → Actions :

| Type | Nom | Rôle |
|---|---|---|
| Secret | `ANTHROPIC_API_KEY` | obligatoire |
| Secret | `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | facultatifs |
| Secret | `ANTHROPIC_API_KEY_NEWS`, `_RISK`, `_CIO` | facultatifs : une clé par agent pour suivre les coûts |
| Variable | `WATCHLIST` | par exemple `SPY,BTC-USD,GC=F` |
| Variable | `MODEL_NEWS`, `MODEL_RISK`, `MODEL_CIO`, `DISPLAY_MODE` | facultatives |

Un workflow planifié ne s'exécute que depuis la branche par défaut du dépôt.

## Page HTML

`python main.py --watchlist --html` écrit `docs/index.html` : taux de réussite,
dernière analyse de chaque actif avec graphiques et simulation, historique.
Les graphiques chargent Plotly depuis son CDN (connexion Internet nécessaire).

**Une page publiée avec GitHub Pages est publique, même depuis un dépôt privé**
(hors offre Enterprise). Pour rester privé, ouvrez le fichier localement.

## Configuration

Tout se règle dans `.env` (voir `.env.example`).

| Variable | Défaut | Effet |
|---|---|---|
| `MODEL_NEWS` / `MODEL_RISK` / `MODEL_CIO` | `claude-sonnet-5-6` / `claude-opus-5-6` / `claude-opus-5-6` | modèle de chaque agent |
| `EFFORT_NEWS` / `EFFORT_RISK` / `EFFORT_CIO` | `medium` / `high` / `high` | profondeur de réflexion |
| `DISPLAY_MODE` | `verdict` | `neutre` remplace le verdict par un scénario central, sans recommandation |
| `RISK_PER_TRADE_PCT` | `1.0` | perte acceptée si l'invalidation est touchée, en % du capital |
| `MAX_POSITION_PCT` | `20.0` | plafond d'une position, en % du capital |
| `ROUND_TRIP_COST_PCT` | `0.2` | coût d'un aller-retour dans la simulation |
| `WATCHLIST` | `SPY,BTC-USD` | actifs du workflow quotidien |

Le modèle par défaut de l'agent CIO (`claude-opus-5-6`) exige une rétention des
données de 30 jours côté Anthropic. Le repli automatique en cas de refus du
modèle est activé (`ANTHROPIC_FALLBACKS=off` pour le couper).

## Limites à connaître

- **Aucun avantage prédictif démontré à ce jour.** Le test glissant intégré, lancé le 2026-12-22 sur SPY, BTC-USD, l'or (GC=F) et Airbus (AIR.PA), donne le même résultat partout : la probabilité tirée des configurations similaires ne bat pas le simple taux de base (écart de −10,7 % à +0,4 % selon l'actif et l'horizon, jamais significatif). Le système est donc d'abord un outil de discipline (cadre de risque, contradiction, journal vérifiable), pas un générateur de signaux. Il le dit lui-même dans chaque rapport.
- **Le taux de réussite convergera lentement.** Peu d'actifs, fenêtres qui se chevauchent, et un ATTENDRE gagne une fois sur deux par construction.
- **Exécution.** Le conseil est calculé sur un cours de clôture que vous n'obtiendrez pas exactement, et une ouverture en gap sous l'invalidation coûte plus que le risque prévu.
- **Lancez l'analyse d'une action après la clôture.** En séance, la bougie du jour est provisoire ; l'évaluation, elle, part de la clôture définitive de la séance d'entrée. Pour les cryptos, la bougie du jour est écartée automatiquement.
- **Analyse technique uniquement.** Résultats d'entreprise, valorisation et carnet d'ordres ne sont pas mesurés.
- **Actualités lues par leurs titres.** Les flux ne donnent pas le texte des articles, et les flux Investing ne contiennent que les dix derniers titres.
- **Données gratuites.** Yahoo Finance peut limiter ou modifier son accès sans préavis ; la dernière séance peut être incomplète.
- **Rendements hors frais et fiscalité** dans les statistiques ; la simulation, elle, applique un coût paramétrable.
- **Ce n'est pas un conseil en investissement.**

## Arborescence

```
.
├── .github/workflows/daily_analysis.yml   workflow quotidien
├── agents/
│   ├── quant_agent.py                     agent 1 : calcul (Python pur)
│   ├── market_context.py                  corrélations inter-marchés
│   ├── backtest.py                        test glissant de la méthode
│   ├── news_agent.py                      agent 2 : actualités
│   ├── risk_agent.py                      agent 3 : avocat du diable
│   ├── cio_agent.py                       agent 4 : verdict + garde-fous
│   └── llm_client.py                      appel Anthropic (sorties structurées)
├── app.py                                 tableau de bord Streamlit
├── main.py                                ligne de commande
├── orchestrator.py                        enchaînement des agents
├── database.py                            SQLite + auto-évaluation
├── simulation.py                          simulation d'un achat ou d'une vente
├── report.py                              rapport Markdown
├── html_report.py                         page HTML statique
├── charts.py                              graphiques Plotly
├── data_provider.py                       cours (yfinance, ccxt)
├── telegram_notifier.py                   envoi Telegram
├── config.py                              paramètres (.env)
├── tests/                                 tests sans réseau (dont test_audit.py : défauts corrigés après audit)
├── requirements.txt
└── .env.example
```
