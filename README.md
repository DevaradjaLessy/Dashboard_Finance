# Copilote d'investissement personnel

Outil personnel d'aide à la décision pour les actions, ETF, cryptos et matières
premières. Il suit un portefeuille, mesure son risque, analyse un actif (comptes,
tendance, fourchettes de cours), confronte une thèse à un contradicteur, et
**vérifie lui-même, après coup, si ses conclusions étaient bonnes**.

Il n'exécute aucun ordre et ne se connecte à aucun courtier.

## Ce que l'outil sait faire, et ce qu'il ne sait pas faire

Deux laboratoires (`research/`) ont testé les méthodes sur des cours réels depuis 2000,
hors échantillon de 2010 à 2026, sur 254 actifs. Leurs rapports
(`research/RAPPORT_VALIDATION.md`, `research/RAPPORT_MOTEUR.md`) fixent ce que l'outil affiche :

| Question | Ce que la mesure dit | Conséquence dans l'outil |
|---|---|---|
| Le cours va-t-il monter ? | De 1 semaine à 12 mois, aucun modèle testé (tendance, régression, gradient boosting, configurations similaires, variables macroéconomiques) ne bat le simple taux de base de l'actif. | Aucune « probabilité de hausse » maison : seul le taux de base historique est affiché, et la confiance est plafonnée. |
| Jusqu'où peut-il aller ? | La volatilité se prévoit. Une fourchette annoncée à 80 % contient le cours 77 à 79 fois sur 100, de 1 semaine à 12 mois ; le cours passe sous la borne basse environ 1 fois sur 10. La couverture varie de plusieurs points selon l'actif. | Fourchettes de cours de 1 semaine à 12 mois, régime de volatilité, risque de perte, taille de position : c'est le cœur de l'outil. |
| Combien le portefeuille peut-il perdre en un jour ? | La perte « dépassée 1 jour sur 20 », ajustée à la volatilité du moment, l'est réellement 4,9 à 5,1 % du temps sur cinq portefeuilles testés. | Mesure affichée dans l'onglet « Risque », avec scénarios et répartition du risque par position. |
| Les prévisions restent-elles justes ? | Chaque fourchette émise est jugée à son échéance. | Page « Fiabilité du moteur » et alerte de dérive. |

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
| Piloter | Fiabilité du moteur | Couverture réelle des fourchettes émises, résultats de validation, modèles en service et en observation |
| Piloter | Clés et dépenses | Coût de chaque appel de modèle, solde OpenRouter en direct, alertes de dépense |

Sur la fiche d'un actif, le bouton **« Lancer l'analyse avancée »** déclenche l'analyse à plusieurs
modèles (environ 0,40 $). Si un portefeuille est enregistré, la conclusion tient compte de votre
situation : actif détenu ou non, poids de la ligne, plus-value latente.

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

## Automatisation sur GitHub

Trois workflows, dans `.github/workflows/`. Ils ne s'exécutent en mode planifié que depuis la
branche par défaut du dépôt.

| Workflow | Quand | Ce qu'il fait | Clé nécessaire |
|---|---|---|---|
| `ci.yml` — Tests | à chaque envoi de code | lance toute la suite de tests | aucune |
| `site.yml` — Page en direct | prévue tous les quarts d'heure en semaine (6 h–22 h UTC) par la boucle `cadence.yml` ; toutes les 2 heures sinon, par l'horloge de GitHub, qui saute la plupart de ses passages | régénère les données et publie la page sur GitHub Pages | aucune |
| `garde.yml` — Garde de la boucle | sept minutes après chaque quart d'heure, en semaine de 6 h à 22 h UTC | relance la boucle `cadence.yml` si elle s'est arrêtée ; signale une panne par courriel (ticket du dépôt), une fois par panne, et annonce son rétablissement | aucune |
| `reveil.yml` — Réveil de la boucle | à la fin de chaque publication de la page | démarre la boucle `cadence.yml` si elle est arrêtée pendant ses heures (le démarrage du matin ne dépend plus de l'horloge de GitHub) | aucune |
| `daily_analysis.yml` — Analyse quotidienne | chaque jour à 21 h 37 UTC, et dès qu'un actif nouveau ressort du catalogue (ronde de la sentinelle) | juge les analyses échues, vérifie les alertes, tient le journal des prévisions, fait la ronde de la sentinelle et envoie ses alertes, suit les dépenses, enregistre la base, republie la page | une clé de modèle pour la ronde |
| `essai_alerte.yml` — Essai du courriel d'alerte | à la main | dépose un ticket d'essai pour vérifier que le courriel arrive | aucune |
| le même, lancé à la main (« Run workflow ») | sur demande | en plus : rédige l'analyse avancée des symboles saisis | une clé de modèle |

**À faire une fois** dans le dépôt :

1. *Settings → Pages → Source* : choisir **GitHub Actions**. La page est alors publiée à l'adresse indiquée sur cet écran.
2. *Settings → Secrets and variables → Actions → New repository secret* : ajouter `OPENROUTER_API_KEY` ou `ANTHROPIC_API_KEY` (le nom ne contient que des lettres majuscules et des `_`, la clé va dans le champ « Secret »). Sans clé, tout fonctionne sauf l'analyse rédigée.

| Type | Nom | Rôle |
|---|---|---|
| Secret | `OPENROUTER_API_KEY` et/ou `ANTHROPIC_API_KEY` | analyse rédigée par les agents |
| Secret | `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | facultatifs : alertes sur le téléphone |
| Variable | `WATCHLIST` | par exemple `SPY,BTC-USD,GC=F` |
| Variable | `MODEL_NEWS`, `MODEL_RISK`, `MODEL_CIO`, `DISPLAY_MODE`, `BASE_CURRENCY` | facultatives |

### Dépenses de modèles

L'analyse avancée est la seule étape payante. Par défaut elle ne tourne **que sur demande** :
bouton du tableau de bord, bouton « Lancer une analyse avancée » de la page web (qui ouvre le
formulaire « Run workflow » de GitHub), ou `python main.py SYMBOLE`. Variables de réglage, dans
`.env` ou dans *Settings → Secrets and variables → Actions → Variables* :

| Variable | Défaut | Effet |
|---|---|---|
| `AUTO_ANALYSIS` | absente | `1` : l'analyse avancée de la liste de suivi est aussi rédigée chaque soir |
| `SPEND_ALERT_STEP_EUR` | `10` | alerte (page, tableau de bord, Telegram) à chaque palier de dépense mensuelle franchi |
| `MONTHLY_BUDGET_EUR` | `0` | plafond mensuel ; au-delà, les analyses automatiques sont suspendues (`0` = aucun) |
| `ANALYSIS_EVERY_DAYS` | `1` | délai minimal entre deux analyses automatiques d'un même actif |
| `PUBLISH_API_USAGE` | `1` | `0` retire les dépenses et le solde de la page web publique |

Chaque appel est enregistré (`usage_log.py`) : coût exact pour OpenRouter, estimé pour l'API
Anthropic, qui ne communique ni coût ni solde à une clé ordinaire. La protection la plus sûre
reste un plafond chez le fournisseur : limite de crédit sur la clé OpenRouter, limite de dépense
dans la console Anthropic.

### La page web

Six onglets : Marché, Catalogue, Analyses avancées, Fiabilité, Clés et dépenses, À propos.

Le **catalogue** (`catalogue.py`) décrit environ 320 actions, ETF, indices, matières premières,
cryptos et devises : cours, variations à 1 jour, 1 mois, 3 mois et 1 an, volatilité, régime et
fourchette à un mois. Il se trie, se filtre par catégorie et se recherche. Il est reconstruit
toutes les heures environ (une requête par actif) et réutilisé entre-temps. Pour ajouter
un actif, complétez `CATEGORIES` dans `catalogue.py`.

**Page web** (`site/index.html`, police Inter embarquée dans `site/fonts/`). Graphiques dessinés à la
largeur réelle de l'écran, avec sélecteur de période (1 mois à 2 ans), courbe verte ou rouge selon
la tendance de la période, mini-courbes dans les repères de marché et le catalogue. Chaque analyse
avancée s'affiche en fiche à onglets (l'essentiel, pour et contre, scénarios, risques, actualités,
comptes, rapport complet) : `brief.py` range les éléments déjà enregistrés par l'analyse, sans
rappeler aucun modèle.

**Cadence et régularité.** `cadence.yml` relance la mise à jour de la page tous les quarts d'heure en
semaine (6 h à 22 h UTC) : chaque exécution demande la régénération, attend, puis se relance. Elle note
le résultat de chaque étape ; ce compte rendu et le journal des publications (heure, déclencheur, numéro
d'exécution) s'affichent dans l'onglet « Fiabilité », seul moyen de voir de l'extérieur si une mise à
jour a été sautée. Arrêt : variable de dépôt `CADENCE` = `arret`.

**Conditions macro officielles** (`macro.py`, facultatif, sans compte ni clé). L'outil lit six chiffres à leur
source officielle d'origine : le taux directeur américain, le taux américain à 10 ans et la courbe des taux
(Conseil des gouverneurs de la Réserve fédérale, publication H.15), le taux de dépôt de la BCE et le cours de
référence de l'euro en dollars (Banque centrale européenne), l'inflation de la zone euro (Eurostat). Chaque
chiffre est affiché avec sa date et sa source dans l'onglet « Marché », repris tel que publié, et transmis à
l'analyste « actualités » (qui ne situait le contexte macro qu'à partir de titres) et à l'assistant. Le seul
chiffre calculé par l'outil, l'écart entre les taux à 10 ans et à 2 ans, est signalé comme tel. Les lectures en
clair (« courbe des taux inversée ») sont des règles fixes du code, pas l'avis de ces organismes ; elles
décrivent la situation et ne prévoient rien. L'euro-dollar de la BCE est comparé, à la même date, à celui de
Yahoo : un écart est signalé, jamais corrigé en silence. Une source en échec garde ses chiffres de la lecture
précédente, et c'est dit ; les sources ne sont relues que toutes les six heures (cinq requêtes) ; `MACRO=0`
arrête tout.

Les conditions d'utilisation de chaque source ont été lues en entier avant le branchement (28 décembre 2026) ;
elles sont résumées en tête de `macro.py`. Trois sources ont été écartées : FRED (interdit la mise en cache, la
publication d'une copie et l'usage avec un programme d'intelligence artificielle), la Fed de Chicago
(republication interdite sans accord écrit) et le bureau américain des statistiques du travail (conditions non
lues). L'inflation et le chômage américains ne sont donc pas affichés.

**Lecture d'articles en entier** (`lecture.py`, facultatif). L'analyste « actualités » ne lisait que des titres.
Avec le secret `FIRECRAWL_API` (clé du service Firecrawl), il lit en plus le texte de trois articles au plus sur
l'actif, pour chaque analyse payante (sentinelle et analyses à la demande). Garde-fous : plafond mensuel de
crédits (`FIRECRAWL_MONTHLY_CREDITS`, 600 par défaut, jamais plus de 1 000 quel que soit le réglage), chaque
tentative comptée avant d'être faite, une requête à la fois, lecture de page seulement (jamais la recherche, deux
fois plus chère), arrêt si le service répond « trop de requêtes » ou « crédits épuisés », et repli sur les
titres à la moindre panne. Le compteur s'affiche dans l'onglet « Clés et dépenses ». Le texte des articles
n'est ni gardé ni publié : seuls le titre, le média et le lien le sont.

**Simulateur « Investir »** (`site/investir.js`, onglet « Investir »). On choisit un ou plusieurs actifs du catalogue
(cinq au plus) et une somme ; la page montre, à chaque échéance d'une semaine à douze mois, où cette somme s'est
retrouvée quatre fois sur cinq par le passé, frais déduits, la fréquence des pertes de plus de 10 % et celle des
hausses, le graphique de l'actif et l'éventail de la somme en euros. Si l'utilisateur indique son capital, le
code juge la somme par des règles fixes, celles de l'outil (`MAX_POSITION_PCT`, `RISK_PER_TRADE_PCT`,
`ROUND_TRIP_COST_PCT`, publiées dans `data.json`) : poids dans le capital, perte d'un mauvais mois, part des
frais ; il indique la somme maximale que ces règles admettent. Tout est calculé dans le navigateur à partir des
fiches du catalogue ; le capital et les sommes y restent. Ce que la page ne fait pas : aucun chiffre unique de
gain (aucun signal validé sur le sens du cours), aucun calcul par un modèle (l'assistant peut seulement
expliquer, à la demande, les chiffres déjà calculés), pas d'effet de change pour un actif coté dans une autre
devise, et pas de fourchette d'ensemble pour un panier (chaque actif a la sienne ; le total n'est donné que
comme cas extrême).

**Garde et alertes de panne** (`garde.yml`, `sante.py`). Deux boucles se relancent elles-mêmes et veillent l'une
sur l'autre : `cadence.yml` régénère la page tous les quarts d'heure et relance la garde si elle s'arrête ;
`garde.yml`, décalée de sept minutes, relance la boucle si elle s'arrête. À chaque tour, la garde relève l'état
des automatisations et `sante.py` décide :

- boucle sans tour depuis 25 minutes : relancée ; depuis 50 minutes : panne ;
- deux publications de la page en échec d'affilée, ou aucune publication réussie depuis 50 minutes alors que la
  boucle tourne : panne ;
- dernière exécution en échec des tests, de l'archive ou du travail du soir : panne.

Une panne ouvre un ticket du dépôt qui mentionne son propriétaire (GitHub le lui envoie par courriel), une seule
fois tant qu'elle dure ; le ticket est fermé avec un mot de rétablissement quand elle disparaît. Une
automatisation dont l'état n'a pas pu être lu n'est ni déclarée en panne ni déclarée rétablie. Limite : la garde
dépend elle aussi de GitHub ; une panne de GitHub arrête les deux boucles et le courriel.

**Assistant de discussion** (`site/chat.js`, `site/chat.css`, bouton « Assistant » en bas de la page). Une fenêtre
de discussion qui répond à partir des données du tableau de bord : cours, fourchettes, analyses, sentinelle,
catalogue. Quand la question cite un actif, sa fiche est jointe ; quand elle porte sur l'ensemble du marché, le
catalogue l'est. Modèle par défaut : Claude Haiku 5.5 ; le sélecteur propose aussi Sonnet 5.6, Opus 5.6,
GPT-6.3 Astra et Gemini 3.8 Flash, et choisit le service tout seul (API d'Anthropic pour les modèles Claude,
OpenRouter pour les autres, ou pour tous si seule la clé OpenRouter est saisie). Recherche web en option, avec
les modèles Claude.

La page étant statique et publique, elle ne contient aucune clé, et ne peut pas lire le secret `API` du dépôt
(un secret GitHub n'est lisible que par les automatisations). L'utilisateur enregistre donc ses clés une fois par
appareil, dans les réglages de l'assistant : ce sont ses clés par défaut, utilisées ensuite sans rien saisir. Un
seul collage du contenu du secret range les deux clés. Il peut aussi utiliser d'autres clés, à part, pour la seule
session en cours, sans effacer celles par défaut. Les clés restent dans le navigateur et ne partent que vers
`api.anthropic.com` ou `openrouter.ai`.

*Déverrouillage par code secret* (`coffre.py`, facultatif). Pour ne manipuler aucune clé dans le navigateur :
créer un secret GitHub `CODE_ASSISTANT` contenant un code secret. À chaque publication, l'automatisation chiffre
alors les clés du secret `API` avec ce code (PBKDF2-SHA256 à 600 000 tours, puis AES-256-GCM) et publie le
résultat dans `cles.json`. L'assistant demande le code, déchiffre les clés dans le navigateur et les garde en
mémoire le temps de la visite ; seul le code peut être retenu sur l'appareil. Limite à connaître : le fichier
chiffré est public, donc on peut y essayer des codes sans limite de tentatives ; seule la longueur du code
protège. Un code de moins de 14 caractères, ou fait seulement de chiffres, est refusé et rien n'est publié
(quatre mots sans rapport entre eux conviennent). Pour tout arrêter : supprimer le secret `CODE_ASSISTANT` ; si
le code a pu être connu d'un tiers, changer aussi les deux clés chez Anthropic et OpenRouter. Les modèles Claude sont
appelés avec la bibliothèque officielle d'Anthropic, servie par la page elle-même (`site/vendor/`). Garde-fous :
coût de chaque réponse affiché, plafond de dépense par jour (1 $ par défaut), longueur de réponse bornée, texte
des modèles jamais interprété comme du code, chiffres d'une réponse absents des données transmises signalés.
L'assistant reste neutre (aucune recommandation d'achat ou de vente) et ne passe aucun ordre. Ses dépenses
partent du navigateur : elles ne figurent pas dans l'onglet « Clés et dépenses ».

**Sentinelle et alertes par courriel** (`sentinelle.py`, section « Sentinelle » de l'onglet « Analyses avancées »).
Une chaîne du moins cher au plus cher, où chaque étape ne part que si la précédente le justifie :

1. *Le code, gratuit.* À chaque mise à jour de la page, le catalogue est relu : séance très inhabituelle (au moins
   trois fois la variation quotidienne habituelle), mois au-delà du double de sa fourchette habituelle, actualité
   importante rapportée par plusieurs médias sur un actif suivi. Pour les actifs suivis, les seuils sont plus
   sensibles (deux fois ; sortie de la fourchette). Les contrats à terme continus (symboles en `=F`) ne sont
   relevés que pour une actualité : leur cours saute au changement d'échéance. Si un actif nouveau ressort, la
   boucle de cadence lance une ronde.
2. *Relecture des cours.* Avant toute dépense, chaque actif relevé est téléchargé de nouveau, seul : un écart
   que les cours relus ne retrouvent pas, un cours trop ancien ou en désaccord avec le catalogue est écarté.
3. *Tri par un petit modèle* (Haiku) : au plus un actif à faire analyser, ou aucun. Un chiffre absent des fiches
   fait remplacer sa raison par celle du code.
4. *Analyse complète* par les modèles Claude, avec les garde-fous habituels du code.
5. *Seconde contradiction* si l'analyse conclut à agir : GPT-6.3 Astra (OpenRouter), ou Claude Opus si le solde
   OpenRouter ne suffit pas ; puis la décision est reprise. C'est cette décision contredite qui est enregistrée.
6. *Alerte* quand le verdict final est d'agir : un ticket du dépôt qui mentionne son propriétaire, que GitHub
   lui envoie par courriel (aucun mot de passe de messagerie à confier), et un message Telegram s'il est réglé.

La sentinelle ne passe aucun ordre et ne prédit pas une hausse. Garde-fous : deux analyses par jour, cinq jours
avant de réexaminer un actif, plafond mensuel `SENTINEL_MONTHLY_BUDGET_USD` (6 $), réserve du budget jamais
entamée. Quand le plafond est atteint, une alerte le dit par courriel (une seule par mois) et la page l'affiche :
les rondes s'arrêtent jusqu'au 1er du mois suivant. Réglages : `SENTINELLE=arret` pour l'arrêter, `SENTINEL_NOTIFY=tout` pour être prévenu de chaque examen.
Ronde à la demande : « Run workflow » du travail du soir, choix `SENTINELLE`. Essai du courriel : automatisation
« Essai du courriel d'alerte ». Les alertes sont publiques, comme la page : le dépôt est public.

**Archive dans un dépôt privé** (`archive.py`). Le code et la page vivent dans ce dépôt public ; l'historique
des données est recopié chaque soir dans un dépôt privé : analyses et leurs données d'entrée, jugements à 7 et
30 jours, fourchettes émises et leur issue, événements du radar et hypothèses de liens, dépenses, incidents.
Format : des fichiers texte, une ligne JSON par enregistrement, un fichier par type et par mois, où l'on ne
fait qu'ajouter. Pour l'activer : créer le dépôt privé (par défaut `<ce dépôt>_Donnees`, ou la variable
`DEPOT_DONNEES`), puis un jeton GitHub limité à ce dépôt (droit « Contents : Read and write ») enregistré dans
le secret `DONNEES_TOKEN`. L'archive a sa propre automatisation (`archive.yml`), lancée après chaque travail
du soir : sans le secret elle ne fait rien ; si le jeton expire, elle apparaît « en échec » dans l'onglet
« Fiabilité » et rien d'autre n'est touché. Chaque passage met à jour `etat.json` dans le dépôt de données
(heure, ajouts, totaux), témoin que l'écriture fonctionne.

**Radar du monde** (`radar.py`, `world_links.json`, onglet « Monde »). Les événements du moment dans sept
domaines (géopolitique, politique, économie mondiale, technologie, énergie et matières premières,
environnement, société). Le code regroupe les titres qui racontent la même histoire ; un événement n'existe
qu'à partir de trois médias distincts. Un petit modèle range chaque nouvel événement dans une liste fermée de
types, juge sa portée (mondiale, nationale, locale) et le résume d'après les seuls titres. `world_links.json`
dit par quels canaux un type d'événement est supposé toucher des actifs du catalogue : chaque lien est une
hypothèse, enregistrée avec le cours du jour puis comparée à ce que le cours a fait 1, 5 et 20 séances plus
tard (un lien n'est qualifié qu'à partir de 20 hypothèses mesurées). Un fait local, ou un classement par
mots-clés quand le modèle est indisponible, ne crée aucune hypothèse. Le radar ne prévoit rien : une nouvelle
publique est déjà dans les cours. Il est isolé du reste : une panne le fait simplement disparaître de la page.
Réglages : `RADAR=0` pour l'arrêter, `RADAR_MONTHLY_BUDGET_USD` pour son plafond (3 $ par défaut).

**Bilan des analyses** (`bilan.py`, onglet « Bilan »). Chaque analyse enregistrée est comparée à ce que le
marché a réellement fait, à 7 puis à 30 jours : résultat d'une mise fictive de 1 000 en suivant le verdict,
et résultat d'un simple achat le même jour (l'écart est le manque à gagner, ou la perte évitée). Les
analyses pas encore jugées sont montrées avec le cours du moment, à titre provisoire. Un tableau par
segment (verdict, niveau, modèle de décision, type d'actif, tranche de confiance) sert à repérer des biais ;
un segment n'est qualifié qu'à partir de 20 analyses jugées, et aucun réglage ne doit être tiré du bilan
avant une centaine : une erreur isolée n'est pas un biais.

**Fiche d'un actif et résumé de marché.** Un clic sur une ligne du catalogue ouvre la page de l'actif
(`#actif/SYMBOLE`) : cours sur deux ans, cône de projection, tendance observée, risques, et une lecture en
phrases. Tout y est calculé par `catalogue.detail`, sans modèle ; une fiche par actif est publiée dans
`assets/`. Le « résumé du marché » (`market_brief.py`) est le seul texte écrit par un modèle : un appel à
Claude Haiku par reconstruction du catalogue, à partir des seuls chiffres calculés. Chaque nombre de sa
réponse est recherché dans ces chiffres ; s'il en manque un, le texte est écarté et remplacé par un
résumé écrit par le code.

**Deuxième source de cours** (`stooq.py`, écartée pour l'instant). Les cours viennent de Yahoo Finance,
point de défaillance unique. Stooq a été essayé le 24 décembre 2026 depuis GitHub : il répond aux
automates par une vérification de navigateur au lieu des cours. Cette protection n'est pas contournée ;
la source n'entre dans aucun calcul et l'essai est arrêté (`STOOQ_PROBE=1` pour le refaire et afficher
son résultat dans l'onglet « Fiabilité »). Pistes restantes : un fournisseur à clé gratuite pour un
contrôle croisé des seuls actifs suivis, et les places d'échange pour les cryptos.

**Budget des analyses** (`budget.py`). Trois niveaux d'analyse avancée : « rapide » (environ 0,07 $,
modèles les moins chers), « standard » (environ 0,20 $, contradicteur et décision par Claude) et
« approfondie » (environ 0,35 $, contradicteur d'une autre famille de modèles quand le solde
OpenRouter le permet). Le calcul est du code, pas un modèle : crédits Anthropic du mois moins ce que
le journal a compté, solde OpenRouter lu en direct, et une réserve (`RESERVE_ANALYSES`, 10 analyses
standard par défaut) que seules vos demandes peuvent entamer ; la veille et les analyses automatiques
ne dépensent que le surplus, étalé sur les jours restants. Au lancement, « auto » sert le niveau
standard, ou le niveau inférieur si les crédits ne suffisent plus, et l'écrit dans le rapport. Une
question en français courant peut accompagner la demande : un petit modèle la met en forme (actifs,
niveau suggéré, question précise), le code valide et borne ce qu'il propose, puis la décision y répond
en tête du rapport. Réglages : `ANTHROPIC_MONTHLY_CREDITS_USD` (100), `RESERVE_ANALYSES` (10),
`MONTHLY_BUDGET_EUR` (plafond global, 0 = aucun). En ligne de commande :
`python main.py NVDA --manual --level standard --question "Est-ce le moment de renforcer ?"`.

**Veille des actualités** (`watcher.py`). À chaque régénération de la page, les titres de presse
des actifs suivis sont relus ; un modèle peu cher (`claude-haiku-5-5`, environ 0,0003 $ par
lecture) n'est appelé que si des titres ont réellement été publiés depuis la lecture précédente.
Il classe la nouveauté en « rien de notable », « à surveiller » ou « important ». Les signalements
s'affichent en tête de l'onglet Marché ; seuls les « importants » partent sur Telegram
(`WATCH_NOTIFY_LEVEL=tout` pour tout recevoir). La mémoire du veilleur est le fichier `watch.json`
publié avec la page. Réglages : `WATCH=0` pour l'arrêter, `WATCH_MONTHLY_BUDGET_USD` pour son
plafond (5 $ par défaut). Limites : il ne lit que des titres, pas les articles, et se trompe parfois.

**Telegram.** Créez un bot avec @BotFather (commande `/newbot`), envoyez-lui un premier message,
puis relevez votre identifiant de conversation (par exemple auprès de @userinfobot). Fournissez
les deux, soit dans les secrets `TELEGRAM_BOT_TOKEN` et `TELEGRAM_CHAT_ID`, soit en ajoutant au
secret unique `API` le jeton du bot et une ligne « chat id : 123456789 ».

Un actif de la liste de suivi coté depuis moins de quinze mois (Anthropic, `ANT`, par exemple)
est affiché en **suivi simple** : cours et variation seulement, sans fourchette ni analyse.

`site/index.html` est un gabarit fixe ; `site_builder.py` produit `data.json` (cours du
moment, fiches, fourchettes, alertes, fiabilité mesurée, dernières analyses rédigées). La
page recharge ses données toutes les cinq minutes, sans intervention. Les cours viennent de
Yahoo Finance, différés d'environ quinze minutes : c'est une page qui se met à jour seule,
pas un flux à la seconde. Essai en local : `python site_builder.py --out _site`, puis
`python -m http.server -d _site`.

Une page GitHub Pages est **publique**, même avec un dépôt privé (sauf offre Entreprise) :
elle ne contient donc jamais le portefeuille, seulement la liste de suivi. Pour un tableau de
bord complet et privé accessible en ligne, l'application Streamlit peut être hébergée sur
Streamlit Community Cloud avec une liste d'adresses autorisées ; le portefeuille y demanderait
un stockage durable, absent aujourd'hui.

## Modèles

| Clés fournies | Actualités | Avocat du diable | Décision et assistant | Coût mesuré d'une analyse |
|---|---|---|---|---|
| OpenRouter seule | `google/gemini-3.8-flash` | `openai/gpt-6.3-astra` | `claude-opus-5-6` par OpenRouter | environ 0,37 $ |
| OpenRouter + Anthropic | `google/gemini-3.8-flash` | `openai/gpt-6.3-astra` | `claude-opus-5-6` par OpenRouter (API Anthropic avec `LLM_PROVIDER=anthropic`) | environ 0,37 $ |
| Anthropic seule | `claude-sonnet-5-6` | `claude-opus-5-6` | `claude-opus-5-6` | environ 0,31 $ |

Pourquoi trois éditeurs : la lecture de titres ne demande pas un modèle cher ; l'avocat du
diable est plus utile s'il ne partage pas les angles morts du décideur ; la décision finale
reste au modèle le plus rigoureux sur les consignes. Chaque rôle se règle avec `MODEL_NEWS`,
`MODEL_RISK`, `MODEL_CIO`, `MODEL_ASSISTANT` ; un identifiant avec éditeur (`openai/…`) passe
par OpenRouter. Les deux clés peuvent être fournies dans un seul secret nommé `API`.

**Crédits d'API inclus dans un abonnement Claude.** Les formules Max, Ultra et Team comprennent
des crédits d'API mensuels (100 $ en Max), à réclamer une fois : sur claude.ai, *Settings →
Billing → API credits*, choisir l'organisation Console qui doit les recevoir (celle de votre clé
d'API). Ils ne se reportent pas d'un mois sur l'autre et, une fois épuisés, les requêtes sont
refusées sans jamais être facturées à l'abonnement. L'outil s'en sert sans réglage : à chaque
analyse, il vérifie que le compte Anthropic répond et a du crédit ; si oui, les modèles Claude
passent par lui, sinon par OpenRouter. Si le solde OpenRouter ne suffit pas pour GPT ou Gemini
et que le compte Anthropic fonctionne, ces rôles sont confiés à Claude pour l'exécution.
`LLM_PROVIDER=openrouter` ou `anthropic` impose un service.

Avant chaque analyse, un contrôle (`python main.py --check`) vérifie les clés, la
présence des modèles au catalogue et le solde. OpenRouter refuse une requête dont le coût
maximal dépasse une fraction du solde : il faut environ 1 $ de solde pour une analyse avec
GPT-6.3 Astra. Si l'API Anthropic échoue, le même modèle Claude est servi par OpenRouter ; les
étapes déjà payées sont réutilisées lors d'une relance ; pannes et replis s'affichent sur la page.

## Configuration

Tout se règle dans `.env` (liste complète dans `.env.example`).

| Variable | Défaut | Effet |
|---|---|---|
| `MODEL_NEWS` / `MODEL_RISK` / `MODEL_CIO` / `MODEL_ASSISTANT` | voir « Modèles » | modèle de chaque rôle |
| `LLM_PROVIDER` | `auto` | `anthropic` ou `openrouter` pour forcer le service des modèles Claude |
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
├── views/                     les huit pages
├── main.py                    ligne de commande
├── agents/
│   ├── quant_agent.py         statistiques, niveaux, plafond de confiance
│   ├── backtest.py            test glissant de la méthode sur chaque actif
│   ├── market_context.py      corrélations inter-marchés
│   ├── news_agent.py          actualités (LLM)
│   ├── risk_agent.py          avocat du diable (LLM)
│   ├── cio_agent.py           verdict et garde-fous (LLM)
│   ├── llm_client.py          appel des modèles, sorties structurées
│   └── openrouter_client.py   accès par OpenRouter (GPT, Gemini, Claude)
├── orchestrator.py            enchaînement des agents
├── assistant.py               assistant à questions libres (boucle d'outils)
├── forecasting.py             moteur de prévision : volatilité, régimes, fourchettes
├── forecast_journal.py        journal des fourchettes émises, contrôle, dérive
├── usage_log.py               coût de chaque appel de modèle, paliers d'alerte
├── watcher.py                 veille des actualités (titres nouveaux, signalements)
├── catalogue.py               catalogue de 320 actifs
├── preflight.py               contrôle avant paiement (clés, comptes, solde)
├── engine_reference.json      référence multi-actifs mesurée par le laboratoire
├── opportunity.py             fiche d'un actif, grille de lecture, scénarios d'entrée
├── site_builder.py · site/    page web publiée (gabarit + données)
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
│   ├── lab.py                 premier laboratoire : sens du cours, volatilité
│   ├── engine_lab.py          laboratoire du moteur : fourchettes, régimes, risque, sens
│   ├── universe.py            univers de 254 actifs
│   ├── RAPPORT_VALIDATION.md · RAPPORT_MOTEUR.md
│   └── PLAN_MOTEUR_PREDICTIF.md
├── tests/                     tests sans réseau
├── .github/workflows/         ci.yml · site.yml · daily_analysis.yml
├── requirements.txt · requirements-research.txt
└── .env.example
```
