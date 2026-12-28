"""Configuration centrale du projet.

Tous les paramètres viennent de variables d'environnement (fichier `.env` en local,
« secrets » et « variables » dans GitHub Actions). Aucune clé n'est écrite dans le code.

Chaque agent LLM a son propre modèle, son propre niveau d'effort et, si on le
souhaite, sa propre clé API : cela permet de suivre le coût par rôle et de réserver
le modèle le plus capable à la décision finale (agent CIO).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Charge le fichier .env situé à côté de ce fichier (sans écraser l'environnement réel).
load_dotenv(Path(__file__).resolve().parent / ".env")

# Secret unique : les deux clés peuvent être collées ensemble, avec ou sans texte autour, dans une
# seule variable nommée API (ou API_KEYS). Chaque clé est reconnue à son préfixe.
COMBINED_KEY_VARIABLES = ("API", "API_KEYS")
KEY_PATTERNS = {
    "OPENROUTER_API_KEY": r"sk-or-[A-Za-z0-9_-]{20,}",
    "ANTHROPIC_API_KEY": r"sk-ant-[A-Za-z0-9_-]{20,}",
    "TELEGRAM_BOT_TOKEN": r"(?<!\d)\d{8,10}:[A-Za-z0-9_-]{35}(?![A-Za-z0-9_-])",  # jeton donné par BotFather
}
# Identifiant de conversation Telegram : un nombre, reconnu seulement s'il est annoncé comme tel
# (« chat id : 123456789 », « TELEGRAM_CHAT_ID=123456789 », « identifiant Telegram 123456789 »).
CHAT_ID_PATTERN = r"(?i)(?:chat[ _-]?id|identifiant(?: de conversation)?(?: telegram)?|id telegram)\D{0,25}?(-?\d{5,15})(?!\d)"


def load_combined_keys() -> list[str]:
    """Extrait les clés d'un secret unique et les range dans leurs variables habituelles.

    Une clé déjà fournie sous son propre nom n'est jamais remplacée. Renvoie le nom des
    variables renseignées par cette fonction (jamais leur valeur).
    """
    import re

    text = "\n".join(os.getenv(name, "") for name in COMBINED_KEY_VARIABLES)
    filled = []
    for variable, pattern in KEY_PATTERNS.items():
        if os.getenv(variable, "").strip():
            continue
        found = re.search(pattern, text)
        if found:
            os.environ[variable] = found.group(0)
            filled.append(variable)
            if os.getenv("GITHUB_ACTIONS") == "true":
                # Demande à GitHub de masquer cette clé si elle apparaissait un jour dans un journal.
                print(f"::add-mask::{found.group(0)}", flush=True)  # tout de suite : avant toute autre ligne de journal
    if not os.getenv("TELEGRAM_CHAT_ID", "").strip():
        found = re.search(CHAT_ID_PATTERN, text)
        if found:
            os.environ["TELEGRAM_CHAT_ID"] = found.group(1)
            filled.append("TELEGRAM_CHAT_ID")
            if os.getenv("GITHUB_ACTIONS") == "true":
                print(f"::add-mask::{found.group(1)}", flush=True)
    return filled


load_combined_keys()

BASE_DIR = Path(__file__).resolve().parent

# Rôles LLM du pipeline, dans l'ordre d'exécution.
ROLES = ("news", "risk", "cio")

# Modèle par défaut de chaque rôle :
# - news : lecture et classement de titres -> modèle rapide et économique ;
# - risk : raisonnement contradictoire -> modèle fort ;
# - cio  : décision finale, celle sur laquelle on s'appuie avant d'agir -> modèle fort.
DEFAULT_MODELS = {
    "news": "claude-sonnet-5-6",
    "risk": "claude-opus-5-6",
    "cio": "claude-opus-5-6",
    "assistant": "claude-opus-5-6",  # assistant à questions libres (hors chaîne d'analyse)
    "veille": "claude-haiku-5-5",  # veilleur d'actualités : lectures fréquentes et courtes, modèle le moins cher
}
DEFAULT_EFFORTS = {"news": "medium", "risk": "high", "cio": "high", "assistant": "medium", "veille": "low"}
# Répartition par défaut quand une clé OpenRouter est fournie (voir README, « Modèles »).
# Trois éditeurs différents, pour que les angles morts de l'un ne soient pas ceux des autres :
# - news : modèle rapide et peu cher, suffisant pour lire et classer des titres (≈ 0,01 $ par analyse) ;
# - risk : l'avocat du diable vient d'une autre famille que le décideur (≈ 0,23 $) ;
# - cio et assistant : Claude Opus (valeurs de DEFAULT_MODELS), par l'API Anthropic si une clé
#   Anthropic existe, sinon par OpenRouter (≈ 0,14 $ par décision).
# Identifiants vérifiés dans le catalogue OpenRouter le 2026-12-23.
OPENROUTER_MODELS: dict[str, str] = {"news": "google/gemini-3.8-flash", "risk": "openai/gpt-6.3-astra"}


def _env(name: str, default: str = "") -> str:
    """Lit une variable d'environnement en ignorant les valeurs vides."""
    value = os.getenv(name, "").strip()
    return value or default


def _env_float(name: str, default: float, low: float = 0.0, high: float = float("inf")) -> float:
    """Nombre lu dans l'environnement. Accepte la virgule décimale (« 1,5 »). Une valeur
    illisible ou hors des bornes est remplacée par la valeur par défaut, avec un avertissement."""
    raw = _env(name, str(default))
    try:
        value = float(raw.replace(",", "."))
    except ValueError:
        value = float("nan")
    if not (low <= value <= high):
        logging.getLogger(__name__).warning(
            "%s=%r ignoré (attendu : un nombre entre %s et %s) ; valeur par défaut %s utilisée",
            name, raw, low, high, default,
        )
        return default
    return value


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Paramètres du système (valeurs lues une fois à la création de l'objet)."""

    # --- Base de données ---
    db_path: Path = field(
        default_factory=lambda: Path(_env("DB_PATH", str(BASE_DIR / "predictions_log.db")))
    )

    # --- Données de marché ---
    history_years: int = field(default_factory=lambda: _env_int("HISTORY_YEARS", 5))
    # Place de marché utilisée par ccxt pour les paires du type BTC/USDT.
    ccxt_exchange: str = field(default_factory=lambda: _env("CCXT_EXCHANGE", "kraken"))

    # --- Recherche de configurations similaires ---
    n_analogs: int = field(default_factory=lambda: _env_int("N_ANALOGS", 40))
    analog_pool_quantile: float = field(
        default_factory=lambda: _env_float("ANALOG_POOL_QUANTILE", 0.20, 0.01, 1.0)
    )
    analog_min_gap_days: int = field(default_factory=lambda: _env_int("ANALOG_MIN_GAP_DAYS", 7))

    # --- Gestion du risque ---
    # Part du capital que l'on accepte de perdre si l'invalidation est touchée.
    risk_per_trade_pct: float = field(default_factory=lambda: _env_float("RISK_PER_TRADE_PCT", 1.0, 0.01, 100.0))
    # Plafond de taille pour une seule position, en % du capital.
    max_position_pct: float = field(default_factory=lambda: _env_float("MAX_POSITION_PCT", 20.0, 0.1, 100.0))

    # --- Actualités ---
    news_max_items: int = field(default_factory=lambda: _env_int("NEWS_MAX_ITEMS", 45))
    news_max_age_days: int = field(default_factory=lambda: _env_int("NEWS_MAX_AGE_DAYS", 10))
    extra_rss_feeds: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            u.strip() for u in _env("EXTRA_RSS_FEEDS").split(",") if u.strip()
        )
    )

    # --- Portefeuille (données personnelles : fichier local, jamais versionné) ---
    portfolio_db_path: Path = field(
        default_factory=lambda: Path(_env("PORTFOLIO_DB_PATH", str(BASE_DIR / "portfolio.db")))
    )
    # Devise dans laquelle le portefeuille est valorisé.
    base_currency: str = field(default_factory=lambda: _env("BASE_CURRENCY", "EUR").upper())
    # Indice de référence : « et si j'avais simplement acheté cet ETF à la place ? »
    benchmark: str = field(default_factory=lambda: _env("BENCHMARK", "IWDA.AS").upper())
    # Seuils d'alerte de concentration.
    max_currency_pct: float = field(default_factory=lambda: _env_float("MAX_CURRENCY_PCT", 60.0, 1.0, 100.0))
    high_correlation: float = field(default_factory=lambda: _env_float("HIGH_CORRELATION", 0.85, 0.1, 1.0))

    # --- Telegram ---
    telegram_bot_token: str = field(default_factory=lambda: _env("TELEGRAM_BOT_TOKEN"))
    telegram_chat_id: str = field(default_factory=lambda: _env("TELEGRAM_CHAT_ID"))

    # --- Liste de suivi (workflow quotidien) ---
    watchlist: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            t.strip() for t in _env("WATCHLIST", "SPY,BTC-USD").split(",") if t.strip()
        )
    )

    # --- Présentation ---
    # "verdict" : le rapport affiche INVESTIR / VENDRE / ATTENDRE.
    # "neutre"  : il affiche un scénario central (haussier / baissier / neutre)
    #             sans formuler de recommandation d'achat ou de vente.
    display_mode: str = field(default_factory=lambda: _env("DISPLAY_MODE", "verdict").lower())

    # --- Simulation ---
    # Coût d'un aller-retour (frais + écart achat/vente + glissement), en % du montant.
    round_trip_cost_pct: float = field(default_factory=lambda: _env_float("ROUND_TRIP_COST_PCT", 0.2, 0.0, 10.0))
    # Coût annuel de financement d'une position à effet de levier, en %.
    financing_rate_pct: float = field(default_factory=lambda: _env_float("FINANCING_RATE_PCT", 6.0, 0.0, 100.0))

    # --- Dépenses de modèles ---
    # Alerte à chaque palier de dépense mensuelle franchi (10 € = alerte à 10, 20, 30 €…).
    spend_alert_step_eur: float = field(default_factory=lambda: _env_float("SPEND_ALERT_STEP_EUR", 10.0, 1.0, 10_000.0))
    # Plafond mensuel : au-delà, les analyses rédigées automatiques sont suspendues. 0 = pas de plafond.
    monthly_budget_eur: float = field(default_factory=lambda: _env_float("MONTHLY_BUDGET_EUR", 0.0, 0.0, 100_000.0))
    # Délai minimal, en jours, entre deux analyses rédigées automatiques d'un même actif (1 = chaque jour).
    analysis_every_days: int = field(default_factory=lambda: _env_int("ANALYSIS_EVERY_DAYS", 1))

    # Plafond mensuel du veilleur d'actualités, en dollars (0 = aucun plafond).
    watch_monthly_budget_usd: float = field(default_factory=lambda: _env_float("WATCH_MONTHLY_BUDGET_USD", 5.0, 0.0, 10_000.0))
    # Signalements envoyés sur le téléphone : "important" (défaut) ou "tout" (aussi les « à surveiller »).
    watch_notify_level: str = field(default_factory=lambda: _env("WATCH_NOTIFY_LEVEL", "important").lower())
    # Plafond mensuel du radar du monde (classement des événements par le petit modèle), en dollars.
    radar_monthly_budget_usd: float = field(default_factory=lambda: _env_float("RADAR_MONTHLY_BUDGET_USD", 3.0, 0.0, 10_000.0))
    # Sentinelle (sentinelle.py) : plafond mensuel de ses analyses automatiques, en dollars (0 = aucun plafond).
    sentinel_monthly_budget_usd: float = field(default_factory=lambda: _env_float("SENTINEL_MONTHLY_BUDGET_USD", 6.0, 0.0, 10_000.0))
    # Alertes de la sentinelle : "action" (défaut : seulement quand le verdict final est d'agir) ou "tout" (chaque examen).
    sentinel_notify: str = field(default_factory=lambda: _env("SENTINEL_NOTIFY", "action").lower())
    # --- Budget des analyses (budget.py) ---
    # Crédits de l'API Anthropic disponibles chaque mois (100 $ avec l'abonnement Max), en dollars.
    anthropic_monthly_credits_usd: float = field(default_factory=lambda: _env_float("ANTHROPIC_MONTHLY_CREDITS_USD", 100.0, 0.0, 1_000_000.0))
    # Réserve gardée pour vos demandes, en nombre d'analyses standard : l'automatique ne l'entame jamais.
    reserve_analyses: float = field(default_factory=lambda: _env_float("RESERVE_ANALYSES", 10.0, 0.0, 10_000.0))

    # --- LLM ---
    # "auto" : active le repli automatique côté serveur quand le modèle le prend en charge.
    llm_fallbacks: str = field(default_factory=lambda: _env("ANTHROPIC_FALLBACKS", "auto"))

    def model_for(self, role: str) -> str:
        """Modèle du rôle : MODEL_NEWS / MODEL_RISK / MODEL_CIO / MODEL_ASSISTANT, sinon valeur par défaut.

        Avec une clé OpenRouter, la répartition par défaut mêle plusieurs éditeurs
        (voir OPENROUTER_MODELS) ; sans elle, tous les rôles utilisent Claude.
        """
        default = DEFAULT_MODELS[role]
        if self.openrouter_key_for(role):
            default = OPENROUTER_MODELS.get(role, default)
        return _env(f"MODEL_{role.upper()}", default)

    def effort_for(self, role: str) -> str:
        """Niveau d'effort du rôle : EFFORT_NEWS / EFFORT_RISK / EFFORT_CIO."""
        return _env(f"EFFORT_{role.upper()}", DEFAULT_EFFORTS[role])

    def openrouter_key_for(self, role: str) -> str | None:
        """Clé OpenRouter du rôle (OPENROUTER_API_KEY_<ROLE>), sinon la clé commune."""
        return _env(f"OPENROUTER_API_KEY_{role.upper()}", "") or _env("OPENROUTER_API_KEY", "") or None

    def anthropic_key_available(self, role: str) -> bool:
        """Vrai si une clé Anthropic est fournie pour ce rôle (clé dédiée ou clé commune)."""
        return bool(self.api_key_for(role) or _env("ANTHROPIC_API_KEY", ""))

    def provider_for(self, role: str) -> str:
        """Service qui sert le modèle du rôle : "openrouter" ou "anthropic" (API directe).

        - Un identifiant avec éditeur (« openai/… », « google/… », « anthropic/… ») ne
          peut passer que par OpenRouter.
        - LLM_PROVIDER=anthropic ou openrouter force le choix pour les modèles Claude.
        - Sinon : OpenRouter dès qu'une clé OpenRouter existe (une seule facture, un seul
          solde à surveiller) ; l'API Anthropic seulement quand elle est la seule clé fournie.
        """
        if "/" in self.model_for(role):
            return "openrouter"
        forced = _env("LLM_PROVIDER", "auto").lower()
        if forced in ("anthropic", "openrouter"):
            return forced
        return "openrouter" if self.openrouter_key_for(role) else "anthropic"

    def has_llm_key(self, role: str = "cio") -> bool:
        """Vrai si la clé du service qui sert ce rôle est disponible."""
        if self.provider_for(role) == "openrouter":
            return bool(self.openrouter_key_for(role))
        return self.anthropic_key_available(role)

    def api_key_for(self, role: str) -> str | None:
        """Clé du rôle si elle existe (ANTHROPIC_API_KEY_NEWS, ...), sinon None.

        None laisse le SDK résoudre seul les identifiants : ANTHROPIC_API_KEY,
        puis le profil créé par `ant auth login`.
        """
        return _env(f"ANTHROPIC_API_KEY_{role.upper()}") or None


def get_settings() -> Settings:
    """Construit les paramètres à partir de l'environnement courant."""
    return Settings()
