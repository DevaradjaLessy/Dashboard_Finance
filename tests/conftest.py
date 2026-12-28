"""Outils communs aux tests : cours synthétiques et réponses LLM simulées.

Aucun test n'utilise le réseau ni une vraie clé API.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import os

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.cio_agent import CIODecision  # noqa: E402
from agents.news_agent import NewsAnalysis, NewsItem  # noqa: E402
from agents.risk_agent import RiskAnalysis  # noqa: E402


def make_ohlcv(n: int = 1500, seed: int = 7, start: str = "2021-01-04", drift: float = 0.0003) -> pd.DataFrame:
    """Marche aléatoire reproductible sur jours ouvrés (ressemble à une action)."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(drift, 0.012, n)
    close = 100 * np.exp(np.cumsum(returns))
    spread = np.abs(rng.normal(0, 0.006, n)) + 0.002
    index = pd.bdate_range(start, periods=n)
    return pd.DataFrame(
        {
            "Open": close * (1 + rng.normal(0, 0.003, n)),
            "High": close * (1 + spread),
            "Low": close * (1 - spread),
            "Close": close,
            "Volume": rng.integers(1_000_000, 5_000_000, n).astype(float),
        },
        index=index,
    )


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    return make_ohlcv()


def fake_news_analysis() -> NewsAnalysis:
    return NewsAnalysis(
        sentiment="neutre",
        score_sentiment=5,
        resume="Titres partagés.",
        lecture_macro="Non couvert par les sources.",
        catalyseurs=[],
        risques_macro=["Décision de banque centrale"],
        couverture="moyenne",
        limites="Titres seuls.",
    )


def fake_risk_analysis() -> RiskAnalysis:
    return RiskAnalysis(
        failles_these_haussiere=["Avantage non démontré"],
        fragilite_statistiques=["Échantillon réduit"],
        scenarios_baisse=[],
        risques_de_queue=["Choc de liquidité"],
        biais_cognitifs=["Biais de confirmation"],
        couts_et_execution="Frais et glissement réduisent l'avantage.",
        niveau_risque="modéré",
        argument_le_plus_fort="La probabilité ne se distingue pas du taux de base.",
    )


def fake_decision(**overrides) -> CIODecision:
    base = dict(
        resume_statistiques="Statistiques proches du taux de base.",
        lecture_marche="Contexte mitigé.",
        mecanique_marche="Volatilité dans la norme.",
        these_haussiere=["Tendance de fond"],
        these_baissiere=["Avantage statistique faible"],
        scenario_haussier="Poursuite de la hausse.",
        scenario_neutre="Consolidation.",
        scenario_baissier="Retour sous les moyennes.",
        verdict="INVESTIR",
        confiance=90,
        justification_incertitude="Échantillon limité.",
        niveau_invalidation="achat_atr_2x",
        facteur_taille="demi",
        justification_taille="Confiance moyenne.",
        conditions_de_revision="Cassure du support.",
        limites=["Analyse technique seule"],
    )
    base.update(overrides)
    return CIODecision(**base)


def fake_news_items() -> list[NewsItem]:
    return [
        NewsItem(
            title="Les marchés hésitent avant la banque centrale",
            source="Test",
            published="2026-12-20 09:00",
            category="macro",
            link="https://example.com/a",
        )
    ]


@pytest.fixture(autouse=True)
def _isolation(tmp_path, monkeypatch):
    """Aucun test n'écrit dans les bases du dépôt ni n'appelle le réseau pour un taux de change.

    Un test qui a besoin d'une base précise redéfinit DB_PATH lui-même.
    """
    monkeypatch.setenv("DB_PATH", str(tmp_path / "predictions_test.db"))
    monkeypatch.setenv("PORTFOLIO_DB_PATH", str(tmp_path / "portfolio_test.db"))
    monkeypatch.delenv("STOOQ_PROBE", raising=False)  # l'essai de la deuxième source de cours appelle le réseau
    monkeypatch.setenv("RADAR", "0")  # le radar du monde lit des flux d'actualités : testé à part, avec des flux simulés
    monkeypatch.setenv("MACRO", "0")  # les conditions macro lisent des sites officiels : testées à part, avec des réponses simulées
    # Variables que le code règle lui-même pendant une exécution : remises à zéro après chaque test.
    for name in ("LLM_PROVIDER", "LLM_PROVIDER_AUTO", "MODEL_NEWS", "MODEL_RISK", "MODEL_CIO", "MODEL_ASSISTANT",
                 "EFFORT_NEWS", "EFFORT_RISK", "EFFORT_CIO", "FIRECRAWL_API", "FIRECRAWL_API_KEY", "FIRECRAWL_MONTHLY_CREDITS",
                 "FIRECRAWL_CONFIGURED", "CODE_ASSISTANT"):
        monkeypatch.delenv(name, raising=False)
    import usage_log

    monkeypatch.setattr(usage_log, "eur_per_usd", lambda: None)


class ReseauInterdit(RuntimeError):
    """Un test a tenté d'ouvrir une connexion réseau : il doit simuler sa source."""


@pytest.fixture(autouse=True)
def _ni_reseau_ni_cles(monkeypatch):
    """Aucun test n'ouvre de connexion ni ne voit une vraie clé (fichier .env local compris)."""
    import socket

    def refuse(self, address, *args, **kwargs):
        raise ReseauInterdit(f"connexion réseau tentée pendant un test : {address!r}")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    for name in list(os.environ):
        if name in ("API", "API_KEYS", "WATCH_STATE_PATH", "SITE_URL", "CADENCE_LOG_PATH", "WORKFLOWS_STATE_DIR", "RUN_SCHEDULE") \
                or "API_KEY" in name or name.startswith("TELEGRAM_"):
            monkeypatch.delenv(name, raising=False)
    # Même résultat sur un poste et sur GitHub : les variables que GitHub Actions fournit à chaque exécution
    # (numéro, déclencheur, dépôt, auteur…) ne doivent pas influencer un test.
    for name in list(os.environ):
        if name.startswith("GITHUB_") or name in ("CI", "RUNNER_OS"):
            monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _budget_sans_reseau(monkeypatch):
    """Le budget lit un solde en ligne et l'état de la veille : remplacés par un portefeuille bien garni,
    sauf dans les tests du budget lui-même (qui construisent leurs propres portefeuilles)."""
    import budget
    import main
    monkeypatch.setattr(main, "_openrouter_account", lambda settings: None)
    monkeypatch.setattr(main, "_watch_spend", lambda: 0.0)
    monkeypatch.setattr(budget, "wallets", lambda *args, **kwargs: budget.Wallets(
        anthropic_left=100.0, openrouter_left=None, anthropic_spent=0.0, claude_via="anthropic", reserve_usd=2.0, days_left=10))


@pytest.fixture(autouse=True)
def _no_preflight_network(monkeypatch):
    """Le contrôle avant paiement appelle le réseau : il est neutralisé, sauf dans ses propres tests."""
    import preflight

    monkeypatch.setattr(preflight, "check", lambda n_assets, settings=None: {
        "ok": True, "notes": [], "blocking": [], "served_by": {}})


@pytest.fixture(autouse=True)
def _no_catalogue_network(monkeypatch):
    """Le catalogue interroge la source de cours pour des centaines d'actifs : neutralisé hors de ses tests."""
    import catalogue

    monkeypatch.setattr(catalogue, "load_or_build", lambda url=None, **kwargs: {
        "generated_at": "2026-12-23T08:00:00Z", "categories": [], "assets": [], "failed": []})


@pytest.fixture(autouse=True)
def _no_watcher_network(monkeypatch):
    """Le veilleur lit des flux d'actualités et appelle un modèle : neutralisé hors de ses tests."""
    import preflight
    import watcher

    monkeypatch.setattr(watcher, "published", lambda url, timeout=20: None)
    monkeypatch.setattr(watcher, "load_previous", lambda url, timeout=20, attempts=3: (None, "aucun état publié pour l'instant (première passe)"))
    monkeypatch.setattr(watcher, "asset_titles", lambda ticker, settings, now=None: (ticker, []))
    monkeypatch.setattr(preflight, "prefer_anthropic", lambda settings=None: False)
