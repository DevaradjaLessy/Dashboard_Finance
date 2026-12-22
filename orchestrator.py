"""Chef d'orchestre : enchaîne les quatre agents et produit le rapport.

    quant (Python)  ->  actualités (LLM)  ->  avocat du diable (LLM)  ->  CIO (LLM)
                                                                           |
                              garde-fous Python (confiance, invalidation, taille)
                                                                           |
                                        rapport Markdown + enregistrement SQLite

La chaîne est linéaire et chaque étape reçoit des objets typés : un graphe
d'agents (LangGraph) n'apporterait ici qu'une dépendance de plus.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

import database
from agents import cio_agent, news_agent, quant_agent, risk_agent
from agents.cio_agent import CIODecision, Recommendation
from agents.news_agent import NewsReport
from agents.quant_agent import QuantReport
from agents.risk_agent import RiskAnalysis
from config import ROLES, Settings, get_settings
from report import render_markdown

log = logging.getLogger(__name__)


@dataclass
class AnalysisResult:
    """Tout ce qu'une analyse produit."""

    ticker: str
    quant: QuantReport
    data: pd.DataFrame | None = None  # cours + indicateurs, pour les graphiques
    news: NewsReport | None = None
    risk: RiskAnalysis | None = None
    decision: CIODecision | None = None
    reco: Recommendation | None = None
    report_md: str = ""
    prediction_id: int | None = None
    saved: bool = False
    skipped: bool = False  # recommandation déjà enregistrée pour cette séance
    models: dict[str, str] = field(default_factory=dict)


def _record(result: AnalysisResult) -> dict:
    """Met une analyse au format d'une ligne de la table `predictions`."""
    quant, reco = result.quant, result.reco
    h7, h30 = quant.horizon(7), quant.horizon(30)
    return {
        "ticker": quant.ticker,
        "asset_name": result.news.asset_name,
        "verdict": reco.verdict,
        "confidence": reco.confidence,
        "entry_date": quant.as_of,
        "entry_price": quant.last_close,
        "invalidation_price": reco.invalidation_price,
        "invalidation_rule": reco.invalidation_key,
        "position_size_pct": reco.position_size_pct,
        "prob_up_7d": h7.prob_up_pct,
        "prob_up_30d": h30.prob_up_pct,
        "avg_return_7d": h7.mean_return_pct,
        "avg_return_30d": h30.mean_return_pct,
        "n_analogs": quant.n_analogs,
        "neutral_band_7d_pct": h7.neutral_band_pct,
        "neutral_band_30d_pct": h30.neutral_band_pct,
        "models": json.dumps(result.models),
        "quant_json": quant.model_dump_json(),
        "news_json": result.news.model_dump_json(),
        "risk_json": result.risk.model_dump_json(),
        "decision_json": json.dumps(
            {"decision": result.decision.model_dump(), "recommendation": reco.model_dump()},
            ensure_ascii=False,
        ),
        "report_md": result.report_md,
    }


def run_analysis(
    ticker: str,
    settings: Settings | None = None,
    save: bool = True,
    skip_if_recorded: bool = False,
    on_step: Callable[[str], None] | None = None,
) -> AnalysisResult:
    """Analyse complète d'un actif.

    Args:
        ticker: symbole Yahoo (SPY, BTC-USD, GC=F) ou paire ccxt (BTC/USDT).
        save: enregistre la recommandation dans SQLite.
        skip_if_recorded: si une recommandation existe déjà pour la dernière séance,
            s'arrête après le calcul quantitatif (aucun appel LLM, aucun coût).
        on_step: fonction appelée avec le nom de chaque étape (barre de progression).
    """
    settings = settings or get_settings()
    step = on_step or (lambda _name: None)
    # Majuscules : « spy » et « SPY » désignent le même actif et ne doivent pas
    # créer deux recommandations distinctes.
    ticker = ticker.strip().upper()

    step("Calcul quantitatif")
    quant, data = quant_agent.run(ticker, settings)
    result = AnalysisResult(ticker=ticker, quant=quant, data=data)

    if skip_if_recorded:
        existing = database.find_prediction(ticker, quant.as_of, settings.db_path)
        if existing is not None:
            result.prediction_id, result.skipped = existing, True
            return result

    step("Lecture des actualités")
    result.news = news_agent.run(ticker, settings)

    step("Avocat du diable")
    result.risk = risk_agent.run(quant, result.news, settings)

    step("Arbitrage du CIO")
    result.decision = cio_agent.decide(quant, result.news, result.risk, settings)
    result.reco = cio_agent.finalize(result.decision, quant)
    result.models = {role: settings.model_for(role) for role in ROLES}

    result.report_md = render_markdown(
        quant, result.news, result.risk, result.decision, result.reco, settings.display_mode
    )

    if save:
        step("Enregistrement")
        result.prediction_id, result.saved = database.save_prediction(
            _record(result), settings.db_path
        )
        if not result.saved:
            log.info(
                "%s : une recommandation existait déjà pour la séance du %s, elle est conservée",
                ticker, quant.as_of,
            )
    return result


def load_stored(row: dict) -> AnalysisResult:
    """Reconstruit une analyse à partir d'une ligne de la table `predictions`."""
    stored = json.loads(row["decision_json"])
    return AnalysisResult(
        ticker=row["ticker"],
        quant=QuantReport.model_validate_json(row["quant_json"]),
        news=NewsReport.model_validate_json(row["news_json"]),
        risk=RiskAnalysis.model_validate_json(row["risk_json"]),
        decision=CIODecision.model_validate(stored["decision"]),
        reco=Recommendation.model_validate(stored["recommendation"]),
        report_md=row["report_md"],
        prediction_id=row["id"],
        saved=True,
        models=json.loads(row["models"] or "{}"),
    )
