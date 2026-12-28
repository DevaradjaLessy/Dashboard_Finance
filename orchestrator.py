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
import fundamentals as fundamentals_module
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
    fundamentals: fundamentals_module.Fundamentals | None = None  # None : sans objet ou indisponibles
    saved: bool = False
    skipped: bool = False  # recommandation déjà enregistrée pour cette séance
    models: dict[str, str] = field(default_factory=dict)
    request: dict | None = None  # niveau d'analyse servi, sa raison et la question posée (budget.py)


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
            {
                "decision": result.decision.model_dump(),
                "recommendation": reco.model_dump(),
                "fundamentals": result.fundamentals.model_dump() if result.fundamentals else None,
                "request": result.request,
            },
            ensure_ascii=False,
        ),
        "report_md": result.report_md,
    }


def _with_request(report_md: str, request: dict | None) -> str:
    """Rappelle en tête du rapport la question posée et le niveau d'analyse servi."""
    if not request:
        return report_md
    lines = []
    if request.get("question"):
        lines.append(f"**Votre question :** {request['question']}")
    if request.get("level"):
        lines.append(f"_Niveau d'analyse : {request['level']} — {request.get('reason', '')}_".replace(" — _", "_"))
    if not lines:
        return report_md
    head, _, rest = report_md.partition("\n\n")
    return head + "\n\n" + "\n\n".join(lines) + "\n\n" + rest


def _cached(schema, ticker: str, entry_date: str, role: str, settings: Settings):
    """Sortie d'agent en réserve pour cette séance, ou None (absente ou illisible)."""
    payload = database.cache_get(ticker, entry_date, role, settings.db_path)
    if payload is None:
        return None
    try:
        return schema.model_validate_json(payload)
    except Exception:
        return None


def run_analysis(
    ticker: str,
    settings: Settings | None = None,
    save: bool = True,
    skip_if_recorded: bool = False,
    on_step: Callable[[str], None] | None = None,
    position: dict | None = None,
    request: dict | None = None,
) -> AnalysisResult:
    """Analyse complète d'un actif.

    Args:
        ticker: symbole Yahoo (SPY, BTC-USD, GC=F) ou paire ccxt (BTC/USDT).
        save: enregistre la recommandation dans SQLite.
        skip_if_recorded: si une recommandation existe déjà pour la dernière séance,
            s'arrête après le calcul quantitatif (aucun appel LLM, aucun coût).
        on_step: fonction appelée avec le nom de chaque étape (barre de progression).
        position: situation de l'utilisateur sur l'actif (`portfolio.situation`) ; la décision en
            tient compte. Elle n'est ni enregistrée dans la base ni publiée.
    """
    settings = settings or get_settings()
    step = on_step or (lambda _name: None)
    # Même règle partout (automatisation, pages locales) : l'API Anthropic quand le compte répond et a
    # du crédit, sinon OpenRouter. Sans ce contrôle, les pages locales envoyaient tout sur OpenRouter.
    try:
        import preflight

        preflight.prefer_anthropic(settings)
    except Exception as exc:  # le contrôle ne doit jamais empêcher une analyse
        log.info("choix du service non vérifié (%s)", type(exc).__name__)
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

    step("Analyse fondamentale")
    result.fundamentals = load_fundamentals(ticker)

    # Une étape déjà obtenue (et payée) pour cette séance est réutilisée : si la décision échoue,
    # relancer l'analyse ne repaie ni les actualités ni l'avocat du diable.
    result.news = _cached(news_agent.NewsReport, ticker, quant.as_of, "news", settings) if save else None
    if result.news is None:
        step("Lecture des actualités")
        result.news = news_agent.run(ticker, settings)
        if save and result.news.analyse is not None:
            database.cache_put(ticker, quant.as_of, "news", settings.model_for("news"),
                               result.news.model_dump_json(), settings.db_path)
    else:
        step("Lecture des actualités (déjà faite pour cette séance, réutilisée)")

    result.risk = _cached(risk_agent.RiskAnalysis, ticker, quant.as_of, "risk", settings) if save else None
    if result.risk is None:
        step("Avocat du diable")
        result.risk = risk_agent.run(quant, result.news, settings, result.fundamentals)
        if save:
            database.cache_put(ticker, quant.as_of, "risk", settings.model_for("risk"),
                               result.risk.model_dump_json(), settings.db_path)
    else:
        step("Avocat du diable (déjà fait pour cette séance, réutilisé)")

    step("Arbitrage du CIO")
    question = (request or {}).get("question") or None
    result.decision = cio_agent.decide(quant, result.news, result.risk, settings, result.fundamentals, position, question)
    result.request = request
    result.reco = cio_agent.finalize(result.decision, quant, position)
    result.models = {role: settings.model_for(role) for role in ROLES}

    result.report_md = render_markdown(
        quant, result.news, result.risk, result.decision, result.reco, settings.display_mode,
        result.fundamentals, position,
    )

    result.report_md = _with_request(result.report_md, request)

    if save:
        step("Enregistrement")
        save_result(result, settings)
    return result


def save_result(result: AnalysisResult, settings: Settings | None = None) -> AnalysisResult:
    """Enregistre une analyse terminée. Une recommandation déjà enregistrée pour la séance est conservée."""
    settings = settings or get_settings()
    result.prediction_id, result.saved = database.save_prediction(_record(result), settings.db_path)
    if not result.saved:
        log.info("%s : une recommandation existait déjà pour la séance du %s, elle est conservée",
                 result.ticker, result.quant.as_of)
    # L'analyse est enregistrée : la réserve des étapes payées n'a plus d'utilité.
    database.cache_clear(result.ticker, result.quant.as_of, settings.db_path)
    return result


def second_opinion(result: AnalysisResult, settings: Settings | None = None, request: dict | None = None,
                   on_step: Callable[[str], None] | None = None) -> AnalysisResult:
    """Soumet une analyse terminée à un second contradicteur, puis fait trancher de nouveau.

    Le calcul quantitatif et les actualités sont repris tels quels (rien n'est repayé) ; seuls l'avocat
    du diable (modèle du rôle « risk » des réglages reçus) et la décision sont refaits. L'analyse reçue
    n'est pas modifiée : une nouvelle est renvoyée, non enregistrée.
    """
    settings = settings or get_settings()
    step = on_step or (lambda _name: None)
    step("Seconde contradiction")
    risk = risk_agent.run(result.quant, result.news, settings, result.fundamentals)
    step("Nouvel arbitrage du CIO")
    question = (request or {}).get("question") or None
    decision = cio_agent.decide(result.quant, result.news, risk, settings, result.fundamentals, None, question)
    reco = cio_agent.finalize(decision, result.quant, None)
    report_md = render_markdown(result.quant, result.news, risk, decision, reco, settings.display_mode, result.fundamentals, None)
    return AnalysisResult(
        ticker=result.ticker, quant=result.quant, data=result.data, news=result.news, risk=risk, decision=decision, reco=reco,
        report_md=_with_request(report_md, request), fundamentals=result.fundamentals,
        models={role: settings.model_for(role) for role in ROLES}, request=request,
    )


def load_fundamentals(ticker: str) -> fundamentals_module.Fundamentals | None:
    """Fondamentaux de l'actif, ou None quand ils sont sans objet (fonds, crypto…) ou en panne."""
    try:
        return fundamentals_module.fetch(ticker)
    except fundamentals_module.FundamentalsError as exc:
        log.info("%s : %s", ticker, exc)
    except Exception as exc:  # la source des comptes ne doit jamais bloquer l'analyse
        log.warning("%s : fondamentaux en panne (%s)", ticker, type(exc).__name__)
    return None


def load_stored(row: dict) -> AnalysisResult:
    """Reconstruit une analyse à partir d'une ligne de la table `predictions`."""
    stored = json.loads(row["decision_json"])
    stored_fundamentals = stored.get("fundamentals")
    return AnalysisResult(
        ticker=row["ticker"],
        quant=QuantReport.model_validate_json(row["quant_json"]),
        news=NewsReport.model_validate_json(row["news_json"]),
        risk=RiskAnalysis.model_validate_json(row["risk_json"]),
        decision=CIODecision.model_validate(stored["decision"]),
        reco=Recommendation.model_validate(stored["recommendation"]),
        fundamentals=fundamentals_module.Fundamentals.model_validate(stored_fundamentals)
        if stored_fundamentals
        else None,
        report_md=row["report_md"],
        prediction_id=row["id"],
        saved=True,
        models=json.loads(row["models"] or "{}"),
    )
