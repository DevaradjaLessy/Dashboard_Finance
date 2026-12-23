"""Fiche de décision d'un actif : fourchettes de cours, grille de lecture, scénarios d'entrée.

Ce module s'appuie sur ce que le laboratoire (research/RAPPORT_VALIDATION.md) a mesuré
sur des cours réels, testés de 2010 à 2026 :

- de 1 semaine à 3 mois, aucun modèle testé ne prévoit le SENS du cours mieux que le
  taux de base de l'actif ; à 6 et 12 mois la question reste ouverte (test peu puissant).
  Aucune probabilité de hausse « intelligente » n'est donc affichée, seulement ce taux ;
- la VOLATILITÉ se prévoit, et les fourchettes de cours à 80 % qu'on en tire, calibrées
  sur l'historique de chaque actif, contiennent le cours environ 4 fois sur 5.

Le score est une LISTE DE CONTRÔLE : il dit si le dossier coche des critères de prudence
(comptes solides, prix raisonnable, tendance, risque contenu). Les critères de tendance
n'ont pas battu le taux de base ; ceux de comptes, de valorisation et de contexte n'ont
pas été testés. Un score élevé n'est donc jamais une prévision, encore moins une garantie.
"""

from __future__ import annotations

import math
from datetime import datetime
from statistics import NormalDist

import numpy as np
import pandas as pd
from pydantic import BaseModel

from agents.quant_agent import QuantReport
from fundamentals import Fundamentals
from portfolio_risk import size_position

RANGE_HORIZONS = {"1 semaine": 7, "1 mois": 30, "3 mois": 91}  # en jours calendaires
Z80 = 1.2816  # demi-largeur d'une fourchette à 80 % sous loi normale
MIN_SAMPLES = 40  # observations sans recouvrement nécessaires pour calibrer sur l'actif

# Pondération de la grille selon le type d'actif (total : 100). Un actif sans comptes
# (fonds, crypto, matière première) n'a ni « comptes » ni « valorisation ».
WEIGHTS = {
    "société": {"comptes": 25, "valorisation": 20, "tendance": 20, "risque": 25, "contexte": 10},
    "autre": {"comptes": 0, "valorisation": 0, "tendance": 40, "risque": 45, "contexte": 15},
}
CATEGORIES = (
    "Opportunité intéressante", "Achat à étudier", "Surveillance", "Attente d'un meilleur prix",
    "Position à conserver", "Vente à étudier", "Risque élevé",
)


class PriceRange(BaseModel):
    horizon: str
    low: float
    high: float
    low_pct: float
    high_pct: float
    base_rate_up_pct: float  # fréquence historique de hausse de l'actif sur cet horizon
    prob_loss_10_pct: float  # probabilité estimée d'une baisse de 10 % ou plus
    calibrated: bool = True  # False : historique court, bornes surtout tirées de la référence multi-actifs
    calendar_days: int = 0
    own_weight: float = 1.0  # poids du passé de l'actif face à la référence (0 à 1)
    regime: str = ""  # régime de volatilité de l'actif au moment de la prévision
    floored: bool = False  # True : borne basse ramenée au plancher (actif trop volatil pour cet horizon)


class Check(BaseModel):
    component: str
    label: str
    passed: float  # 1 = critère rempli, 0,5 = à moitié, 0 = non
    detail: str


class EntryScenario(BaseModel):
    label: str
    entry: float
    stop: float
    target: float  # borne haute de la fourchette à 3 mois : un niveau plausible, pas un objectif
    reward_risk: float
    # Probabilité d'atteindre le niveau haut avant le stop si le cours n'a aucune tendance
    # (marche au hasard) : 1 / (1 + ratio). Un ratio élevé se paie par une probabilité faible.
    neutral_hit_prob_pct: float
    quantity: float
    amount: float
    loss_at_stop: float  # frais et écart achat/vente inclus
    gain_at_target: float
    warnings: list[str]


class AssetCard(BaseModel):
    ticker: str
    name: str
    currency: str
    as_of: str
    price: float
    kind: str  # "société" ou "autre"
    score: int
    component_scores: dict[str, float]  # points obtenus par composante
    component_max: dict[str, float]
    category: str
    category_reason: str
    checks: list[Check]
    ranges: list[PriceRange]
    volatility_pct: float  # volatilité prévue (EWMA), annualisée
    regime: str = ""  # calme / tendu / crise : volatilité du moment face au passé de l'actif
    regime_detail: str = ""
    risk_level: str  # faible / modéré / élevé
    invalidation: float | None
    scenarios: list[EntryScenario]
    notes: list[str]


# --------------------------------------------------------------------------- #
# Fourchettes de cours (méthode validée par le laboratoire)
# --------------------------------------------------------------------------- #
def bars_per_year(close: pd.Series) -> float:
    """Nombre de séances par an de l'actif : environ 252 pour une action, 365 pour une crypto."""
    span = max((close.index[-1] - close.index[0]).days, 1)
    return len(close) / span * 365.25


def horizon_bars(close: pd.Series, calendar_days: int) -> int:
    """Convertit un horizon en jours calendaires en nombre de séances de l'actif."""
    return max(int(round(calendar_days / 365.25 * bars_per_year(close))), 1)


def ewma_daily_volatility(close: pd.Series) -> pd.Series:
    """Volatilité par séance, prévue par lissage exponentiel des rendements au carré (série datée)."""
    return np.sqrt(close.pct_change().pow(2).ewm(alpha=0.06, adjust=False).mean())


def ewma_volatility(close: pd.Series) -> float:
    """Dernière volatilité par séance prévue."""
    return float(ewma_daily_volatility(close).iloc[-1])


def standardized_outcomes(close: pd.Series, h: int) -> np.ndarray:
    """Rendements passés à h séances, divisés par la volatilité prévue à leur date.

    Une observation toutes les h séances (fenêtres sans recouvrement). Leur distribution
    dit de combien d'« écarts-types prévus » cet actif a réellement bougé, vers le haut
    comme vers le bas : queues épaisses et dérive y sont déjà.
    """
    sigma = ewma_daily_volatility(close) * math.sqrt(h)
    forward = close.shift(-h) / close - 1
    frame = pd.DataFrame({"sigma": sigma, "forward": forward}).dropna()
    frame = frame[frame["sigma"] > 0].iloc[::h]
    return (frame["forward"] / frame["sigma"]).to_numpy()


def range_quantiles(outcomes: np.ndarray) -> tuple[float, float, bool]:
    """Bornes d'une fourchette à 80 %, en écarts-types prévus : quantiles 10 % et 90 % du passé
    de l'actif, ou ±1,2816 (loi normale) si l'historique est trop court."""
    if len(outcomes) >= MIN_SAMPLES:
        low, high = np.quantile(outcomes, [0.10, 0.90])
        return float(low), float(high), True
    return -Z80, Z80, False


def price_ranges(close: pd.Series) -> list[PriceRange]:
    """Fourchettes à 80 % du modèle champion du moteur (forecasting.py), de 1 semaine à 12 mois."""
    import forecasting

    return [
        PriceRange(
            horizon=f["horizon"], low=f["low"], high=f["high"], low_pct=round(f["low_pct"], 1),
            high_pct=round(f["high_pct"], 1), base_rate_up_pct=f["base_rate_up_pct"],
            prob_loss_10_pct=f["prob_loss_10_pct"],
            # Moins de dix fenêtres indépendantes : les bornes viennent surtout de la référence.
            calibrated=f["own_weight"] >= 1 / 3,
            calendar_days=f["calendar_days"], own_weight=f["own_weight"], regime=f["regime"],
            floored=bool(f.get("floored", False)),
        )
        for f in forecasting.forecast(close)
    ]


def find_range(ranges: list[PriceRange], horizon: str) -> PriceRange:
    """Fourchette d'un horizon donné (« 1 mois », « 3 mois »…)."""
    return next(r for r in ranges if r.horizon == horizon)


# --------------------------------------------------------------------------- #
# Grille de score
# --------------------------------------------------------------------------- #
def _checks(quant: QuantReport, f: Fundamentals | None, vol_forecast: float | None = None) -> list[Check]:
    ind, rk = quant.indicators, quant.risk
    out: list[Check] = []

    def add(component: str, label: str, passed: float, detail: str) -> None:
        out.append(Check(component=component, label=label, passed=passed, detail=detail))

    def n(value: float | None, digits: int = 1) -> str:
        return "—" if value is None else f"{value:.{digits}f}".replace(".", ",")

    if f is not None:
        if f.revenue_growth_pct is not None:
            add("comptes", "Chiffre d'affaires en croissance", float(f.revenue_growth_pct > 0), f"{f.revenue_growth_pct:+.1f} %".replace(".", ","))
        if f.net_margin_pct is not None:
            add("comptes", "Société bénéficiaire", float(f.net_margin_pct > 0), f"marge nette {n(f.net_margin_pct)} %")
        if f.roe_pct is not None:
            add("comptes", "Rentabilité des capitaux propres d'au moins 10 %", float(f.roe_pct >= 10), f"{n(f.roe_pct)} %")
        if f.net_debt is not None:
            light = f.net_debt <= 0 or (f.net_debt_to_ebitda is not None and f.net_debt_to_ebitda < 3)
            add("comptes", "Dette nette inférieure à 3 fois l'EBITDA", float(light),
                "trésorerie nette" if f.net_debt <= 0 else f"{n(f.net_debt_to_ebitda, 2)} fois")
        if f.fcf_margin_pct is not None:
            add("comptes", "Flux de trésorerie disponible positif", float(f.fcf_margin_pct > 0), f"{n(f.fcf_margin_pct)} % du chiffre d'affaires")
        if f.per is not None and f.per_median_history is not None:
            ratio = f.per / f.per_median_history
            add("valorisation", "PER au plus égal à sa médiane historique", 1.0 if ratio <= 1 else 0.5 if ratio <= 1.25 else 0.0,
                f"{n(f.per)} contre {n(f.per_median_history)}")
        elif f.per is not None:
            add("valorisation", "PER inférieur à 25", 1.0 if f.per < 25 else 0.5 if f.per < 35 else 0.0, n(f.per))
        if f.fcf_yield_pct is not None:
            add("valorisation", "Rendement du flux de trésorerie d'au moins 3 %", 1.0 if f.fcf_yield_pct >= 3 else 0.5 if f.fcf_yield_pct >= 1.5 else 0.0,
                f"{n(f.fcf_yield_pct, 2)} %")
        if f.payout_ratio_pct is not None:
            add("valorisation", "Dividende couvert par le bénéfice", float(f.payout_ratio_pct <= 100), f"{n(f.payout_ratio_pct, 0)} % distribués")

    add("tendance", "Cours au-dessus de sa moyenne 200 jours", float(ind.dist_sma200_pct > 0), f"{ind.dist_sma200_pct:+.1f} %".replace(".", ","))
    add("tendance", "Moyenne 50 jours au-dessus de la moyenne 200 jours", float(ind.sma50 > ind.sma200), f"tendance {ind.trend}")
    add("tendance", "Hors zone de surachat (RSI sous 70)", float(ind.rsi14 < 70), f"RSI {n(ind.rsi14)}")
    add("tendance", "Rendement positif sur 20 séances", float(ind.ret_20d_pct > 0), f"{ind.ret_20d_pct:+.1f} %".replace(".", ","))

    # La même volatilité que celle affichée sur la fiche et utilisée pour le niveau de risque.
    vol = vol_forecast if vol_forecast is not None else ind.vol_annual_pct
    add("risque", "Volatilité prévue sous 25 % par an", 1.0 if vol <= 25 else 0.5 if vol <= 40 else 0.0, f"{n(vol)} %")
    add("risque", "Cours à moins de 20 % de son plus haut", 1.0 if rk.current_drawdown_pct > -20 else 0.5 if rk.current_drawdown_pct > -35 else 0.0,
        f"{n(rk.current_drawdown_pct)} %")
    add("risque", "Pire mois sur vingt limité à 15 %", 1.0 if rk.var5_30d_pct > -15 else 0.5 if rk.var5_30d_pct > -25 else 0.0,
        f"{n(rk.var5_30d_pct)} % à 30 jours")
    add("risque", "Volatilité dans la moitié basse de son historique", float(rk.atr_pct_percentile <= 50), f"{rk.atr_pct_percentile:.0f}e centile")

    context = {item.key: item for item in quant.context}
    if "volatilite" in context:
        vix = context["volatilite"].last
        add("contexte", "Marché calme (VIX sous 20)", 1.0 if vix < 20 else 0.5 if vix < 30 else 0.0, f"VIX {n(vix)}")
    if "actions_us" in context:
        change = context["actions_us"].change_20d
        add("contexte", "Actions américaines stables ou en hausse sur 20 séances", 1.0 if change > 0 else 0.5 if change > -5 else 0.0,
            f"{change:+.1f} %".replace(".", ","))
    return out


def _category(score: int, risk_ratio: float, valuation_ratio: float | None, held: bool, vol: float) -> tuple[str, str]:
    if risk_ratio < 0.3 or vol > 60:
        return "Risque élevé", "la composante risque est faible ou la volatilité dépasse 60 % par an"
    if held:
        if score >= 50:
            return "Position à conserver", "le dossier reste cohérent avec les critères de la grille"
        return "Vente à étudier", "le dossier ne remplit plus la moitié des critères"
    if score >= 80:
        return "Opportunité intéressante", "le dossier remplit au moins 80 % des critères"
    if score >= 65:
        return "Achat à étudier", "le dossier remplit une nette majorité des critères"
    if valuation_ratio is not None and valuation_ratio < 0.5 and score >= 45:
        return "Attente d'un meilleur prix", "les comptes et la tendance tiennent, mais la valorisation est tendue"
    return "Surveillance", "le dossier est partagé : pas assez de critères remplis pour agir"


# --------------------------------------------------------------------------- #
# Scénarios d'entrée
# --------------------------------------------------------------------------- #
def entry_scenarios(
    quant: QuantReport, target: float, capital: float, risk_pct: float, max_position_pct: float,
    fee_per_order: float, spread_pct: float, fx_rate: float = 1.0, allow_fractions: bool = False,
) -> list[EntryScenario]:
    """Plusieurs points d'entrée possibles, chacun avec son stop à 2 ATR, plutôt qu'un prix unique."""
    price, atr, sma50 = quant.last_close, quant.indicators.atr14, quant.indicators.sma50
    candidates = [("Au cours actuel", price), ("Sur repli d'un ATR", price - atr)]
    if sma50 < price - 0.5 * atr:
        candidates.append(("Sur repli vers la moyenne 50 jours", sma50))
    out = []
    for label, entry in candidates:
        stop = entry - 2 * atr
        if stop <= 0 or target <= entry:
            continue
        size = size_position(capital, entry, stop, risk_pct, max_position_pct, fee_per_order, fx_rate, allow_fractions)
        spread_cost = size.quantity * entry * fx_rate * spread_pct / 100  # écart payé à l'achat puis à la vente
        gain = size.quantity * (target - entry) * fx_rate - 2 * fee_per_order - spread_cost
        out.append(
            EntryScenario(
                label=label,
                entry=round(entry, 6),
                stop=round(stop, 6),
                target=round(target, 6),
                reward_risk=round((target - entry) / (entry - stop), 2),
                neutral_hit_prob_pct=round((entry - stop) / (target - stop) * 100, 1),
                quantity=size.quantity,
                amount=size.amount_base,
                loss_at_stop=round(-(size.risk_base + spread_cost), 2) if size.quantity else 0.0,
                gain_at_target=round(gain, 2) if size.quantity else 0.0,
                warnings=size.warnings,
            )
        )
    return out


# --------------------------------------------------------------------------- #
# Fiche complète
# --------------------------------------------------------------------------- #
def build_card(
    quant: QuantReport,
    close: pd.Series,
    fundamentals: Fundamentals | None = None,
    name: str = "",
    held: bool = False,
    capital: float = 10_000.0,
    risk_pct: float = 1.0,
    max_position_pct: float = 20.0,
    fee_per_order: float = 0.0,
    spread_pct: float = 0.1,
    fx_rate: float = 1.0,
    weights: dict | None = None,
    long_close: pd.Series | None = None,
) -> AssetCard:
    """Assemble la fiche d'un actif à partir du rapport quantitatif et, si elles existent, des comptes."""
    kind = "société" if fundamentals is not None else "autre"
    weights = (weights or WEIGHTS)[kind]
    vol = round(ewma_volatility(close) * math.sqrt(bars_per_year(close)) * 100, 1)
    checks = _checks(quant, fundamentals, vol)

    points, maxima = {}, {}
    for component, weight in weights.items():
        own = [c for c in checks if c.component == component]
        if not own or weight == 0:
            continue
        maxima[component] = float(weight)
        points[component] = round(weight * sum(c.passed for c in own) / len(own), 1)
    total_max = sum(maxima.values())
    score = round(sum(points.values()) / total_max * 100) if total_max else 0

    # Les fourchettes gagnent à voir tout l'historique disponible (le reste de la fiche
    # travaille sur les dernières années).
    history = long_close if long_close is not None and len(long_close) >= len(close) else close
    ranges = price_ranges(history)
    regime = ranges[0].regime if ranges else ""
    regime_detail = {
        "calme": "volatilité sous sa médiane historique",
        "tendu": "volatilité au-dessus de sa médiane historique",
        "crise": "volatilité dans le dixième le plus élevé de son histoire",
    }.get(regime, "historique trop court pour le dire")
    risk_ratio = points.get("risque", 0.0) / maxima["risque"] if maxima.get("risque") else 0.0
    valuation_ratio = points["valorisation"] / maxima["valorisation"] if maxima.get("valorisation") else None
    category, reason = _category(score, risk_ratio, valuation_ratio, held, vol)
    level = quant.level("achat_atr_2x")
    crypto = quant.ticker.upper().endswith(("-USD", "-EUR")) or "/" in quant.ticker

    notes = [
        "La grille est une liste de contrôle, pas un signal validé : les critères de tendance n'ont pas battu "
        "le taux de base en validation glissante, et ceux de comptes, de valorisation et de contexte n'ont pas "
        "été testés (voir research/RAPPORT_VALIDATION.md).",
        "Les fourchettes à 80 % viennent des mouvements passés de l'actif, rapportés à sa volatilité du moment. "
        "Testées de 2010 à 2026 sur 254 actifs, elles ont contenu le cours 77 à 79 fois sur 100 ; il est passé sous "
        "la borne basse environ 1 fois sur 10. Un krach sans précédent sort de toute fourchette.",
    ]
    notes.append(
        "Les bornes sont calculées dividendes réinvestis : pour un actif qui verse un dividende élevé, le cours "
        "coté se situera un peu plus bas que la borne affichée, de l'ordre du dividende détaché d'ici l'échéance."
    )
    if any(r.floored for r in ranges):
        notes.append(
            "Actif extrêmement volatil : sur les horizons longs, la borne basse calculée dépassait une perte totale. "
            "Elle est ramenée à −99 % ; à cette échéance, la méthode sort de son domaine de validation."
        )
    if not all(r.calibrated for r in ranges):
        notes.append(
            "Historique court sur certains horizons : les bornes y reposent surtout sur une référence mesurée sur "
            "un large univers d'actifs, moins précise que le passé propre de l'actif."
        )
    if fundamentals is None:
        notes.append("Pas de comptes pour cet actif : la grille ne porte que sur la tendance, le risque et le contexte.")
    elif fundamentals.stale:
        notes.append("Les derniers comptes ont plus de 18 mois : les critères fondamentaux sont à relativiser.")
    if quant.backtest is not None and not quant.backtest.has_skill:
        notes.append(quant.backtest.conclusion)

    return AssetCard(
        ticker=quant.ticker,
        name=name or (fundamentals.name if fundamentals else quant.ticker),
        currency=quant.currency,
        as_of=quant.as_of,
        price=quant.last_close,
        kind=kind,
        score=score,
        component_scores=points,
        component_max=maxima,
        category=category,
        category_reason=reason,
        checks=checks,
        ranges=ranges,
        volatility_pct=vol,
        regime=regime,
        regime_detail=regime_detail,
        risk_level="faible" if vol <= 15 else "modéré" if vol <= 30 else "élevé",
        invalidation=level.price if level else None,
        scenarios=entry_scenarios(
            quant, find_range(ranges, "3 mois").high, capital, risk_pct, max_position_pct, fee_per_order,
            spread_pct, fx_rate, crypto
        ),
        notes=notes,
    )


def _fx_rate(currency: str, base: str) -> float | None:
    """Valeur d'une unité de la devise de cotation dans la devise du portefeuille (1 si identique ;
    Londres cote en pence, un centième de livre). None si la devise ou le taux est inconnu : un
    montant converti avec un taux supposé de 1 serait faux sans que rien ne le montre."""
    if not currency:
        return None
    if currency == base:
        return 1.0
    from data_provider import fetch_closed_ohlcv

    pair, scale = (f"GBP{base}=X", 0.01) if currency == "GBp" else (f"{currency}{base}=X", 1.0)
    if pair.startswith(base):
        return scale
    try:
        return float(fetch_closed_ohlcv(pair, years=1)[0]["Close"].iloc[-1]) * scale
    except Exception:
        return None


def scan(
    tickers: list[str], held: set[str] | None = None, capital: float = 10_000.0, settings=None
) -> tuple[list[AssetCard], dict[str, str]]:
    """Analyse une liste d'actifs et les classe par score. Les échecs sont renvoyés à part."""
    import fundamentals as fundamentals_module
    from agents import quant_agent
    from config import get_settings

    settings = settings or get_settings()
    held = {t.upper() for t in (held or set())}
    cards, errors = [], {}
    for ticker in dict.fromkeys(t.strip().upper() for t in tickers if t.strip()):
        try:
            quant, data = quant_agent.run(ticker, settings)
            try:
                accounts = fundamentals_module.fetch(ticker)
            except Exception:
                accounts = None  # fonds, crypto, ou comptes indisponibles
            from data_provider import fetch_closed_ohlcv, get_metadata

            try:  # historique long pour les fourchettes (depuis 2000 si l'actif existait)
                long_close = fetch_closed_ohlcv(ticker, start=datetime(2000, 1, 1))[0]["Close"]
                long_close = long_close.loc[: data.index[-1]]
            except Exception:
                long_close = None
            rate = _fx_rate(quant.currency, settings.base_currency)
            card = build_card(
                quant, data["Close"], accounts, name=get_metadata(ticker).get("name", ""), long_close=long_close,
                held=ticker in held, capital=capital, fx_rate=rate if rate is not None else 1.0,
                risk_pct=settings.risk_per_trade_pct, max_position_pct=settings.max_position_pct,
                spread_pct=settings.round_trip_cost_pct,  # coût complet de l'aller-retour, appliqué une fois au montant
            )
            if rate is None:  # pas de montant chiffré avec un taux de change inventé
                card.scenarios = []
                card.notes.append(f"Taux de change {quant.currency or 'inconnu'} / {settings.base_currency} indisponible : "
                                  "les scénarios d'entrée chiffrés ne sont pas calculés.")
            cards.append(card)
        except Exception as exc:
            errors[ticker] = str(exc)
    cards.sort(key=lambda card: -card.score)
    return cards, errors
