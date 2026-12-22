"""Comparaison d'ETF (ou de n'importe quels actifs) à partir de leurs cours.

Ce que les cours permettent de mesurer : performance, volatilité, pire baisse, écart
de performance entre deux fonds suivant le même indice, et doublons probables.

Ce qu'ils ne disent PAS, et qu'aucune source gratuite ne fournit de façon fiable :
frais annuels (TER), mode de réplication, domiciliation, encours, composition.
Ces champs se saisissent à la main dans la fiche de l'actif (page Portefeuille),
d'après le document d'informations clés de l'émetteur.

Toutes les comparaisons sont faites dans la devise du portefeuille : comparer un ETF
coté en dollars à un autre coté en euros sans conversion n'aurait pas de sens.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from pydantic import BaseModel

from portfolio import MarketData, to_base

DUPLICATE_CORRELATION = 0.95


class EtfLine(BaseModel):
    ticker: str
    name: str
    currency: str
    asset_class: str
    history_years: float
    last_date: str
    perf_1y_pct: float | None
    perf_3y_annual_pct: float | None
    perf_5y_annual_pct: float | None
    volatility_pct: float | None
    max_drawdown_pct: float | None
    ter_pct: float | None  # saisi à la main
    fee_cost_10y: float | None  # frais cumulés sur 10 ans pour 10 000 investis, à rendement nul
    # Face au premier actif de la liste, sur la période commune :
    tracking_difference_pct: float | None  # écart de performance annualisé
    tracking_error_pct: float | None  # dispersion annualisée de l'écart quotidien


class Comparison(BaseModel):
    reference: str
    common_start: str | None
    common_years: float
    lines: list[EtfLine]
    duplicates: list[tuple[str, str, float]]
    notes: list[str]


def _annualized(series: pd.Series, years: float) -> float | None:
    start = series.index[-1] - pd.Timedelta(days=int(365.25 * years))
    if series.index[0] > start + pd.Timedelta(days=10):
        return None  # historique plus court que la période demandée
    window = series.loc[start:]
    total = float(window.iloc[-1] / window.iloc[0])
    return round((total ** (1 / years) - 1) * 100, 2)


def compare(tickers: list[str], market: MarketData, assets: dict[str, dict] | None = None) -> Comparison:
    """Compare des actifs dans la devise du portefeuille. Le premier sert de référence."""
    assets = assets or {}
    notes: list[str] = []
    series: dict[str, pd.Series] = {}
    for ticker in tickers:
        adjusted = market.adjusted.get(ticker)
        currency = market.meta.get(ticker, {}).get("currency") or market.base
        if adjusted is None or len(adjusted) < 30:
            notes.append(f"{ticker} : cours indisponibles, actif ignoré.")
            continue
        try:
            series[ticker] = to_base(adjusted, currency, market)
        except KeyError:
            notes.append(f"{ticker} : taux de change {currency}/{market.base} indisponible, actif ignoré.")
    if not series:
        return Comparison(reference="", common_start=None, common_years=0.0, lines=[], duplicates=[], notes=notes)

    reference = next(t for t in tickers if t in series)
    common = pd.DataFrame(series).dropna()
    common_years = (common.index[-1] - common.index[0]).days / 365.25 if len(common) > 1 else 0.0
    reference_total = float(common[reference].iloc[-1] / common[reference].iloc[0]) if len(common) > 1 else 1.0

    lines: list[EtfLine] = []
    for ticker, prices in series.items():
        meta = market.meta.get(ticker, {})
        years = (prices.index[-1] - prices.index[0]).days / 365.25
        # Volatilité et pire baisse mesurées sur la période COMMUNE : sinon un fonds
        # plus ancien paraîtrait plus risqué simplement parce qu'il a connu plus de crises.
        shared = common[ticker] if len(common) > 20 else prices
        returns = shared.pct_change().dropna()
        shared_years = max((shared.index[-1] - shared.index[0]).days / 365.25, 1e-9)
        per_year = len(returns) / shared_years
        drawdown = shared / shared.cummax() - 1
        ter = assets.get(ticker, {}).get("ter_pct")

        difference = error = None
        if ticker != reference and len(common) > 60 and common_years > 0.25:
            total = float(common[ticker].iloc[-1] / common[ticker].iloc[0])
            difference = round((total ** (1 / common_years) - reference_total ** (1 / common_years)) * 100, 2)
            # Écart mesuré sur des rendements MENSUELS : deux places de cotation n'ont ni
            # les mêmes horaires ni les mêmes jours fériés, et un écart quotidien ou
            # hebdomadaire serait gonflé par ce simple décalage.
            monthly = common[[ticker, reference]].resample("ME").last().pct_change().dropna()
            gap = monthly[ticker] - monthly[reference]
            error = round(float(gap.std(ddof=1)) * math.sqrt(12) * 100, 2) if len(gap) >= 12 else None

        lines.append(
            EtfLine(
                ticker=ticker,
                name=assets.get(ticker, {}).get("name") or meta.get("name") or ticker,
                currency=meta.get("currency") or market.base,
                asset_class=meta.get("instrument_type") or "",
                history_years=round(years, 1),
                last_date=prices.index[-1].strftime("%Y-%m-%d"),
                perf_1y_pct=_annualized(prices, 1),
                perf_3y_annual_pct=_annualized(prices, 3),
                perf_5y_annual_pct=_annualized(prices, 5),
                volatility_pct=round(float(returns.std(ddof=1)) * math.sqrt(per_year) * 100, 1) if len(returns) > 20 else None,
                max_drawdown_pct=round(float(drawdown.min()) * 100, 1),
                ter_pct=ter,
                fee_cost_10y=round(10_000 * (1 - (1 - ter / 100) ** 10), 0) if ter is not None else None,
                tracking_difference_pct=difference,
                tracking_error_pct=error,
            )
        )

    # Doublons probables : rendements mensuels presque identiques (mensuels pour la
    # même raison que ci-dessus).
    duplicates: list[tuple[str, str, float]] = []
    monthly_returns = common.resample("ME").last().pct_change().dropna()
    if len(monthly_returns) >= 12:
        correlation = monthly_returns.corr()
        for i, a in enumerate(correlation.columns):
            for b in correlation.columns[i + 1:]:
                if correlation.loc[a, b] >= DUPLICATE_CORRELATION:
                    duplicates.append((a, b, round(float(correlation.loc[a, b]), 3)))
    if common_years < 1 and len(series) > 1:
        notes.append(
            f"Période commune de {common_years:.1f} an seulement : écarts de performance peu significatifs."
        )
    notes.append(
        "Doublons estimés par la corrélation des rendements, pas par la composition des fonds : "
        "une action détenue aussi dans un ETF n'est pas détectée."
    )
    return Comparison(
        reference=reference,
        common_start=common.index[0].strftime("%Y-%m-%d") if len(common) else None,
        common_years=round(common_years, 1),
        lines=lines,
        duplicates=duplicates,
        notes=notes,
    )


def normalized(tickers: list[str], market: MarketData) -> pd.DataFrame:
    """Cours en devise de base, ramenés à 100 au début de la période commune (pour le graphique)."""
    series = {}
    for ticker in tickers:
        adjusted = market.adjusted.get(ticker)
        currency = market.meta.get(ticker, {}).get("currency") or market.base
        if adjusted is not None and len(adjusted) >= 30:
            try:
                series[ticker] = to_base(adjusted, currency, market)
            except KeyError:
                continue
    frame = pd.DataFrame(series).dropna()
    return frame / frame.iloc[0] * 100 if len(frame) else frame
