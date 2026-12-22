"""Contexte inter-marchés, calculé sur données réelles (aucun LLM).

Pour situer un actif dans son environnement, on mesure son lien avec quelques
repères : actions américaines, taux longs, volatilité implicite, dollar, or, bitcoin.

Deux corrélations sont calculées :
- la corrélation « normale », sur les 60 dernières séances communes ;
- la corrélation « en stress », sur les seules séances où le S&P 500 a perdu 1 %
  ou plus : c'est elle qui révèle les diversifications qui disparaissent quand
  tout baisse en même temps.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from pydantic import BaseModel

from data_provider import fetch_closed_ohlcv

log = logging.getLogger(__name__)

# (clé, libellé, symbole Yahoo, mode de variation quotidienne)
# "diff" pour un taux (on raisonne en points de taux), "pct" pour un prix.
REFERENCES = [
    ("actions_us", "S&P 500 (SPY)", "SPY", "pct"),
    ("taux_10a_us", "Taux américain à 10 ans (^TNX)", "^TNX", "diff"),
    ("volatilite", "Volatilité implicite (VIX)", "^VIX", "pct"),
    ("dollar", "Indice dollar (DXY)", "DX-Y.NYB", "pct"),
    ("or", "Or (contrat à terme)", "GC=F", "pct"),
    ("bitcoin", "Bitcoin", "BTC-USD", "pct"),
]
STRESS_THRESHOLD = -0.01  # séance de stress : S&P 500 à -1 % ou pire
STRESS_LOOKBACK_YEARS = 2
MIN_STRESS_DAYS = 10


class ContextItem(BaseModel):
    key: str
    label: str
    last: float
    change_20d: float  # en % pour un prix, en points pour un taux
    change_unit: str  # "%" ou "pt"
    corr_60d: float | None
    corr_stress: float | None
    n_stress: int


def _daily_change(close: pd.Series, mode: str) -> pd.Series:
    return close.diff() if mode == "diff" else close.pct_change()


def _corr(a: pd.Series, b: pd.Series) -> float | None:
    joined = pd.concat([a, b], axis=1, join="inner").dropna()
    if len(joined) < MIN_STRESS_DAYS or joined.iloc[:, 0].std() == 0 or joined.iloc[:, 1].std() == 0:
        return None
    value = float(joined.iloc[:, 0].corr(joined.iloc[:, 1]))
    return round(value, 2) if np.isfinite(value) else None


def build_context(ticker: str, asset_close: pd.Series) -> list[ContextItem]:
    """Mesure le lien entre l'actif et chaque repère. Un repère indisponible est ignoré."""
    series: dict[str, tuple[str, str, pd.Series]] = {}
    for key, label, symbol, mode in REFERENCES:
        try:
            # Séances closes uniquement : un repère en cours de séance n'est pas
            # comparable au dernier cours de clôture de l'actif analysé.
            df, _ = fetch_closed_ohlcv(symbol, years=STRESS_LOOKBACK_YEARS)
            series[key] = (label, mode, df["Close"])
        except Exception as exc:  # un repère en panne ne doit pas arrêter l'analyse
            log.warning("repère %s indisponible : %s", symbol, exc)

    # Séances de stress, définies par le S&P 500.
    stress_days = pd.DatetimeIndex([])
    if "actions_us" in series:
        spy_ret = series["actions_us"][2].pct_change()
        stress_days = spy_ret.index[spy_ret <= STRESS_THRESHOLD]

    items: list[ContextItem] = []
    for key, label, symbol, mode in REFERENCES:
        if key not in series:
            continue
        _, _, close = series[key]
        if len(close) < 30:
            continue
        if mode == "diff":
            change_20d, unit = float(close.iloc[-1] - close.iloc[-21]), "pt"
        else:
            change_20d, unit = float(close.iloc[-1] / close.iloc[-21] - 1) * 100, "%"

        # Variations calculées sur les seules dates communes : une crypto cote le
        # week-end, pas une action ; sans cet alignement, le lundi comparerait
        # trois jours d'un côté à un seul de l'autre.
        same_asset = symbol.upper() == ticker.upper()
        joined = pd.concat([asset_close, close], axis=1, join="inner").dropna()
        asset_ret = joined.iloc[:, 0].pct_change()
        ref_change = _daily_change(joined.iloc[:, 1], mode)
        recent = joined.index[-60:]
        stress_common = joined.index.intersection(stress_days)
        items.append(
            ContextItem(
                key=key,
                label=label,
                last=round(float(close.iloc[-1]), 4),
                change_20d=round(change_20d, 2),
                change_unit=unit,
                corr_60d=None if same_asset else _corr(asset_ret.loc[recent], ref_change.loc[recent]),
                corr_stress=None
                if same_asset
                else _corr(asset_ret.loc[stress_common], ref_change.loc[stress_common]),
                n_stress=len(stress_common),
            )
        )
    return items
