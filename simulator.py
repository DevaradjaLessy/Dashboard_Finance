"""Simulateur d'investissement à long terme.

Trois outils, du plus simple au plus prudent :

1. `project` : projection à rendement HYPOTHÉTIQUE constant (intérêts composés,
   versements mensuels, frais, fiscalité). C'est une calculatrice, pas une prévision :
   le rendement est une hypothèse que vous choisissez.
2. `compare_strategies` : versement unique, versements réguliers, entrée progressive,
   achat sur correction, rejoués sur l'historique réel d'un actif, pour toutes les
   périodes passées possibles et pas seulement la dernière.
3. `monte_carlo` : milliers de trajectoires obtenues en remélangeant par blocs les
   rendements mensuels réels de l'actif. Montre un éventail, pas un avenir.

Aucun de ces calculs ne suppose que les rendements passés se reproduiront : ils
décrivent ce qui se serait passé, ou ce qui se passerait SI l'hypothèse était vraie.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel

STRATEGIES = {
    "unique": "Versement unique",
    "mensuel": "Versements mensuels",
    "hebdomadaire": "Versements hebdomadaires",
    "progressif": "Moitié au départ, moitié étalée",
    "correction": "Achat sur correction",
}
DIP_THRESHOLD = 0.10  # « correction » : cours au moins 10 % sous son plus haut d'un an


# --------------------------------------------------------------------------- #
# 1. Projection à rendement hypothétique
# --------------------------------------------------------------------------- #
class ProjectionYear(BaseModel):
    year: int
    contributed: float  # versements cumulés
    capital: float  # valeur du placement
    gains: float  # capital - versements
    net_if_sold: float  # ce qu'il resterait après impôt sur les gains
    dividends_paid: float  # dividendes encaissés (si non réinvestis), nets d'impôt, cumulés


def project(
    initial: float,
    monthly: float,
    years: int,
    annual_return_pct: float,
    annual_fee_pct: float = 0.0,
    entry_fee_pct: float = 0.0,
    tax_pct: float = 0.0,
    dividend_yield_pct: float = 0.0,
    reinvest_dividends: bool = True,
) -> list[ProjectionYear]:
    """Projection mensuelle avec intérêts composés.

    Args:
        annual_return_pct: rendement annuel total HYPOTHÉTIQUE, dividendes inclus, avant frais.
        annual_fee_pct: frais annuels du support (TER d'un ETF, frais de gestion).
        entry_fee_pct: frais prélevés sur chaque versement.
        tax_pct: impôt sur les gains à la sortie, et sur les dividendes encaissés.
        dividend_yield_pct: part du rendement versée en dividendes.
        reinvest_dividends: si faux, les dividendes sortent du placement (après impôt).
    """
    if years < 1:
        raise ValueError("la durée doit être d'au moins un an")
    growth = (1 + annual_return_pct / 100) ** (1 / 12) - 1
    fee = annual_fee_pct / 100 / 12
    payout = 0.0 if reinvest_dividends else dividend_yield_pct / 100 / 12
    capital = initial * (1 - entry_fee_pct / 100)
    contributed = initial
    dividends_paid = 0.0
    rows: list[ProjectionYear] = []
    for month in range(1, years * 12 + 1):
        capital += monthly * (1 - entry_fee_pct / 100)
        contributed += monthly
        capital *= 1 + growth - fee
        if payout:
            dividend = capital * payout
            capital -= dividend
            dividends_paid += dividend * (1 - tax_pct / 100)
        if month % 12 == 0:
            gains = capital - contributed
            rows.append(
                ProjectionYear(
                    year=month // 12,
                    contributed=round(contributed, 2),
                    capital=round(capital, 2),
                    gains=round(gains, 2),
                    net_if_sold=round(capital - max(gains, 0.0) * tax_pct / 100, 2),
                    dividends_paid=round(dividends_paid, 2),
                )
            )
    return rows


# --------------------------------------------------------------------------- #
# 2. Stratégies d'entrée rejouées sur l'historique
# --------------------------------------------------------------------------- #
class StrategyResult(BaseModel):
    key: str
    label: str
    invested: float  # argent réellement converti en titres
    cash_left: float  # argent resté en attente (compté à sa valeur, sans intérêt)
    final_value: float
    gain_pct: float  # sur la somme totale prévue
    orders: int
    fees: float
    avg_price: float | None


class RollingResult(BaseModel):
    key: str
    label: str
    n_windows: int
    median_gain_pct: float
    worst_gain_pct: float
    best_gain_pct: float
    beat_lump_sum_pct: float | None  # part des périodes où la stratégie a fait mieux qu'un versement unique


def _anchors(dates: pd.DatetimeIndex, step) -> pd.DatetimeIndex:
    """Dates de versement : la première séance, puis une séance tous les `step` (un mois, une semaine).

    Les échéances se comptent à partir du début de la période, et non au changement de
    mois civil : une période de douze mois donne exactement douze versements mensuels,
    quel que soit le jour où elle commence.
    """
    found, k = [], 0
    while True:
        # Échéance comptée depuis l'origine (et non de proche en proche) : sinon un mois
        # court comme février décalerait toutes les suivantes et en ajouterait une.
        when = dates[0] + step * k
        if when > dates[-1]:
            break
        found.append(dates[int(dates.searchsorted(when))])
        k += 1
    return pd.DatetimeIndex(sorted(set(found)))


def _schedule(key: str, dates: pd.DatetimeIndex, total: float) -> pd.Series:
    """Montant à investir à chaque séance, selon la stratégie (hors « correction »)."""
    plan = pd.Series(0.0, index=dates)
    month_starts = _anchors(dates, pd.DateOffset(months=1))
    week_starts = _anchors(dates, pd.Timedelta(days=7))
    if key == "unique":
        plan.iloc[0] = total
    elif key == "mensuel":
        plan.loc[month_starts] = total / len(month_starts)
    elif key == "hebdomadaire":
        plan.loc[week_starts] = total / len(week_starts)
    elif key == "progressif":
        plan.iloc[0] = total / 2
        rest = month_starts[1:] if len(month_starts) > 1 else month_starts
        plan.loc[rest] += total / 2 / len(rest)
    else:
        raise ValueError(f"stratégie inconnue : {key}")
    return plan


def run_strategy(
    key: str, prices: pd.Series, total: float, fee_per_order: float = 0.0, trailing_high: pd.Series | None = None
) -> StrategyResult:
    """Rejoue une stratégie sur une période de cours (clôtures ajustées)."""
    dates = prices.index
    shares = cash = fees = invested = 0.0
    orders = 0
    if key == "correction":
        # Le budget arrive chaque mois ; il n'est investi que si le cours est en correction.
        budget = _schedule("mensuel", dates, total)
        high = trailing_high.reindex(dates) if trailing_high is not None else prices.cummax()
        for day in dates:
            cash += budget[day]
            if cash > fee_per_order and prices[day] <= high[day] * (1 - DIP_THRESHOLD):
                shares += (cash - fee_per_order) / prices[day]
                invested += cash - fee_per_order
                fees += fee_per_order
                orders += 1
                cash = 0.0
    else:
        plan = _schedule(key, dates, total)
        for day, amount in plan[plan > 0].items():
            if amount <= fee_per_order:
                cash += amount
                continue
            shares += (amount - fee_per_order) / prices[day]
            invested += amount - fee_per_order
            fees += fee_per_order
            orders += 1
    final = shares * float(prices.iloc[-1]) + cash
    return StrategyResult(
        key=key,
        label=STRATEGIES[key],
        invested=round(invested, 2),
        cash_left=round(cash, 2),
        final_value=round(final, 2),
        gain_pct=round((final / total - 1) * 100, 2),
        orders=orders,
        fees=round(fees, 2),
        avg_price=round(invested / shares, 4) if shares else None,
    )


def compare_strategies(
    prices: pd.Series, total: float, months: int, fee_per_order: float = 0.0
) -> tuple[list[StrategyResult], list[RollingResult]]:
    """Compare les stratégies sur la dernière période, puis sur toutes les périodes passées.

    Returns:
        (résultats sur les `months` derniers mois, statistiques sur toutes les
        périodes de même durée débutant chaque mois de l'historique).
    """
    prices = prices.dropna()
    if months < 3:
        raise ValueError("la période doit couvrir au moins trois mois")
    high = prices.rolling(252, min_periods=1).max()
    end = prices.index[-1]
    # Fenêtres [début, fin[ : la borne de fin est exclue, sinon le premier jour du mois
    # suivant ajouterait un versement de trop.
    last_window = prices.loc[prices.index > end - pd.DateOffset(months=months)]
    if len(last_window) < months * 15:
        raise ValueError("historique trop court pour cette durée")
    latest = [run_strategy(key, last_window, total, fee_per_order, high) for key in STRATEGIES]

    month_starts = prices.index[np.r_[True, prices.index.month[1:] != prices.index.month[:-1]]]
    gains: dict[str, list[float]] = {key: [] for key in STRATEGIES}
    for start in month_starts:
        stop = start + pd.DateOffset(months=months)
        if stop > end:
            break
        window = prices.loc[(prices.index >= start) & (prices.index < stop)]
        for key in STRATEGIES:
            gains[key].append(run_strategy(key, window, total, fee_per_order, high).gain_pct)

    rolling: list[RollingResult] = []
    reference = np.array(gains["unique"])
    for key, values in gains.items():
        if not values:
            continue
        array = np.array(values)
        rolling.append(
            RollingResult(
                key=key,
                label=STRATEGIES[key],
                n_windows=len(array),
                median_gain_pct=round(float(np.median(array)), 2),
                worst_gain_pct=round(float(array.min()), 2),
                best_gain_pct=round(float(array.max()), 2),
                beat_lump_sum_pct=None if key == "unique" else round(float((array > reference).mean()) * 100, 1),
            )
        )
    return latest, rolling


# --------------------------------------------------------------------------- #
# 3. Monte-Carlo par remélange de blocs
# --------------------------------------------------------------------------- #
class MonteCarloResult(BaseModel):
    years: list[int]
    contributed: list[float]
    p10: list[float]
    p25: list[float]
    p50: list[float]
    p75: list[float]
    p90: list[float]
    prob_loss_pct: float  # part des trajectoires finissant sous les versements cumulés
    n_paths: int
    n_months_history: int
    warning: str = ""  # historique trop court pour l'horizon simulé


def monthly_returns(prices: pd.Series) -> pd.Series:
    """Rendements mensuels d'une série de clôtures ajustées (mois complets uniquement)."""
    monthly = prices.dropna().groupby([prices.index.year, prices.index.month]).last()
    return monthly.pct_change().dropna().iloc[:-1]  # le mois en cours, incomplet, est exclu


def monte_carlo(
    history: pd.Series,
    initial: float,
    monthly: float,
    years: int,
    annual_fee_pct: float = 0.0,
    n_paths: int = 2000,
    block_months: int = 12,
    seed: int = 0,
) -> MonteCarloResult:
    """Éventail de trajectoires par remélange de blocs de rendements mensuels réels.

    Les blocs (12 mois par défaut) conservent les enchaînements de bons et de mauvais
    mois, donc les krachs tels qu'ils se sont produits. Limite : le futur peut être
    pire que tout l'historique disponible, surtout si celui-ci est court.
    """
    values = history.to_numpy(dtype=float)
    if len(values) < 36:
        raise ValueError("il faut au moins trois ans d'historique mensuel")
    rng = np.random.default_rng(seed)
    n_months = years * 12
    block = min(block_months, len(values))
    n_blocks = -(-n_months // block)
    # Blocs circulaires : un bloc peut commencer n'importe quel mois et reboucler sur le
    # début, pour que chaque mois de l'historique ait le même poids dans les tirages.
    starts = rng.integers(0, len(values), size=(n_paths, n_blocks))
    sampled = np.concatenate(
        [values[(starts + offset) % len(values)][..., None] for offset in range(block)], axis=2
    )
    sampled = sampled.reshape(n_paths, n_blocks * block)[:, :n_months] - annual_fee_pct / 100 / 12

    capital = np.full(n_paths, float(initial))
    yearly = []
    for month in range(n_months):
        capital = (capital + monthly) * (1 + sampled[:, month])
        if (month + 1) % 12 == 0:
            yearly.append(capital.copy())
    table = np.array(yearly)
    contributed = [initial + monthly * 12 * (y + 1) for y in range(years)]
    percentiles = {p: np.percentile(table, p, axis=1) for p in (10, 25, 50, 75, 90)}
    warning = ""
    if len(values) < n_months:
        warning = (
            f"L'historique ({len(values) // 12} ans) est plus court que l'horizon simulé ({years} ans) : "
            "les mêmes années sont rejouées plusieurs fois. Si cette période a été favorable, l'éventail "
            "est trop optimiste et sous-estime le risque de perte."
        )
    return MonteCarloResult(
        warning=warning,
        years=list(range(1, years + 1)),
        contributed=[round(c, 2) for c in contributed],
        p10=np.round(percentiles[10], 2).tolist(),
        p25=np.round(percentiles[25], 2).tolist(),
        p50=np.round(percentiles[50], 2).tolist(),
        p75=np.round(percentiles[75], 2).tolist(),
        p90=np.round(percentiles[90], 2).tolist(),
        prob_loss_pct=round(float((table[-1] < contributed[-1]).mean()) * 100, 1),
        n_paths=n_paths,
        n_months_history=len(values),
    )
