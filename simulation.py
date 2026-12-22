"""Simulation du résultat d'un achat ou d'une vente.

Ce n'est PAS une prévision : on rejoue les trajectoires réelles qui ont suivi les
configurations passées les plus proches de celle d'aujourd'hui, et on regarde ce
qu'aurait donné la position sur chacune. Le graphique montre donc un éventail de
résultats déjà observés, pas une projection.

Sont pris en compte : le seuil d'invalidation (utilisé comme stop), les coûts
d'aller-retour, l'effet de levier, son coût de financement et la liquidation si
la perte atteint la mise.

Limite connue : en cas d'ouverture en gap sous le stop, la sortie réelle se ferait
à un cours pire que le stop. La simulation suppose une sortie au stop.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel

from agents.quant_agent import Paths

PERCENTILES = (10, 25, 50, 75, 90)


class SimulationResult(BaseModel):
    direction: str  # "achat" ou "vente"
    amount: float  # mise engagée
    leverage: float
    n_paths: int
    days: list[int]
    p10: list[float]  # résultat en devise, jour par jour
    p25: list[float]
    p50: list[float]
    p75: list[float]
    p90: list[float]
    final: list[float]  # résultat de chaque trajectoire au dernier jour
    prob_gain_pct: float
    median_final: float
    mean_final: float
    worst_final: float
    best_final: float
    stop_distance_pct: float | None
    stopped_pct: float | None  # part des trajectoires qui ont touché l'invalidation
    liquidated_pct: float  # part des trajectoires où la perte a atteint la mise
    cost_total: float  # coût d'aller-retour appliqué à chaque trajectoire


def simulate(
    paths: Paths,
    amount: float,
    direction: str = "achat",
    stop_distance_pct: float | None = None,
    leverage: float = 1.0,
    round_trip_cost_pct: float = 0.2,
    financing_rate_pct: float = 6.0,
) -> SimulationResult:
    """Rejoue une position sur les trajectoires historiques.

    Args:
        paths: trajectoires fournies par l'agent quant (variations en %).
        amount: mise en devise.
        direction: "achat" (on gagne si le cours monte) ou "vente" (on gagne s'il
            baisse : vente à découvert, ou perte évitée en allégeant une position).
        stop_distance_pct: distance de l'invalidation en % du cours d'entrée ;
            None pour ne pas appliquer de stop.
        leverage: 1 = sans levier.
        round_trip_cost_pct: frais + écart + glissement, en % du montant exposé.
        financing_rate_pct: coût annuel de la part empruntée (levier > 1).
    """
    if direction not in ("achat", "vente"):
        raise ValueError("direction doit valoir « achat » ou « vente »")
    close = np.asarray(paths.close, dtype=float)
    # Excursion défavorable : le plus bas pour un achat, le plus haut pour une vente.
    adverse = np.asarray(paths.low if direction == "achat" else paths.high, dtype=float)
    sign = 1.0 if direction == "achat" else -1.0
    n_paths, n_days = close.shape
    days = np.arange(n_days)

    exposure = amount * leverage
    cost = exposure * round_trip_cost_pct / 100
    daily_financing = amount * max(leverage - 1.0, 0.0) * financing_rate_pct / 100 / 365

    pnl = np.zeros_like(close)
    stopped = np.zeros(n_paths, dtype=bool)
    liquidated = np.zeros(n_paths, dtype=bool)
    for i in range(n_paths):
        result = exposure * sign * close[i] / 100 - daily_financing * days
        result[1:] -= cost
        # Perte latente la plus forte atteinte en cours de route (valeur positive).
        drawdown = -sign * adverse[i]

        exit_day, exit_value = None, None
        if stop_distance_pct is not None:
            hits = np.nonzero(drawdown >= stop_distance_pct)[0]
            if len(hits):
                exit_day = int(hits[0])
                exit_value = -exposure * stop_distance_pct / 100
                stopped[i] = True
        # Liquidation : la perte latente atteint la mise (possible seulement avec levier).
        wiped = np.nonzero(exposure * drawdown / 100 >= amount)[0]
        # Le même jour, le stop est franchi avant le niveau de liquidation, plus éloigné.
        if len(wiped) and (exit_day is None or int(wiped[0]) < exit_day):
            exit_day, exit_value = int(wiped[0]), -amount
            liquidated[i], stopped[i] = True, False

        if exit_day is not None:
            frozen = exit_value - cost - daily_financing * exit_day
            result[exit_day:] = max(frozen, -amount)
        pnl[i] = np.maximum(result, -amount)

    bands = {p: np.percentile(pnl, p, axis=0) for p in PERCENTILES}
    final = pnl[:, -1]
    return SimulationResult(
        direction=direction,
        amount=amount,
        leverage=leverage,
        n_paths=n_paths,
        days=days.tolist(),
        p10=np.round(bands[10], 2).tolist(),
        p25=np.round(bands[25], 2).tolist(),
        p50=np.round(bands[50], 2).tolist(),
        p75=np.round(bands[75], 2).tolist(),
        p90=np.round(bands[90], 2).tolist(),
        final=np.round(final, 2).tolist(),
        prob_gain_pct=round(float((final > 0).mean()) * 100, 1),
        median_final=round(float(np.median(final)), 2),
        mean_final=round(float(final.mean()), 2),
        worst_final=round(float(final.min()), 2),
        best_final=round(float(final.max()), 2),
        stop_distance_pct=stop_distance_pct,
        stopped_pct=round(float(stopped.mean()) * 100, 1) if stop_distance_pct is not None else None,
        liquidated_pct=round(float(liquidated.mean()) * 100, 1),
        cost_total=round(cost, 2),
    )
