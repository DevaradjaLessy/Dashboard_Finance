"""Test glissant : la méthode a-t-elle un pouvoir prédictif sur CET actif ?

Avant de croire une probabilité de hausse, on vérifie ce que la même méthode aurait
donné dans le passé. Pour une série de dates passées, on refait exactement le calcul
de l'agent quant en n'utilisant que ce qui était connu ce jour-là, puis on compare la
probabilité annoncée à ce qui s'est réellement produit.

L'étalon est volontairement modeste : le « taux de base », c'est-à-dire annoncer
chaque fois la fréquence de hausse historique de l'actif, sans rien analyser. Si la
méthode ne fait pas mieux que cet étalon, ses probabilités n'apportent rien.

Mesure : le score de Brier, erreur quadratique moyenne entre la probabilité annoncée
et le résultat (0 ou 1). Plus il est bas, mieux c'est.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from agents.quant_agent import (
    FEATURES, HORIZONS, BacktestSummary, HorizonBacktest, forward_positions, select_analogs,
)
from config import Settings

STEP_DAYS = 7  # une date de test par semaine
MAX_DATES = 300
MIN_CANDIDATES = 120  # même exigence que l'analyse du jour
MIN_DATES = 30  # en dessous, le test ne dit rien
T_THRESHOLD = 1.645  # seuil unilatéral à 5 %


def walk_forward(data: pd.DataFrame, settings: Settings) -> list[dict]:
    """Rejoue la méthode à des dates passées, sans jamais utiliser le futur.

    Args:
        data: cours enrichis des indicateurs (sortie de `compute_indicators`).

    Returns:
        Une ligne par date testée : probabilité annoncée (`p7`, `p30`), taux de
        base connu ce jour-là (`base7`, `base30`) et issue réelle (`y7`, `y30`).
    """
    index = data.index
    features = data[FEATURES].to_numpy(dtype=float)
    close = data["Close"].to_numpy(dtype=float)
    position = {h: forward_positions(index, h) for h in HORIZONS}
    forward = {
        h: np.where(position[h] >= 0, close[np.maximum(position[h], 0)] / close - 1.0, np.nan)
        for h in HORIZONS
    }
    longest = max(HORIZONS)
    usable = ~np.isnan(features).any(axis=1)
    for h in HORIZONS:
        usable &= position[h] >= 0

    # Dates de test : en remontant depuis la plus récente dont on connaît la suite.
    test_positions: list[int] = []
    last_date = None
    for i in range(len(index) - 1, -1, -1):
        if not usable[i] or (last_date is not None and (last_date - index[i]).days < STEP_DAYS):
            continue
        test_positions.append(i)
        last_date = index[i]
        if len(test_positions) >= MAX_DATES:
            break

    records: list[dict] = []
    for t in reversed(test_positions):
        # Ce qui était connu le jour t : les séances antérieures dont la suite à
        # 30 jours était déjà écoulée. Rien d'autre.
        known = np.nonzero(usable[:t] & (position[longest][:t] <= t))[0]
        if len(known) < MIN_CANDIDATES:
            continue
        sample = features[known]
        mean = sample.mean(axis=0)
        std = sample.std(axis=0, ddof=1)
        std[std == 0] = 1.0
        distance = np.sqrt((((sample - mean) / std - (features[t] - mean) / std) ** 2).sum(axis=1))
        analogs = select_analogs(
            pd.Series(distance, index=index[known]).sort_values(),
            settings.n_analogs, settings.analog_pool_quantile, settings.analog_min_gap_days,
        )
        if len(analogs) < 5:
            continue
        analog_positions = index.get_indexer(analogs)
        record: dict = {"date": index[t]}
        for h in HORIZONS:
            record[f"p{h}"] = float((forward[h][analog_positions] > 0).mean())
            record[f"base{h}"] = float((forward[h][known] > 0).mean())
            record[f"y{h}"] = float(forward[h][t] > 0)
        records.append(record)
    return records


def summarize(records: list[dict]) -> BacktestSummary | None:
    """Compare la méthode au taux de base. None si trop peu de dates ont pu être testées."""
    if len(records) < MIN_DATES:
        return None
    frame = pd.DataFrame(records)
    horizons: list[HorizonBacktest] = []
    for h in HORIZONS:
        p, base, y = frame[f"p{h}"], frame[f"base{h}"], frame[f"y{h}"]
        error_model = (p - y) ** 2
        error_base = (base - y) ** 2
        gain = error_base - error_model  # positif quand la méthode fait mieux
        # Des fenêtres de 30 jours testées chaque semaine se chevauchent : on réduit
        # d'autant le nombre d'observations réellement indépendantes.
        n_effective = len(frame) * min(1.0, STEP_DAYS / h)
        spread = float(gain.std(ddof=1))
        t_stat = float(gain.mean()) / (spread / math.sqrt(n_effective)) if spread > 0 else 0.0
        brier_base = float(error_base.mean())
        # Poids à donner à la méthode entre 0 (ne garder que le taux de base) et 1
        # (la croire entièrement) : celui qui aurait minimisé l'erreur sur ces dates.
        deviation = p - base
        denominator = float((deviation**2).sum())
        weight = float((deviation * (y - base)).sum()) / denominator if denominator > 0 else 0.0
        horizons.append(
            HorizonBacktest(
                days=h,
                n_dates=len(frame),
                brier_model=round(float(error_model.mean()), 4),
                brier_base=round(brier_base, 4),
                skill_pct=round((1 - float(error_model.mean()) / brier_base) * 100, 1) if brier_base > 0 else 0.0,
                significant=bool(t_stat > T_THRESHOLD and n_effective >= 20),
                # Sans gain significatif, aucun crédit : un poids ajusté sur du bruit
                # donnerait une fausse impression de précision.
                blend_weight=round(min(1.0, max(0.0, weight)), 2) if t_stat > T_THRESHOLD and n_effective >= 20 else 0.0,
                accuracy_pct=round(float(((p > 0.5) == (y > 0.5)).mean()) * 100, 1),
                base_accuracy_pct=round(float(((base > 0.5) == (y > 0.5)).mean()) * 100, 1),
            )
        )

    winners = [h for h in horizons if h.significant]
    start, end = frame["date"].iloc[0], frame["date"].iloc[-1]
    if winners:
        days = " et ".join(f"{h.days} jours" for h in winners)
        conclusion = (
            f"Sur {len(frame)} dates passées, la méthode a fait nettement mieux que le simple "
            f"taux de base à {days}."
        )
    else:
        conclusion = (
            f"Sur {len(frame)} dates passées, la méthode n'a pas fait mieux que le simple taux de "
            "base de cet actif : ses probabilités n'ont pas de pouvoir prédictif démontré ici."
        )
    return BacktestSummary(
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        n_dates=len(frame),
        horizons=horizons,
        has_skill=bool(winners),
        conclusion=conclusion,
    )


def run(data: pd.DataFrame, settings: Settings) -> BacktestSummary | None:
    return summarize(walk_forward(data, settings))
