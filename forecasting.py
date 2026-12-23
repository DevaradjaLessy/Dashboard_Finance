"""Moteur de prévision : volatilité, régime de marché et fourchettes de cours.

Ce moteur ne prévoit pas le SENS d'un cours : le laboratoire a montré qu'aucun modèle
testé ne le fait mieux que le taux de base. Il prévoit ce qui se prévoit — l'ampleur
des mouvements — et annonce des fourchettes dont la justesse est vérifiée après coup.

Trois briques, chacune admise seulement après validation hors échantillon
(research/RAPPORT_MOTEUR.md) :

1. Volatilité : lissage exponentiel des rendements au carré. Pour les horizons longs,
   la volatilité revient vers son niveau habituel : après un choc, on ne prolonge pas
   la panique sur douze mois.
2. Forme de la distribution : les bornes viennent des mouvements réellement observés
   sur l'actif (rapportés à la volatilité prévue à l'époque), pas d'une loi normale.
3. Historique court : quand l'actif a trop peu de passé, ses bornes sont rapprochées
   d'une référence mesurée sur un large univers d'actifs.

Tout est causal : une valeur datée du jour J n'utilise que des cours connus à J.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

HORIZONS = {"1 semaine": 7, "1 mois": 30, "3 mois": 91, "6 mois": 182, "12 mois": 365}  # jours calendaires
Z80 = 1.2816  # demi-largeur d'une fourchette à 80 % sous loi normale
EWMA_ALPHA = 0.06  # poids de la dernière séance dans la volatilité lissée
LONG_RUN_BARS = 1260  # « niveau habituel » de volatilité : cinq ans de séances
HALF_LIFE_BARS = 63  # un écart de volatilité se résorbe de moitié en trois mois environ
SAMPLE_STEP = 5  # une observation passée toutes les cinq séances
SHRINK_K = 20.0  # poids de la référence : égal à celui de 20 fenêtres indépendantes de l'actif
REGIMES = ("calme", "tendu", "crise")
REFERENCE_PATH = Path(__file__).resolve().parent / "engine_reference.json"


# --------------------------------------------------------------------------- #
# Calendrier de l'actif
# --------------------------------------------------------------------------- #
def bars_per_year(close: pd.Series) -> float:
    """Nombre de séances par an de l'actif : environ 252 pour une action, 365 pour une crypto."""
    span = max((close.index[-1] - close.index[0]).days, 1)
    return len(close) / span * 365.25


def horizon_bars(close: pd.Series, calendar_days: int) -> int:
    """Convertit un horizon en jours calendaires en nombre de séances de l'actif."""
    return max(int(round(calendar_days / 365.25 * bars_per_year(close))), 1)


# --------------------------------------------------------------------------- #
# Volatilité
# --------------------------------------------------------------------------- #
def ewma_variance(close: pd.Series) -> pd.Series:
    """Variance par séance prévue par lissage exponentiel des rendements au carré."""
    return close.pct_change().pow(2).ewm(alpha=EWMA_ALPHA, adjust=False).mean()


def long_run_variance(close: pd.Series) -> pd.Series:
    """Variance « habituelle » par séance : moyenne sur cinq ans glissants (sur tout le passé au début)."""
    squared = close.pct_change().pow(2)
    rolling = squared.rolling(LONG_RUN_BARS, min_periods=252).mean()
    return rolling.fillna(squared.expanding(min_periods=20).mean())


def horizon_sigma(close: pd.Series, h: int, vol: str = "retour") -> pd.Series:
    """Écart-type prévu du rendement sur les h prochaines séances, pour chaque date.

    vol="ewma"   : volatilité du moment prolongée telle quelle (racine du temps).
    vol="retour" : la variance du moment revient vers son niveau habituel, de moitié
                   toutes les HALF_LIFE_BARS séances. Identique à "ewma" à très court terme.
    """
    current = ewma_variance(close)
    if vol == "ewma":
        return np.sqrt(current * h)
    if vol != "retour":
        raise ValueError(f"modèle de volatilité inconnu : {vol}")
    usual = long_run_variance(close)
    phi = 0.5 ** (1.0 / HALF_LIFE_BARS)
    weight = phi * (1 - phi**h) / (1 - phi)  # somme des phi^k pour k = 1..h
    return np.sqrt((h - weight) * usual + weight * current)


def regime_series(close: pd.Series) -> pd.Series:
    """Régime de volatilité de l'actif à chaque date, par rapport à son propre passé.

    calme : volatilité du moment sous sa médiane historique ; tendu : entre la médiane
    et le 9e décile ; crise : au-dessus. Le rang est calculé sur le passé seulement.
    """
    rank = np.sqrt(ewma_variance(close)).expanding(min_periods=252).rank(pct=True)
    labels = pd.Series("tendu", index=close.index, dtype=object)
    labels[rank < 0.5] = "calme"
    labels[rank > 0.9] = "crise"
    labels[rank.isna()] = "inconnu"
    return labels


# --------------------------------------------------------------------------- #
# Mouvements passés, rapportés à la volatilité prévue à l'époque
# --------------------------------------------------------------------------- #
def outcome_samples(close: pd.Series, h: int, vol: str = "retour", step: int = SAMPLE_STEP) -> pd.DataFrame:
    """Rendements passés à h séances divisés par l'écart-type prévu à leur date de départ.

    Une ligne toutes les `step` séances, seulement pour les fenêtres terminées. Colonnes :
    position (rang de la séance de départ), z (mouvement standardisé), régime.
    """
    sigma = horizon_sigma(close, h, vol)
    frame = pd.DataFrame({
        "position": np.arange(len(close)),
        "z": (close.shift(-h) / close - 1) / sigma,
        "regime": regime_series(close),
    })
    # Grille fixe (une séance sur `step`), choisie avant tout filtrage : deux modèles de
    # volatilité sont ainsi comparés sur les mêmes dates.
    frame = frame.iloc[::step]
    valid = (sigma.iloc[::step] > 0) & frame["z"].notna() & np.isfinite(frame["z"])
    return frame[valid]


def effective_count(n_samples: int, h: int, step: int = SAMPLE_STEP) -> float:
    """Nombre de fenêtres indépendantes que représentent n observations espacées de `step` séances."""
    return min(float(n_samples), n_samples * step / max(h, 1))


def shrunk_quantiles(z: np.ndarray, h: int, reference: tuple[float, float] | None,
                     step: int = SAMPLE_STEP) -> tuple[float, float, float]:
    """Bornes à 10 % et 90 % en écarts-types prévus, et poids accordé au passé de l'actif.

    Le poids vaut n / (n + SHRINK_K), n étant le nombre de fenêtres indépendantes de
    l'actif : avec peu d'historique, les bornes restent proches de la référence
    (ou de la loi normale si aucune référence n'est fournie).
    """
    ref_low, ref_high = reference if reference is not None else (-Z80, Z80)
    n = effective_count(len(z), h, step)
    if n < 3:
        return ref_low, ref_high, 0.0
    low, high = np.quantile(z, [0.10, 0.90])
    weight = n / (n + SHRINK_K)
    return (float(weight * low + (1 - weight) * ref_low), float(weight * high + (1 - weight) * ref_high), weight)


def load_reference() -> dict:
    """Bornes de référence mesurées par le laboratoire sur son univers d'actifs (fichier versionné)."""
    try:
        return json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


# --------------------------------------------------------------------------- #
# Modèles : un champion affiché, des challengers observés sans être affichés
# --------------------------------------------------------------------------- #
# Un modèle = une façon de prévoir la volatilité (`vol`) et une règle pour les bornes :
#   "actif"     : passé de l'actif seul (loi normale si l'historique est trop court) ;
#   "reference" : passé de l'actif, rapproché d'une référence multi-actifs ;
#   "regime"    : idem, restreint aux périodes de même régime de volatilité.
# `long_rule` s'applique à partir de `long_from_days` jours calendaires.
#
# Choix du champion (research/RAPPORT_MOTEUR.md) : jusqu'à trois mois, les bornes par
# régime corrigent des fourchettes trop étroites par temps calme et trop larges en
# crise ; au-delà, elles n'apportent rien et la règle simple est gardée.
# Changer de champion est une décision humaine, prise au vu du rapport de validation
# et du journal des prévisions : rien ne le fait automatiquement.
LOW_FLOOR = -0.99  # borne basse minimale : un cours ne devient pas négatif

CHAMPION = {"name": "fourchettes-v2", "vol": "retour", "rule": "regime", "long_rule": "reference", "long_from_days": 150}
CHALLENGERS: list[dict] = [
    {"name": "fourchettes-v1", "vol": "ewma", "rule": "actif"},  # méthode précédente, gardée comme témoin
    {"name": "fourchettes-v2-sans-regime", "vol": "retour", "rule": "reference"},
]
MIN_OWN_SAMPLES = 40  # règle "actif" : fenêtres indépendantes exigées avant de se fier au passé de l'actif


def rule_for(spec: dict, calendar_days: int) -> str:
    """Règle de bornes applicable à cet horizon."""
    if "long_rule" in spec and calendar_days >= spec.get("long_from_days", 10**9):
        return spec["long_rule"]
    return spec["rule"]


def current_regime(close: pd.Series) -> str:
    """Régime de volatilité de l'actif à la dernière séance."""
    return str(regime_series(close).iloc[-1])


def forecast(close: pd.Series, spec: dict | None = None, horizons: dict[str, int] | None = None) -> list[dict]:
    """Fourchettes à 80 % de l'actif pour chaque horizon, selon le modèle `spec`.

    Returns:
        Une entrée par horizon : horizon, calendar_days, bars, low_pct, high_pct, low, high,
        own_weight (poids du passé de l'actif face à la référence, de 0 à 1), n_independent
        (fenêtres indépendantes disponibles), prob_loss_10_pct, base_rate_up_pct, regime.
    """
    spec = spec or CHAMPION
    reference = load_reference()
    price = float(close.iloc[-1])
    regime = current_regime(close)
    out = []
    for label, calendar_days in (horizons or HORIZONS).items():
        h = horizon_bars(close, calendar_days)
        sigma = float(horizon_sigma(close, h, spec["vol"]).iloc[-1])
        samples = outcome_samples(close, h, spec["vol"])
        rule = rule_for(spec, calendar_days)
        ref_block = reference.get(label, {}).get(spec["vol"], {})
        z = samples["z"].to_numpy()
        if rule == "actif":
            if effective_count(len(z), h) >= MIN_OWN_SAMPLES:
                (q_low, q_high), weight = np.quantile(z, [0.10, 0.90]), 1.0
            else:
                q_low, q_high, weight = -Z80, Z80, 0.0
        else:
            key = "tous"
            if rule == "regime":
                z = z[samples["regime"].to_numpy() == regime]
                key = regime if regime in ref_block else "tous"
            ref = tuple(ref_block[key]) if key in ref_block else None
            q_low, q_high, weight = shrunk_quantiles(z, h, ref)
        low, high = q_low * sigma, q_high * sigma
        # Un rendement ne peut pas être inférieur à −100 % : pour un actif extrêmement volatil, la borne
        # basse calculée peut passer en dessous. Elle est alors ramenée au plancher et signalée.
        floored = low < LOW_FLOOR
        low = max(low, LOW_FLOOR)
        # Probabilité d'une baisse de 10 % ou plus. La loi normale réglée sur la borne basse sous-estime
        # les fortes baisses à court horizon (queues épaisses) : elle est rapprochée de la fréquence
        # réellement observée dans le passé de l'actif, à volatilité équivalente, selon son poids.
        scale = abs(low) / Z80 if low < 0 else sigma
        normal = 0.5 * (1 + math.erf((-0.10 / scale) / math.sqrt(2))) if scale > 0 else 0.0
        own = samples["z"].to_numpy()
        n_own = effective_count(len(own), h)
        if sigma > 0 and n_own > 0:
            trust = n_own / (n_own + SHRINK_K)
            prob_loss = (trust * float((own <= -0.10 / sigma).mean()) + (1 - trust) * normal) * 100
        else:
            prob_loss = normal * 100
        forward = (close.shift(-h) / close - 1).dropna()
        out.append({
            "horizon": label, "calendar_days": calendar_days, "bars": h,
            "low_pct": round(low * 100, 2), "high_pct": round(high * 100, 2),
            "low": round(price * (1 + low), 6), "high": round(price * (1 + high), 6),
            "own_weight": round(weight, 2), "n_independent": round(effective_count(len(z), h), 1),
            "prob_loss_10_pct": round(prob_loss, 1),
            "base_rate_up_pct": round(float((forward > 0).mean()) * 100, 1) if len(forward) > 50 else float("nan"),
            "regime": regime, "model": spec["name"], "rule": rule, "floored": bool(floored),
        })
    return out
