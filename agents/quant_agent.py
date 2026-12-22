"""Agent 1 — Quant (Python pur, aucun LLM).

Rôle : produire TOUS les chiffres du rapport à partir de données historiques réelles.
1. indicateurs techniques (RSI, MACD, moyennes mobiles 50/200, ATR, volatilité) ;
2. recherche des configurations passées les plus proches de la configuration du jour ;
3. probabilités empiriques de hausse/baisse à 7 et 30 jours, gain et perte moyens,
   intervalle de confiance et comparaison au taux de base de l'actif ;
4. niveaux d'invalidation candidats et taille de position associée ;
5. plafond de confiance imposé aux agents LLM selon la solidité statistique.

Convention : les horizons sont en jours CALENDAIRES. Le cours « à J+7 » est la
clôture de la première séance située à J+7 ou après. La même règle sert à
l'auto-évaluation (database.py), donc les statistiques et le contrôle a posteriori
mesurent exactement la même chose.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from pydantic import BaseModel

from agents.market_context import ContextItem, build_context
from config import Settings, get_settings
from data_provider import fetch_ohlcv, get_metadata

HORIZONS = (7, 30)  # jours calendaires
PATH_DAYS = 30  # longueur des trajectoires utilisées par la simulation
MAX_FORWARD_GAP_DAYS = 6  # au-delà, on considère qu'il manque des cotations
MIN_INDEPENDENT_WINDOWS = 10  # en dessous, la preuve statistique est jugée trop mince
# Seuil de signification : 5 % au total, réparti sur les horizons testés (Bonferroni),
# pour ne pas « trouver » un avantage simplement parce qu'on a regardé deux horizons.
SIGNIFICANCE = 0.05 / len(HORIZONS)
MAX_DATA_AGE_DAYS = 7  # au-delà, les cours sont jugés périmés

# Variables décrivant une « configuration de marché », toutes sans unité de prix
# pour rester comparables d'une année à l'autre.
FEATURES = [
    "rsi14",
    "macd_hist_pct",
    "dist_sma50_pct",
    "dist_sma200_pct",
    "atr_pct",
    "ret_20d_pct",
]


class QuantError(RuntimeError):
    """Analyse quantitative impossible (historique trop court, données incohérentes)."""


# --------------------------------------------------------------------------- #
# Modèles de sortie
# --------------------------------------------------------------------------- #
class Indicators(BaseModel):
    rsi14: float
    rsi_zone: str  # survente / neutre / surachat
    macd: float
    macd_signal: float
    macd_hist: float
    sma50: float
    sma200: float
    dist_sma50_pct: float
    dist_sma200_pct: float
    atr14: float
    atr_pct: float
    vol_annual_pct: float
    ret_20d_pct: float
    trend: str  # haussière / baissière / mixte


class HorizonStats(BaseModel):
    days: int
    n: int  # nombre de configurations similaires utilisées
    prob_up_pct: float
    prob_down_pct: float
    ci_low_pct: float  # intervalle de confiance à 95 % de la probabilité de hausse
    ci_high_pct: float
    mean_return_pct: float
    median_return_pct: float
    avg_gain_pct: float | None  # moyenne des cas gagnants
    avg_loss_pct: float | None  # moyenne des cas perdants
    best_pct: float
    worst_pct: float
    base_rate_up_pct: float  # probabilité de hausse sur TOUT l'historique
    base_mean_return_pct: float
    p_value: float  # écart au taux de base : dû au hasard ? (test sur fenêtres sans chevauchement)
    n_independent: int = 0  # nombre de fenêtres sans chevauchement utilisées par le test
    edge: str = "aucun"  # avantage statistiquement établi : "hausse", "baisse" ou "aucun"
    # Probabilité de hausse « retenue » : mélange du taux de base et de la probabilité
    # des configurations similaires, pondéré par ce que le test glissant justifie.
    prob_up_adjusted_pct: float | None = None
    neutral_band_pct: float  # mouvement absolu médian sur cet horizon
    reward_risk: float | None  # gain moyen / perte moyenne (en valeur absolue)
    # Répartition des configurations similaires en trois scénarios, la frontière
    # étant la bande neutre : hausse nette / mouvement neutre / baisse nette.
    scen_up_pct: float
    scen_flat_pct: float
    scen_down_pct: float


class Level(BaseModel):
    key: str
    side: str  # "achat" (invalidation sous le cours) ou "vente" (au-dessus)
    label: str
    price: float
    distance_pct: float
    base_size_pct: float  # taille de position « pleine », en % du capital
    # Fréquence, parmi les configurations similaires, des cas « gagnants » au sens
    # exact de l'auto-évaluation : bon sens à l'échéance ET niveau jamais touché.
    win_7d_pct: float | None = None
    win_30d_pct: float | None = None
    hit_30d_pct: float | None = None  # fréquence à laquelle le niveau a été touché en 30 jours


class RiskMetrics(BaseModel):
    """Mesures de risque et de mécanique de marché, toutes tirées de l'historique."""

    volume_ratio_20d: float | None  # volume de la dernière séance / moyenne 20 séances
    atr_pct_percentile: float  # rang de la volatilité actuelle dans l'historique (0-100)
    max_drawdown_pct: float  # pire baisse sommet-creux sur l'historique chargé
    current_drawdown_pct: float  # baisse actuelle depuis le plus haut de l'historique
    var5_30d_pct: float  # rendement à 30 j dépassé à la baisse 1 fois sur 20
    cvar5_30d_pct: float  # moyenne des 5 % pires rendements à 30 j
    worst_analog_drawdown_pct: float  # pire creux en cours de route parmi les configurations similaires
    season_month: str
    season_n_years: int
    season_mean_pct: float | None
    season_pct_positive: float | None


class HorizonBacktest(BaseModel):
    """Résultat du test glissant pour un horizon (voir agents/backtest.py)."""

    days: int
    n_dates: int
    brier_model: float  # erreur de la méthode (plus bas = mieux)
    brier_base: float  # erreur du simple taux de base
    skill_pct: float  # gain relatif sur le taux de base ; négatif = la méthode fait moins bien
    significant: bool  # le gain est-il distinguable du hasard ?
    # Crédit à accorder à la méthode : 0 = s'en tenir au taux de base, 1 = la croire entièrement.
    blend_weight: float = 0.0
    accuracy_pct: float  # part des dates où le sens annoncé était le bon
    base_accuracy_pct: float


class BacktestSummary(BaseModel):
    start: str
    end: str
    n_dates: int
    horizons: list[HorizonBacktest]
    has_skill: bool
    conclusion: str


class Paths(BaseModel):
    """Trajectoires réelles qui ont suivi chaque configuration similaire.

    Chaque ligne = une configuration passée ; chaque colonne = un jour calendaire
    de 0 à 30 ; valeurs = variation en % par rapport au cours du jour 0.
    """

    dates: list[str]
    close: list[list[float]]
    low: list[list[float]]  # plus bas atteint depuis le jour 0
    high: list[list[float]]  # plus haut atteint depuis le jour 0


class QuantReport(BaseModel):
    ticker: str
    source: str
    currency: str = ""
    as_of: str  # date de la dernière séance utilisée
    last_close: float
    n_bars: int
    history_start: str
    indicators: Indicators
    n_analogs: int
    n_independent_30d: int = 0  # périodes de 30 jours qui ne se chevauchent pas
    edge: str = "aucun"  # sens de l'avantage statistique établi, s'il y en a un
    n_candidates: int
    median_distance: float
    horizons: list[HorizonStats]
    levels: list[Level]
    risk: RiskMetrics
    context: list[ContextItem]
    backtest: BacktestSummary | None = None  # None : historique trop court pour tester
    confidence_cap: int
    confidence_cap_reason: str
    limits: list[str]
    paths: Paths

    def horizon(self, days: int) -> HorizonStats:
        return next(h for h in self.horizons if h.days == days)

    def level(self, key: str) -> Level | None:
        return next((lv for lv in self.levels if lv.key == key), None)

    def llm_view(self) -> dict:
        """Version compacte envoyée aux agents LLM (sans les trajectoires)."""
        return self.model_dump(exclude={"paths"})


# --------------------------------------------------------------------------- #
# Indicateurs techniques
# --------------------------------------------------------------------------- #
def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """RSI de Wilder (lissage exponentiel de pas 1/period)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    out = 100.0 - 100.0 / (1.0 + rs)
    # Aucun mouvement du tout sur la fenêtre : RSI neutre par convention.
    flat = (avg_gain == 0) & (avg_loss == 0)
    return out.mask(flat, 50.0)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range de Wilder : amplitude quotidienne moyenne, gaps inclus."""
    prev_close = df["Close"].shift(1)
    true_range = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les indicateurs au tableau OHLCV (ne regarde jamais vers le futur)."""
    out = df.copy()
    close = out["Close"]

    out["rsi14"] = rsi(close, 14)

    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False, min_periods=9).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]
    out["macd_hist_pct"] = out["macd_hist"] / close * 100

    out["sma50"] = close.rolling(50).mean()
    out["sma200"] = close.rolling(200).mean()
    out["dist_sma50_pct"] = (close / out["sma50"] - 1) * 100
    out["dist_sma200_pct"] = (close / out["sma200"] - 1) * 100

    out["atr14"] = atr(out, 14)
    out["atr_pct"] = out["atr14"] / close * 100

    out["ret_20d_pct"] = (close / close.shift(20) - 1) * 100

    # Volatilité annualisée : écart-type des rendements log sur 20 séances,
    # annualisé avec le nombre réel de séances par an de l'actif (252 ou 365).
    log_ret = np.log(close / close.shift(1))
    span_days = max((out.index[-1] - out.index[0]).days, 1)
    bars_per_year = len(out) / span_days * 365.25
    out["vol_annual_pct"] = log_ret.rolling(20).std() * math.sqrt(bars_per_year) * 100
    return out


# --------------------------------------------------------------------------- #
# Rendements futurs (jours calendaires)
# --------------------------------------------------------------------------- #
def forward_positions(index: pd.DatetimeIndex, days: int) -> np.ndarray:
    """Position de la première séance située `days` jours calendaires plus tard.

    Renvoie -1 quand cette séance n'existe pas encore (fin d'historique) ou quand
    elle est anormalement éloignée de la date visée (trou dans les cotations).
    """
    target = index + pd.Timedelta(days=days)
    pos = index.searchsorted(target, side="left")
    ok = pos < len(index)
    safe = np.where(ok, pos, 0)
    gap = (index[safe] - target).days
    ok &= np.asarray(gap) <= MAX_FORWARD_GAP_DAYS
    return np.where(ok, pos, -1)


def forward_returns(close: pd.Series, days: int) -> pd.Series:
    """Rendement (en fraction) entre chaque séance et celle située `days` jours après."""
    pos = forward_positions(close.index, days)
    values = close.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    ok = pos >= 0
    out[ok] = values[pos[ok]] / values[ok] - 1.0
    return pd.Series(out, index=close.index)


# --------------------------------------------------------------------------- #
# Statistiques
# --------------------------------------------------------------------------- #
def wilson_interval(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """Intervalle de confiance de Wilson pour une proportion (fiable même si n est petit).

    `n` peut être une taille d'échantillon effective, plus petite que le nombre
    d'observations quand celles-ci se chevauchent.
    """
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def binomial_p_value(k: int, n: int, p0: float) -> float:
    """Test binomial exact bilatéral : probabilité d'observer un écart au moins aussi
    grand que k succès sur n si la vraie probabilité était p0 (le taux de base)."""
    if n == 0 or p0 <= 0.0 or p0 >= 1.0:
        return 1.0
    pmf = [math.comb(n, i) * p0**i * (1 - p0) ** (n - i) for i in range(n + 1)]
    threshold = pmf[k] * (1 + 1e-9)
    return float(min(1.0, sum(x for x in pmf if x <= threshold)))


def select_analogs(
    distances: pd.Series, n: int, pool_quantile: float, min_gap_days: int
) -> list[pd.Timestamp]:
    """Choisit les configurations passées les plus proches de celle du jour.

    - on ne garde que le quantile le plus proche (sinon « similaire » ne veut rien dire) ;
    - deux configurations retenues sont séparées d'au moins `min_gap_days` jours :
      des jours consécutifs racontent la même histoire et gonfleraient artificiellement
      la taille de l'échantillon.
    """
    pool_size = max(n, int(len(distances) * pool_quantile))
    pool = distances.nsmallest(pool_size)
    # Parcours CHRONOLOGIQUE : d'un épisode de marché, on garde le premier jour entré
    # dans le vivier, pas le plus ressemblant. Choisir le plus ressemblant parmi des
    # jours voisins reviendrait à retenir un extrême local, donc à se servir de ce
    # qui s'est passé les jours suivants : un regard vers le futur qui fausse les
    # probabilités.
    kept: list[pd.Timestamp] = []
    for date in pool.index.sort_values():
        if not kept or (date - kept[-1]).days >= min_gap_days:
            kept.append(date)
    if len(kept) > n:
        kept = sorted(distances.loc[kept].nsmallest(n).index)
    return kept


def _horizon_stats(
    days: int,
    analog_returns: np.ndarray,
    base_returns: np.ndarray,
    independent_returns: np.ndarray,
) -> HorizonStats:
    """Statistiques d'un horizon.

    Les fréquences et moyennes portent sur toutes les configurations similaires.
    Le test statistique, lui, ne porte que sur celles dont les fenêtres ne se
    chevauchent pas (`independent_returns`) : compter deux fois le même épisode
    de marché ferait passer du bruit pour une preuve.
    """
    n = len(analog_returns)
    ups = int((analog_returns > 0).sum())
    downs = int((analog_returns < 0).sum())
    gains = analog_returns[analog_returns > 0]
    losses = analog_returns[analog_returns < 0]
    base_rate = float((base_returns > 0).mean())
    # Intervalle calculé sur la taille d'échantillon effective (fenêtres sans chevauchement).
    n_eff = len(independent_returns)
    ci_low, ci_high = wilson_interval(ups / n * n_eff, n_eff)
    indep_ups = int((independent_returns > 0).sum())
    p_value = binomial_p_value(indep_ups, n_eff, base_rate)
    edge = "aucun"
    if p_value < SIGNIFICANCE and n_eff >= MIN_INDEPENDENT_WINDOWS:
        edge = "hausse" if indep_ups / n_eff > base_rate else "baisse"
    band = float(np.median(np.abs(base_returns)))
    reward_risk = (
        round(float(gains.mean() / abs(losses.mean())), 2) if len(gains) and len(losses) else None
    )
    return HorizonStats(
        days=days,
        n=n,
        prob_up_pct=round(ups / n * 100, 1),
        prob_down_pct=round(downs / n * 100, 1),
        ci_low_pct=round(ci_low * 100, 1),
        ci_high_pct=round(ci_high * 100, 1),
        mean_return_pct=round(float(analog_returns.mean()) * 100, 2),
        median_return_pct=round(float(np.median(analog_returns)) * 100, 2),
        avg_gain_pct=round(float(gains.mean()) * 100, 2) if len(gains) else None,
        avg_loss_pct=round(float(losses.mean()) * 100, 2) if len(losses) else None,
        best_pct=round(float(analog_returns.max()) * 100, 2),
        worst_pct=round(float(analog_returns.min()) * 100, 2),
        base_rate_up_pct=round(base_rate * 100, 1),
        base_mean_return_pct=round(float(base_returns.mean()) * 100, 2),
        p_value=round(p_value, 4),
        n_independent=n_eff,
        edge=edge,
        # Mouvement absolu médian : par construction, la moitié des périodes passées
        # ont bougé moins que cela. Sert de bande « neutre » pour juger un ATTENDRE.
        neutral_band_pct=round(band * 100, 2),
        reward_risk=reward_risk,
        scen_up_pct=round(float((analog_returns > band).mean()) * 100, 1),
        scen_flat_pct=round(float((np.abs(analog_returns) <= band).mean()) * 100, 1),
        scen_down_pct=round(float((analog_returns < -band).mean()) * 100, 1),
    )


def _build_paths(df: pd.DataFrame, dates: list[pd.Timestamp]) -> Paths:
    """Trajectoire réelle (clôture, plus bas et plus haut atteints) après chaque configuration."""
    index = df.index
    close = df["Close"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)
    high = df["High"].to_numpy(dtype=float)

    close_paths, low_paths, high_paths = [], [], []
    for date in dates:
        i = index.get_loc(date)
        ref = close[i]
        row_close, row_low, row_high = [], [], []
        for day in range(PATH_DAYS + 1):
            j = int(index.searchsorted(date + pd.Timedelta(days=day), side="left"))
            j = min(j, len(index) - 1)
            row_close.append(round((close[j] / ref - 1) * 100, 3))
            if j > i:
                row_low.append(round((low[i + 1 : j + 1].min() / ref - 1) * 100, 3))
                row_high.append(round((high[i + 1 : j + 1].max() / ref - 1) * 100, 3))
            else:
                row_low.append(0.0)
                row_high.append(0.0)
        close_paths.append(row_close)
        low_paths.append(row_low)
        high_paths.append(row_high)
    return Paths(
        dates=[d.strftime("%Y-%m-%d") for d in dates],
        close=close_paths,
        low=low_paths,
        high=high_paths,
    )


# --------------------------------------------------------------------------- #
# Niveaux d'invalidation et taille de position
# --------------------------------------------------------------------------- #
def build_levels(df: pd.DataFrame, settings: Settings, paths: Paths) -> list[Level]:
    """Niveaux d'invalidation candidats, calculés à partir des prix (jamais devinés).

    La taille « pleine » applique la règle du risque fixe : si l'invalidation est
    touchée, la perte vaut `risk_per_trade_pct` % du capital, avec un plafond
    `max_position_pct` par position.
    """
    last = df.iloc[-1]
    price = float(last["Close"])
    atr_value = float(last["atr14"])
    sma200 = float(last["sma200"])
    if not math.isfinite(atr_value) or atr_value <= 0:
        raise QuantError("cours figé ou volatilité nulle : niveaux d'invalidation incalculables")
    min_distance = 0.5 * atr_value  # un niveau collé au cours serait touché par le bruit
    close_paths = np.asarray(paths.close, dtype=float)
    low_paths = np.asarray(paths.low, dtype=float)
    high_paths = np.asarray(paths.high, dtype=float)

    candidates = [
        ("achat_atr_2x", "achat", "2 ATR sous le dernier cours", price - 2 * atr_value),
        ("achat_plus_bas_20j", "achat", "plus bas des 20 dernières séances", float(df["Low"].tail(20).min())),
        ("achat_sma200", "achat", "moyenne mobile 200 jours", sma200),
        ("vente_atr_2x", "vente", "2 ATR au-dessus du dernier cours", price + 2 * atr_value),
        ("vente_plus_haut_20j", "vente", "plus haut des 20 dernières séances", float(df["High"].tail(20).max())),
        ("vente_sma200", "vente", "moyenne mobile 200 jours", sma200),
    ]
    levels: list[Level] = []
    for key, side, label, level_price in candidates:
        if not math.isfinite(level_price) or level_price <= 0:
            continue
        if side == "achat" and level_price > price - min_distance:
            continue
        if side == "vente" and level_price < price + min_distance:
            continue
        distance_pct = abs(price - level_price) / price * 100
        size = min(settings.max_position_pct, settings.risk_per_trade_pct / distance_pct * 100)
        # Même règle que l'auto-évaluation, appliquée aux trajectoires des configurations similaires.
        wins = {}
        for horizon in HORIZONS:
            if side == "achat":
                touched = low_paths[:, horizon] <= -distance_pct
                right_way = close_paths[:, horizon] > 0
            else:
                touched = high_paths[:, horizon] >= distance_pct
                right_way = close_paths[:, horizon] < 0
            wins[horizon] = (round(float((right_way & ~touched).mean()) * 100, 1), round(float(touched.mean()) * 100, 1))
        levels.append(
            Level(
                key=key,
                side=side,
                label=label,
                price=round(level_price, 6),
                distance_pct=round(distance_pct, 2),
                base_size_pct=round(size, 1),
                win_7d_pct=wins[7][0],
                win_30d_pct=wins[30][0],
                hit_30d_pct=wins[30][1],
            )
        )
    return levels


MONTHS_FR = [
    "janvier", "février", "mars", "avril", "mai", "juin",
    "juillet", "août", "septembre", "octobre", "novembre", "décembre",
]


def _risk_metrics(data: pd.DataFrame, base_30d: np.ndarray, paths: Paths) -> RiskMetrics:
    """Volatilité relative, drawdown, risque de queue et saisonnalité."""
    close = data["Close"]
    volume = data["Volume"]

    # Volume relatif (absent pour les indices, dont le volume vaut zéro).
    avg_volume = float(volume.iloc[-21:-1].mean())
    volume_ratio = round(float(volume.iloc[-1]) / avg_volume, 2) if avg_volume > 0 else None

    atr_pct = data["atr_pct"].dropna()
    atr_rank = float((atr_pct <= atr_pct.iloc[-1]).mean()) * 100

    drawdown = close / close.cummax() - 1.0

    # Risque de queue à 30 jours sur tout l'historique (et non sur les seules
    # configurations similaires : la queue de distribution demande un grand échantillon).
    var5 = float(np.quantile(base_30d, 0.05))
    tail = base_30d[base_30d <= var5]

    # Saisonnalité : performance du mois civil en cours lors des années passées.
    # Le mois en cours, incomplet, est exclu. Échantillon minuscule : simple repère.
    monthly = close.groupby([close.index.year, close.index.month]).last().pct_change().dropna()
    current = (close.index[-1].year, close.index[-1].month)
    same_month = [
        float(value)
        for (year, month), value in monthly.items()
        if month == current[1] and (year, month) != current
    ]

    return RiskMetrics(
        volume_ratio_20d=volume_ratio,
        atr_pct_percentile=round(atr_rank, 0),
        max_drawdown_pct=round(float(drawdown.min()) * 100, 1),
        current_drawdown_pct=round(float(drawdown.iloc[-1]) * 100, 1),
        var5_30d_pct=round(var5 * 100, 2),
        cvar5_30d_pct=round(float(tail.mean()) * 100, 2),
        worst_analog_drawdown_pct=round(min(row[-1] for row in paths.low), 2),
        season_month=MONTHS_FR[current[1] - 1],
        season_n_years=len(same_month),
        season_mean_pct=round(float(np.mean(same_month)) * 100, 2) if same_month else None,
        season_pct_positive=round(float(np.mean([v > 0 for v in same_month])) * 100, 0)
        if same_month
        else None,
    )


def independent_subset(dates: list[pd.Timestamp], gap_days: int) -> list[pd.Timestamp]:
    """Dates gardées en les espaçant d'au moins `gap_days` jours : leurs fenêtres
    d'observation ne se chevauchent pas, elles sont donc à peu près indépendantes."""
    kept: list[pd.Timestamp] = []
    for date in sorted(dates):
        if not kept or (date - kept[-1]).days >= gap_days:
            kept.append(date)
    return kept


def count_independent(dates: list[pd.Timestamp], gap_days: int) -> int:
    return len(independent_subset(dates, gap_days))


def fmt_p(p_value: float) -> str:
    """Valeur p lisible : « 0,35 », ou « inférieure à 0,01 » pour les très petites."""
    return "inférieure à 0,01" if p_value < 0.01 else f"de {p_value:.2f}".replace(".", ",")


def combined_edge(horizons: list[HorizonStats]) -> str:
    """Sens de l'avantage statistique, s'il est établi et que les horizons ne se contredisent pas."""
    directions = {h.edge for h in horizons if h.edge != "aucun"}
    return directions.pop() if len(directions) == 1 else "aucun"


def _confidence_cap(horizons: list[HorizonStats], backtest: BacktestSummary | None) -> tuple[int, str]:
    """Plafond de confiance : un LLM ne peut pas être plus sûr que les données.

    85 exige trois preuves à la fois : un horizon qui s'écarte du taux de base au
    seuil de signification corrigé (voir SIGNIFICANCE), assez de fenêtres
    indépendantes, et une méthode qui a réellement battu le taux de base sur cet
    actif en test glissant. cio_agent.finalize vérifie en plus que l'avantage va
    dans le sens du verdict.
    """
    n = min(h.n for h in horizons)
    best_p = min(h.p_value for h in horizons)
    if n < 20:
        return 50, f"seulement {n} configurations similaires : échantillon trop petit"
    edge = combined_edge(horizons)
    if edge == "aucun":
        return 60, (
            "les probabilités observées ne se distinguent pas nettement du taux de base de l'actif "
            f"(meilleure valeur p {fmt_p(best_p)}, seuil {str(SIGNIFICANCE).replace('.', ',')}) : "
            "l'avantage statistique n'est pas démontré"
        )
    if backtest is None:
        return 60, (
            f"avantage apparent côté {edge}, mais l'historique est trop court pour vérifier "
            "que la méthode fonctionne sur cet actif"
        )
    if not backtest.has_skill:
        return 60, (
            f"avantage apparent côté {edge} aujourd'hui, mais en test glissant sur "
            f"{backtest.n_dates} dates la méthode n'a pas battu le taux de base de cet actif"
        )
    return 85, (
        f"avantage statistique côté {edge} (valeur p {fmt_p(best_p)}), confirmé par le test "
        "glissant ; le passé ne garantit pourtant jamais le futur"
    )


# --------------------------------------------------------------------------- #
# Point d'entrée
# --------------------------------------------------------------------------- #
def analyze(
    ticker: str,
    df: pd.DataFrame,
    source: str = "inconnue",
    settings: Settings | None = None,
    context: list[ContextItem] | None = None,
    currency: str = "",
    extra_limits: list[str] | None = None,
) -> tuple[QuantReport, pd.DataFrame]:
    """Calcule le rapport quantitatif à partir d'un tableau OHLCV déjà chargé.

    Returns:
        (rapport, tableau enrichi des indicateurs pour les graphiques).
    """
    settings = settings or get_settings()
    if len(df) < 320:
        raise QuantError(
            f"historique trop court pour {ticker} : {len(df)} séances (320 au minimum)"
        )

    data = compute_indicators(df)
    close = data["Close"]
    fwd = {h: forward_returns(close, h) for h in HORIZONS}

    today = data.iloc[-1]
    if today[FEATURES].isna().any():
        raise QuantError(f"indicateurs incomplets pour {ticker} à la dernière séance")

    # Candidats : séances passées dont on connaît à la fois la configuration
    # et la suite à 7 et 30 jours. La séance du jour en est exclue d'office.
    known = data[FEATURES].notna().all(axis=1)
    for h in HORIZONS:
        known &= fwd[h].notna()
    candidates = data.loc[known, FEATURES]
    if len(candidates) < 120:
        raise QuantError(
            f"trop peu de séances exploitables pour {ticker} : {len(candidates)}"
        )

    # Distance entre configurations : écart euclidien sur variables centrées-réduites.
    mean = candidates.mean()
    std = candidates.std().replace(0, 1.0)
    z_candidates = (candidates - mean) / std
    z_today = (today[FEATURES].astype(float) - mean) / std
    distances = np.sqrt(((z_candidates - z_today) ** 2).sum(axis=1)).sort_values()

    analog_dates = select_analogs(
        distances, settings.n_analogs, settings.analog_pool_quantile, settings.analog_min_gap_days
    )
    if len(analog_dates) < 5:
        raise QuantError(f"aucune configuration similaire trouvée pour {ticker}")

    horizons = [
        _horizon_stats(
            h,
            fwd[h].loc[analog_dates].to_numpy(dtype=float),
            fwd[h].loc[candidates.index].to_numpy(dtype=float),
            fwd[h].loc[independent_subset(analog_dates, h)].to_numpy(dtype=float),
        )
        for h in HORIZONS
    ]

    price = float(today["Close"])
    above_200 = price > today["sma200"]
    golden = today["sma50"] > today["sma200"]
    trend = "haussière" if above_200 and golden else "baissière" if not above_200 and not golden else "mixte"
    rsi_value = float(today["rsi14"])
    rsi_zone = "surachat" if rsi_value >= 70 else "survente" if rsi_value <= 30 else "neutre"

    indicators = Indicators(
        rsi14=round(rsi_value, 1),
        rsi_zone=rsi_zone,
        macd=round(float(today["macd"]), 4),
        macd_signal=round(float(today["macd_signal"]), 4),
        macd_hist=round(float(today["macd_hist"]), 4),
        sma50=round(float(today["sma50"]), 4),
        sma200=round(float(today["sma200"]), 4),
        dist_sma50_pct=round(float(today["dist_sma50_pct"]), 2),
        dist_sma200_pct=round(float(today["dist_sma200_pct"]), 2),
        atr14=round(float(today["atr14"]), 4),
        atr_pct=round(float(today["atr_pct"]), 2),
        vol_annual_pct=round(float(today["vol_annual_pct"]), 1),
        ret_20d_pct=round(float(today["ret_20d_pct"]), 2),
        trend=trend,
    )

    # Import local : backtest.py réutilise les fonctions de ce module.
    from agents import backtest as backtest_module

    backtest = backtest_module.run(data, settings)
    if backtest is not None:
        weights = {b.days: b.blend_weight for b in backtest.horizons}
        for h in horizons:
            h.prob_up_adjusted_pct = round(
                h.base_rate_up_pct + weights[h.days] * (h.prob_up_pct - h.base_rate_up_pct), 1
            )
    cap, cap_reason = _confidence_cap(horizons, backtest)
    n = len(analog_dates)
    paths = _build_paths(data, analog_dates)
    risk = _risk_metrics(data, fwd[30].loc[candidates.index].to_numpy(dtype=float), paths)
    limits = [
        f"Les probabilités reposent sur {n} configurations passées seulement : "
        "l'intervalle de confiance est large, lisez-le avant le pourcentage.",
        f"Ces {n} configurations ne couvrent que {count_independent(analog_dates, 30)} périodes "
        "de 30 jours sans chevauchement : la valeur p est calculée sur ces seules périodes.",
        *([backtest.conclusion] if backtest is not None and not backtest.has_skill else []),
        "La similarité ne porte que sur des indicateurs techniques : elle ignore les "
        "résultats d'entreprise, la politique monétaire et les événements imprévus.",
        "Rendements hors frais, fiscalité et écarts de cours à l'exécution.",
        "Carnet d'ordres, profondeur de marché et flux institutionnels ou particuliers "
        "ne sont pas mesurés : les données quotidiennes gratuites ne les contiennent pas.",
    ]
    limits.extend(extra_limits or [])

    report = QuantReport(
        ticker=ticker,
        source=source,
        currency=currency,
        as_of=data.index[-1].strftime("%Y-%m-%d"),
        last_close=round(price, 6),
        n_bars=len(data),
        history_start=data.index[0].strftime("%Y-%m-%d"),
        indicators=indicators,
        n_analogs=n,
        n_independent_30d=count_independent(analog_dates, 30),
        edge=combined_edge(horizons),
        n_candidates=len(candidates),
        median_distance=round(float(distances.loc[analog_dates].median()), 3),
        horizons=horizons,
        levels=build_levels(data, settings, paths),
        risk=risk,
        context=context or [],
        backtest=backtest,
        confidence_cap=cap,
        confidence_cap_reason=cap_reason,
        limits=limits,
        paths=paths,
    )
    return report, data


def run(ticker: str, settings: Settings | None = None) -> tuple[QuantReport, pd.DataFrame]:
    """Télécharge les données puis lance l'analyse quantitative.

    On charge une année de plus que l'historique demandé : la moyenne mobile
    200 jours a besoin d'environ 10 mois d'amorçage avant d'être calculable.
    """
    settings = settings or get_settings()
    df, source = fetch_ohlcv(ticker, years=settings.history_years + 1)
    meta = get_metadata(ticker)
    session_end = meta.get("session_end")
    extra_limits = []
    if session_end is None and df.index[-1].date() >= pd.Timestamp.now(tz="UTC").date():
        extra_limits.append(
            "Heure de clôture inconnue pour cet actif : la dernière séance est peut-être "
            "encore en cours et son cours n'est alors pas définitif."
        )
    df = drop_unfinished_bar(df, session_end)
    age = (pd.Timestamp.now(tz="UTC").date() - df.index[-1].date()).days
    if age > MAX_DATA_AGE_DAYS:
        raise QuantError(
            f"cours périmés pour {ticker} : dernière séance le {df.index[-1]:%Y-%m-%d} "
            f"(il y a {age} jours)"
        )
    context = build_context(ticker, df["Close"])
    return analyze(ticker, df, source, settings, context, meta.get("currency", ""), extra_limits)


def drop_unfinished_bar(df: pd.DataFrame, session_end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Écarte la bougie du jour tant que la séance n'est pas terminée.

    Une bougie en cours donnerait un cours d'entrée provisoire, différent de la
    clôture qui servira ensuite à juger le conseil.

    - Si la fin de séance est connue (fiche Yahoo) : la dernière bougie est écartée
      quand elle porte la date de cette séance et que l'heure de clôture n'est pas
      passée. Valable pour les actions comme pour les cryptos (clôture à minuit UTC).
    - Sinon (paire ccxt) : on écarte la bougie du jour d'un actif coté le week-end.
    """
    if len(df) < 2:
        return df
    if session_end is not None:
        now = pd.Timestamp.now(tz=session_end.tz)
        unfinished = df.index[-1].date() == session_end.date() and now < session_end
        return df.iloc[:-1] if unfinished else df
    today = pd.Timestamp.now(tz="UTC").date()
    trades_on_weekends = bool((df.index[-30:].dayofweek >= 5).any())
    if trades_on_weekends and df.index[-1].date() >= today:
        return df.iloc[:-1]
    return df
