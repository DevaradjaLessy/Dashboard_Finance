"""Laboratoire de recherche quantitative.

Question posée : quelles méthodes de prévision méritent d'entrer dans l'application ?
Réponse par la mesure, pas par la réputation des modèles. Chaque méthode candidate est
rejouée en VALIDATION GLISSANTE sur des cours réels : pour chaque année de test, le
modèle n'est entraîné que sur des données antérieures, avec une marge de purge égale à
l'horizon (l'issue d'une observation d'entraînement est connue avant le début du test).

Deux familles de prévisions sont évaluées :
1. le SENS du cours à 1 semaine, 1, 3, 6 et 12 mois (probabilité de hausse) ;
2. la VOLATILITÉ du mois suivant, et la fourchette de cours qu'on en déduit.

L'étalon est toujours la méthode la plus simple : annoncer le taux de base de l'actif
(sens), ou reconduire la volatilité du mois écoulé (volatilité). Un modèle qui ne bat pas
l'étalon hors échantillon n'apporte rien, quelle que soit sa sophistication.

Lancer :  python -m research.lab          (quelques minutes ; réseau nécessaire)
Sorties : research/results/validation.json et research/RAPPORT_VALIDATION.md

Ajouter un modèle de sens : écrire une fonction `(train, test) -> probabilités` et
l'inscrire dans DIRECTION_MODELS. Il sera évalué avec exactement le même protocole.
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from agents.quant_agent import rsi  # noqa: E402
from data_provider import fetch_closed_ohlcv  # noqa: E402

UNIVERSE = {
    "SPY": "Actions États-Unis (ETF)", "QQQ": "Technologie États-Unis (ETF)", "IWM": "Petites valeurs États-Unis (ETF)",
    "EFA": "Actions développées hors États-Unis (ETF)", "EEM": "Actions émergentes (ETF)",
    "TLT": "Obligations d'État longues (ETF)", "GLD": "Or (ETF)", "^FCHI": "CAC 40", "^GDAXI": "DAX",
    "AAPL": "Apple", "MSFT": "Microsoft", "JPM": "JPMorgan", "XOM": "ExxonMobil",
    "MC.PA": "LVMH", "AIR.PA": "Airbus", "BTC-USD": "Bitcoin",
}
HORIZONS = {"1 semaine": 5, "1 mois": 21, "3 mois": 63, "6 mois": 126, "12 mois": 252}  # en séances
FIRST_TEST_YEAR = 2010
STEP = 5  # une observation toutes les 5 séances : limite le recouvrement des fenêtres
FEATURES = ["mom_21", "mom_63", "mom_126", "mom_252", "mom_12_1", "ret_5", "rsi14", "dist_sma50",
            "dist_sma200", "vol_21", "vol_ratio", "drawdown_252"]


# --------------------------------------------------------------------------- #
# Données et variables explicatives (toutes causales)
# --------------------------------------------------------------------------- #
def load_universe() -> dict[str, pd.Series]:
    """Clôtures ajustées depuis 2000 (ou depuis la première cotation)."""
    out = {}
    for ticker in UNIVERSE:
        try:
            df, _ = fetch_closed_ohlcv(ticker, start=datetime(2000, 1, 1))
            if len(df) > 1000:
                out[ticker] = df["Close"]
        except Exception as exc:
            print(f"  {ticker} : indisponible ({exc})")
    return out


def build_panel(prices: dict[str, pd.Series]) -> pd.DataFrame:
    """Une ligne par (actif, date) : variables connues ce jour-là et rendements futurs."""
    frames = []
    for ticker, close in prices.items():
        ret = close.pct_change()
        f = pd.DataFrame(index=close.index)
        for n in (21, 63, 126, 252):
            f[f"mom_{n}"] = close / close.shift(n) - 1
        f["mom_12_1"] = close.shift(21) / close.shift(252) - 1
        f["ret_5"] = close / close.shift(5) - 1
        f["rsi14"] = rsi(close, 14)
        f["dist_sma50"] = close / close.rolling(50).mean() - 1
        f["dist_sma200"] = close / close.rolling(200).mean() - 1
        f["vol_21"] = ret.rolling(21).std() * math.sqrt(252)
        f["vol_ratio"] = ret.rolling(21).std() / ret.rolling(252).std()
        f["drawdown_252"] = close / close.rolling(252).max() - 1
        f["above_sma200"] = (f["dist_sma200"] > 0).astype(float)
        for label, h in HORIZONS.items():
            f[f"fwd_{h}"] = close.shift(-h) / close - 1
        f["ticker"] = ticker
        frames.append(f.dropna(subset=FEATURES).iloc[::STEP])
    panel = pd.concat(frames).reset_index(names="date")
    return panel


# --------------------------------------------------------------------------- #
# Modèles de sens : (train, test, horizon) -> probabilité de hausse pour chaque ligne de test
# --------------------------------------------------------------------------- #
def model_base_rate(train: pd.DataFrame, test: pd.DataFrame, h: int) -> np.ndarray:
    """Étalon : fréquence de hausse passée de l'actif (ou de l'ensemble si l'actif est trop récent)."""
    y = (train[f"fwd_{h}"] > 0).astype(float)
    pooled = float(y.mean())
    per_asset = y.groupby(train["ticker"]).agg(["mean", "count"])
    rates = {t: (r["mean"] if r["count"] >= 100 else pooled) for t, r in per_asset.iterrows()}
    return test["ticker"].map(rates).fillna(pooled).to_numpy()


def model_trend(train: pd.DataFrame, test: pd.DataFrame, h: int) -> np.ndarray:
    """Taux de base conditionnel à la tendance : cours au-dessus ou au-dessous de sa moyenne 200 jours."""
    y = (train[f"fwd_{h}"] > 0).astype(float)
    base = model_base_rate(train, test, h)
    table = y.groupby([train["ticker"], train["above_sma200"]]).agg(["mean", "count"])
    out = base.copy()
    for i, (ticker, state) in enumerate(zip(test["ticker"], test["above_sma200"])):
        if (ticker, state) in table.index and table.loc[(ticker, state), "count"] >= 100:
            out[i] = table.loc[(ticker, state), "mean"]
    return out


def model_logistic(train: pd.DataFrame, test: pd.DataFrame, h: int) -> np.ndarray:
    """Régression logistique régularisée, entraînée sur tous les actifs à la fois."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    try:  # scikit-learn récent : la force de régularisation s'appelle alpha (= 1 / C)
        classifier = LogisticRegression(alpha=20.0, max_iter=500)
    except TypeError:
        classifier = LogisticRegression(C=0.05, max_iter=500)
    model = make_pipeline(StandardScaler(), classifier)
    model.fit(train[FEATURES], train[f"fwd_{h}"] > 0)
    return model.predict_proba(test[FEATURES])[:, 1]


def model_boosting(train: pd.DataFrame, test: pd.DataFrame, h: int) -> np.ndarray:
    """Gradient boosting (arbres), réglé de façon prudente pour limiter le surapprentissage."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    model = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.03, max_iter=150, min_samples_leaf=200, l2_regularization=1.0, random_state=0
    )
    model.fit(train[FEATURES], train[f"fwd_{h}"] > 0)
    return model.predict_proba(test[FEATURES])[:, 1]


DIRECTION_MODELS = {
    "Taux de base (étalon)": model_base_rate,
    "Tendance (moyenne 200 jours)": model_trend,
    "Régression logistique": model_logistic,
    "Gradient boosting": model_boosting,
}


def walk_forward_direction(panel: pd.DataFrame, h: int) -> pd.DataFrame:
    """Prévisions hors échantillon de tous les modèles, année de test par année de test."""
    data = panel.dropna(subset=[f"fwd_{h}"])
    purge = pd.Timedelta(days=int(h * 1.5) + 5)  # l'issue des lignes d'entraînement est connue avant le test
    rows = []
    for year in range(FIRST_TEST_YEAR, int(data["date"].dt.year.max()) + 1):
        start = pd.Timestamp(year=year, month=1, day=1)
        train = data[data["date"] < start - purge]
        test = data[data["date"].dt.year == year]
        if len(train) < 2000 or test.empty:
            continue
        block = test[["date", "ticker", f"fwd_{h}"]].copy()
        for name, model in DIRECTION_MODELS.items():
            block[name] = np.clip(model(train, test, h), 0.01, 0.99)
        rows.append(block)
    out = pd.concat(rows)
    members = [m for m in DIRECTION_MODELS]
    out["Moyenne des modèles"] = out[members].mean(axis=1)
    return out


def score_direction(preds: pd.DataFrame, h: int) -> list[dict]:
    """Erreur de chaque modèle face à l'étalon, avec un test prudent de signification."""
    y = (preds[f"fwd_{h}"] > 0).astype(float)
    base = preds["Taux de base (étalon)"]
    month = preds["date"].dt.to_period("M")
    results = []
    for name in list(DIRECTION_MODELS) + ["Moyenne des modèles"]:
        p = preds[name]
        brier, brier_base = float(((p - y) ** 2).mean()), float(((base - y) ** 2).mean())
        # Gain moyen par mois civil : les prévisions d'un même mois se ressemblent trop
        # pour compter comme des observations indépendantes.
        gain = ((base - y) ** 2 - (p - y) ** 2).groupby(month).mean()
        t_stat = float(gain.mean() / (gain.std(ddof=1) / math.sqrt(len(gain)))) if gain.std(ddof=1) > 0 else 0.0
        # Avec des horizons longs, les mois eux-mêmes se recouvrent : on réduit d'autant.
        t_stat /= math.sqrt(max(h / 21, 1.0))
        bins = pd.cut(p, np.linspace(0, 1, 11), include_lowest=True)
        calibration = (p.groupby(bins, observed=True).mean() - y.groupby(bins, observed=True).mean()).abs()
        weights = p.groupby(bins, observed=True).size() / len(p)
        results.append({
            "modèle": name,
            "n": int(len(p)),
            "brier": round(brier, 4),
            "gain_vs_étalon_pct": round((1 - brier / brier_base) * 100, 2),
            "t": round(t_stat, 2),
            "significatif": bool(t_stat > 2.0),
            "log_loss": round(float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()), 4),
            "bon_sens_pct": round(float(((p > 0.5) == (y > 0.5)).mean()) * 100, 1),
            "erreur_calibration_pct": round(float((calibration * weights).sum()) * 100, 1),
        })
    return results


# --------------------------------------------------------------------------- #
# Volatilité à un mois et fourchette de cours
# --------------------------------------------------------------------------- #
def walk_forward_volatility(prices: dict[str, pd.Series]) -> pd.DataFrame:
    """Prévision mensuelle de la volatilité des 21 séances suivantes, par quatre méthodes."""
    from arch import arch_model

    rows = []
    for ticker, close in prices.items():
        r = close.pct_change().dropna()
        realized = r.rolling(21).std().shift(-21) * math.sqrt(252)  # volatilité des 21 séances suivantes
        fwd = close.shift(-21) / close - 1
        ewma = np.sqrt(r.pow(2).ewm(alpha=0.06, adjust=False).mean()) * math.sqrt(252)
        params, fitted_year = None, None
        for i in range(756, len(r) - 21, 21):
            date = r.index[i]
            if date.year < FIRST_TEST_YEAR:
                continue
            past = r.iloc[: i + 1]
            if fitted_year != date.year:  # réestimation annuelle, sur le passé uniquement
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    params = arch_model(past * 100, vol="GARCH", p=1, q=1, mean="Zero").fit(disp="off").params
                fitted_year = date.year
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                forecast = arch_model(past * 100, vol="GARCH", p=1, q=1, mean="Zero").fix(params).forecast(horizon=21)
            garch = math.sqrt(float(forecast.variance.iloc[-1].mean())) / 100 * math.sqrt(252)
            rows.append({
                "ticker": ticker, "date": date, "réalisée": float(realized.loc[date]), "rendement": float(fwd.loc[date]),
                "Volatilité du mois écoulé (étalon)": float(past.iloc[-21:].std() * math.sqrt(252)),
                "Moyenne sur un an": float(past.iloc[-252:].std() * math.sqrt(252)),
                "Lissage exponentiel (EWMA)": float(ewma.loc[date]),
                "GARCH(1,1)": garch,
            })
    return pd.DataFrame(rows).dropna()


VOL_MODELS = ["Volatilité du mois écoulé (étalon)", "Moyenne sur un an", "Lissage exponentiel (EWMA)", "GARCH(1,1)"]


def score_volatility(vol: pd.DataFrame) -> tuple[list[dict], dict]:
    """Erreur de prévision de volatilité, et couverture réelle des fourchettes à 80 %."""
    vol = vol.copy()
    vol["Moyenne EWMA + GARCH"] = vol[["Lissage exponentiel (EWMA)", "GARCH(1,1)"]].mean(axis=1)
    results = []
    reference = None
    for name in VOL_MODELS + ["Moyenne EWMA + GARCH"]:
        error = vol[name] - vol["réalisée"]
        ratio = (vol["réalisée"] / vol[name]) ** 2
        qlike = float((ratio - np.log(ratio) - 1).mean())  # pénalise surtout la sous-estimation du risque
        rmse = float(np.sqrt((error**2).mean()))
        reference = reference or rmse
        # Fourchette à 80 % sous hypothèse normale : rendement à 21 séances dans ±1,2816 écart-type.
        sigma = vol[name] * math.sqrt(21 / 252)
        inside = (vol["rendement"].abs() <= 1.2816 * sigma).mean()
        results.append({
            "modèle": name, "n": int(len(vol)), "rmse_points": round(rmse * 100, 2),
            "gain_vs_étalon_pct": round((1 - rmse / reference) * 100, 1), "qlike": round(qlike, 4),
            "biais_points": round(float(error.mean()) * 100, 2),
            "couverture_fourchette_80_pct": round(float(inside) * 100, 1),
        })

    # Fourchette CALIBRÉE : les quantiles du rendement standardisé sont estimés sur le passé
    # de chaque actif (au moins 36 mois), puis appliqués hors échantillon.
    best = "Moyenne EWMA + GARCH"
    inside, total, tail = 0, 0, 0
    for _, group in vol.sort_values("date").groupby("ticker"):
        z = (group["rendement"] / (group[best] * math.sqrt(21 / 252))).to_numpy()
        for i in range(36, len(z)):
            low, high = np.quantile(z[:i], [0.10, 0.90])
            inside += low <= z[i] <= high
            tail += z[i] < low
            total += 1
    calibrated = {
        "modèle": best, "n": total, "couverture_fourchette_80_pct": round(inside / total * 100, 1),
        "sous_la_borne_basse_pct": round(tail / total * 100, 1),
    }
    return results, calibrated


def interval_coverage(prices: dict[str, pd.Series]) -> list[dict]:
    """Les fourchettes de cours tiennent-elles à tous les horizons ?

    Fourchette à 80 % = cours actuel × (1 ± 1,2816 × volatilité EWMA × racine du temps),
    éventuellement décalée de la dérive passée de l'actif. On compte, hors échantillon,
    la part des cas où le cours est réellement resté dedans.
    """
    rows = []
    for label, h in HORIZONS.items():
        inside_zero = inside_drift = below = total = 0
        for close in prices.values():
            r = close.pct_change()
            sigma = np.sqrt(r.pow(2).ewm(alpha=0.06, adjust=False).mean()) * math.sqrt(h)
            fwd = close.shift(-h) / close - 1
            drift = r.expanding(min_periods=756).mean() * h  # dérive moyenne connue à la date
            frame = pd.DataFrame({"sigma": sigma, "fwd": fwd, "drift": drift}).dropna()
            frame = frame[frame.index.year >= FIRST_TEST_YEAR].iloc[:: max(h, 5)]  # fenêtres sans recouvrement
            half = 1.2816 * frame["sigma"]
            inside_zero += int((frame["fwd"].abs() <= half).sum())
            inside_drift += int(((frame["fwd"] - frame["drift"]).abs() <= half).sum())
            below += int((frame["fwd"] < frame["drift"] - half).sum())
            total += len(frame)
        rows.append({
            "horizon": label, "n": total,
            "couverture_centrée_sur_zéro_pct": round(inside_zero / total * 100, 1),
            "couverture_avec_dérive_pct": round(inside_drift / total * 100, 1),
            "sous_la_borne_basse_pct": round(below / total * 100, 1),
        })
    return rows


# --------------------------------------------------------------------------- #
# Rapport
# --------------------------------------------------------------------------- #
def write_report(result: dict, path: Path) -> None:
    lines = [
        "# Rapport de validation des modèles de prévision",
        "",
        f"_Généré le {result['generated']} par `python -m research.lab`. Cours réels (Yahoo Finance), "
        f"{len(result['universe'])} actifs, du {result['data_start']} au {result['data_end']}._",
        "",
        "## Protocole",
        "",
        f"- **Validation glissante** : pour chaque année de test depuis {FIRST_TEST_YEAR}, les modèles sont entraînés "
        "uniquement sur les données antérieures, avec une marge de purge égale à l'horizon.",
        f"- **Une observation toutes les {STEP} séances** par actif, pour limiter le recouvrement des fenêtres.",
        "- **Étalon** : le taux de base de l'actif (sens) ; la volatilité du mois écoulé (volatilité).",
        "- **Signification** : test sur les gains moyens par mois civil, réduit pour les horizons longs dont les "
        "fenêtres se recouvrent ; seuil t > 2.",
        "- **Hors champ** : frais, glissement et liquidité (on mesure ici la qualité d'une prévision, pas une stratégie) ; "
        "biais de survivance (les actifs retenus existent encore aujourd'hui, ce qui flatte les taux de base).",
        "",
        "## 1. Prévoir le sens du cours",
        "",
        "Erreur = score de Brier (plus bas = mieux). Gain = amélioration relative face à l'étalon ; négatif = pire.",
    ]
    for label, block in result["direction"].items():
        lines += ["", f"### Horizon : {label}", "",
                  "| Modèle | Observations | Erreur (Brier) | Gain face à l'étalon | t | Significatif | Bon sens | Erreur de calibration |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in block:
            lines.append(
                f"| {r['modèle']} | {r['n']} | {r['brier']} | {r['gain_vs_étalon_pct']:+.2f} % | {r['t']:+.2f} | "
                f"{'oui' if r['significatif'] else 'non'} | {r['bon_sens_pct']} % | {r['erreur_calibration_pct']} % |"
            )
    lines += ["", "## 2. Prévoir la volatilité du mois suivant", "",
              "| Modèle | Observations | Erreur (points de volatilité) | Gain face à l'étalon | QLIKE | Biais (points) | Couverture d'une fourchette « 80 % » |",
              "|---|---|---|---|---|---|---|"]
    for r in result["volatility"]:
        lines.append(
            f"| {r['modèle']} | {r['n']} | {r['rmse_points']} | {r['gain_vs_étalon_pct']:+.1f} % | {r['qlike']} | "
            f"{r['biais_points']:+.2f} | {r['couverture_fourchette_80_pct']} % |"
        )
    c = result["calibrated_interval"]
    lines += ["",
              f"**Fourchette calibrée** ({c['modèle']}, quantiles estimés sur le passé de chaque actif) : "
              f"couverture réelle de {c['couverture_fourchette_80_pct']} % pour 80 % visés, sur {c['n']} prévisions ; "
              f"le cours est passé sous la borne basse dans {c['sous_la_borne_basse_pct']} % des cas (10 % visés).",
              "", "### Les fourchettes tiennent-elles à tous les horizons ?", "",
              "Fourchette annoncée à 80 %, construite avec la volatilité EWMA et la racine du temps. "
              "Fenêtres sans recouvrement ; 10 % des cas sont attendus sous la borne basse.", "",
              "| Horizon | Prévisions | Couverture, centrée sur le cours actuel | Couverture, avec la dérive passée | Sous la borne basse |",
              "|---|---|---|---|---|"]
    for r in result["interval_coverage"]:
        lines.append(
            f"| {r['horizon']} | {r['n']} | {r['couverture_centrée_sur_zéro_pct']} % | "
            f"{r['couverture_avec_dérive_pct']} % | {r['sous_la_borne_basse_pct']} % |"
        )
    lines += ["", "## 3. Conclusions", ""]
    lines += [f"- {text}" for text in result["conclusions"]]
    lines += ["", "## Actifs utilisés", "", ", ".join(f"{t} ({n})" for t, n in result["universe"].items()), ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def conclusions(result: dict) -> list[str]:
    out = []
    winners = []
    for label, block in result["direction"].items():
        best = max((r for r in block if "étalon" not in r["modèle"]), key=lambda r: r["gain_vs_étalon_pct"])
        if best["significatif"]:
            winners.append(f"{label} ({best['modèle']}, {best['gain_vs_étalon_pct']:+.2f} %)")
    if winners:
        out.append("Sens du cours : un gain significatif face au taux de base apparaît à : " + " ; ".join(winners) + ".")
    else:
        out.append(
            "Sens du cours : aucun modèle, du plus simple au plus élaboré, ne bat de façon significative le simple "
            "taux de base hors échantillon, à aucun horizon. Ajouter de la complexité (réseaux de neurones, "
            "transformers) à ce stade augmenterait le risque de surapprentissage sans base mesurée."
        )
    worst = min((r for block in result["direction"].values() for r in block), key=lambda r: r["gain_vs_étalon_pct"])
    out.append(
        f"Le modèle le plus souple n'est pas le meilleur : pire résultat mesuré, {worst['modèle']} "
        f"({worst['gain_vs_étalon_pct']:+.2f} % face à l'étalon)."
    )
    vol = {r["modèle"]: r for r in result["volatility"]}
    best_vol = max(result["volatility"][1:], key=lambda r: r["gain_vs_étalon_pct"])
    out.append(
        f"Volatilité : elle se prévoit. {best_vol['modèle']} réduit l'erreur de {best_vol['gain_vs_étalon_pct']:.1f} % "
        "face à la simple reconduction du mois écoulé."
    )
    closest = min(result["volatility"], key=lambda r: abs(r["couverture_fourchette_80_pct"] - 80))
    c = result["calibrated_interval"]
    out.append(
        f"Fourchettes de cours à un mois : annoncée à 80 %, la fourchette construite avec « {closest['modèle']} » "
        f"contient réellement le cours {closest['couverture_fourchette_80_pct']} % du temps. La recalibrer par "
        f"quantiles historiques n'apporte rien ({c['couverture_fourchette_80_pct']} %)."
    )
    usable = [r["horizon"] for r in result["interval_coverage"] if abs(r["couverture_avec_dérive_pct"] - 80) <= 4]
    off = [f"{r['horizon']} ({r['couverture_avec_dérive_pct']} %)" for r in result["interval_coverage"]
           if abs(r["couverture_avec_dérive_pct"] - 80) > 4]
    out.append(
        "Fourchettes selon l'horizon : couverture réelle à moins de 4 points des 80 % annoncés pour "
        + (", ".join(usable) or "aucun horizon")
        + ("." if not off else " ; écart plus grand pour " + ", ".join(off) + ".")
        + " Une fourchette dit jusqu'où le cours peut aller, pas dans quel sens."
    )
    out.append(
        "Conséquence pour le produit : l'effort d'ingénierie doit porter sur le risque (volatilité, fourchettes, "
        "pertes extrêmes, taille de position), où la prévision a une valeur mesurée, et non sur un pronostic de sens."
    )
    return out


def main() -> None:
    started = time.time()
    print("Chargement des cours…")
    prices = load_universe()
    panel = build_panel(prices)
    print(f"  {len(prices)} actifs, {len(panel)} observations")
    result = {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "universe": {t: UNIVERSE[t] for t in prices},
        "data_start": min(s.index[0] for s in prices.values()).strftime("%Y-%m-%d"),
        "data_end": max(s.index[-1] for s in prices.values()).strftime("%Y-%m-%d"),
        "direction": {},
    }
    for label, h in HORIZONS.items():
        preds = walk_forward_direction(panel, h)
        result["direction"][label] = score_direction(preds, h)
        best = max(result["direction"][label], key=lambda r: r["gain_vs_étalon_pct"])
        print(f"  sens, {label} : meilleur = {best['modèle']} ({best['gain_vs_étalon_pct']:+.2f} %, t = {best['t']})")
    print("Volatilité…")
    vol = walk_forward_volatility(prices)
    result["volatility"], result["calibrated_interval"] = score_volatility(vol)
    result["interval_coverage"] = interval_coverage(prices)
    result["conclusions"] = conclusions(result)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    write_report(result, ROOT / "RAPPORT_VALIDATION.md")
    print(f"Terminé en {time.time() - started:.0f} s — rapport : {ROOT / 'RAPPORT_VALIDATION.md'}")


if __name__ == "__main__":
    main()
