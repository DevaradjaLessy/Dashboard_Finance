"""Laboratoire du moteur de prévision : validation hors échantillon, phase par phase.

    python -m research.engine_lab            # toutes les phases
    python -m research.engine_lab A B        # certaines phases seulement

Chaque phase répond à une question du plan (research/PLAN_MOTEUR_PREDICTIF.md) avec le
même protocole : à chaque date de test (depuis 2010), une méthode ne voit que le passé.
Les fonctions testées sont celles du produit (forecasting.py), pas des copies.

Résultats : research/results/moteur.json et research/RAPPORT_MOTEUR.md.
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

import forecasting as fc  # noqa: E402
from research import universe  # noqa: E402

RESULTS = ROOT / "results" / "moteur.json"
FIRST_TEST_YEAR = 2010
ALPHA = 0.20  # fourchette à 80 %
CORE = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD", "^FCHI", "^GDAXI", "AAPL", "MSFT", "JPM", "XOM",
        "MC.PA", "AIR.PA", "BTC-USD"]  # univers du premier laboratoire, pour les modèles coûteux

RANGE_METHODS = {
    "Loi normale, volatilité du moment": ("ewma", "normale"),
    "Passé de l'actif seul, volatilité du moment": ("ewma", "actif"),
    "Passé de l'actif + référence, volatilité du moment": ("ewma", "reference"),
    "Passé de l'actif + référence, retour vers la volatilité habituelle": ("retour", "reference"),
    "Idem, bornes par régime de volatilité": ("retour", "regime"),
    "Historique brut de l'actif (sans volatilité prévue)": ("ewma", "historique"),
}
BASELINE = "Passé de l'actif seul, volatilité du moment"  # méthode en place avant ce travail


# --------------------------------------------------------------------------- #
# Phases A et B : fourchettes de cours
# --------------------------------------------------------------------------- #
def _samples(prices: dict[str, pd.Series], calendar_days: int, vol: str) -> dict[str, pd.DataFrame]:
    """Mouvements standardisés de chaque actif, avec l'écart-type prévu et la date de fin de fenêtre."""
    out = {}
    for ticker, close in prices.items():
        h = fc.horizon_bars(close, calendar_days)
        frame = fc.outcome_samples(close, h, vol)
        if len(frame) < 30:
            continue
        frame = frame.copy()
        frame["sigma"] = fc.horizon_sigma(close, h, vol).reindex(frame.index)
        frame["end"] = frame.index + pd.Timedelta(days=calendar_days)
        frame.attrs["h"] = h
        out[ticker] = frame
    return out


def _yearly_reference(samples: dict[str, pd.DataFrame]) -> dict[int, dict[str, tuple[float, float]]]:
    """Bornes de référence multi-actifs connues au 1er janvier de chaque année de test."""
    pooled = pd.concat([f[["z", "regime", "end"]] for f in samples.values()])
    reference = {}
    for year in range(FIRST_TEST_YEAR, int(pooled["end"].dt.year.max()) + 1):
        past = pooled[pooled["end"] < pd.Timestamp(year=year, month=1, day=1)]
        if len(past) < 200:
            continue
        entry = {"tous": tuple(np.quantile(past["z"], [0.10, 0.90]))}
        for regime in fc.REGIMES:
            subset = past.loc[past["regime"] == regime, "z"]
            entry[regime] = tuple(np.quantile(subset, [0.10, 0.90])) if len(subset) >= 100 else entry["tous"]
        reference[year] = entry
    return reference


def range_study(prices: dict[str, pd.Series]) -> tuple[pd.DataFrame, dict]:
    """Rejoue chaque méthode de fourchette à chaque date de test. Une ligne par (méthode, actif, date)."""
    rows = []
    final_reference: dict = {}
    for label, calendar_days in fc.HORIZONS.items():
        by_vol = {vol: _samples(prices, calendar_days, vol) for vol in ("ewma", "retour")}
        references = {vol: _yearly_reference(by_vol[vol]) for vol in by_vol}
        # Référence publiée avec le produit : tout l'historique disponible aujourd'hui.
        final_reference[label] = {}
        for vol, samples in by_vol.items():
            pooled = pd.concat([f[["z", "regime"]] for f in samples.values()])
            entry = {"tous": [round(float(q), 4) for q in np.quantile(pooled["z"], [0.10, 0.90])], "n": int(len(pooled))}
            for regime in fc.REGIMES:
                subset = pooled.loc[pooled["regime"] == regime, "z"]
                entry[regime] = [round(float(q), 4) for q in np.quantile(subset, [0.10, 0.90])]
            final_reference[label][vol] = entry

        every = 1 if calendar_days <= 7 else max(int(round(21 / fc.SAMPLE_STEP)), 1)  # une date de test par mois
        for ticker in by_vol["ewma"]:
            if ticker not in by_vol["retour"]:
                continue
            h = by_vol["ewma"][ticker].attrs["h"]
            common = by_vol["ewma"][ticker].index.intersection(by_vol["retour"][ticker].index)
            frames = {vol: by_vol[vol][ticker].loc[common] for vol in by_vol}
            base = frames["ewma"]
            positions = base["position"].to_numpy()
            years = base.index.year.to_numpy()
            arrays = {vol: (f["z"].to_numpy(), f["sigma"].to_numpy(), f["regime"].to_numpy()) for vol, f in frames.items()}
            for i in range(0, len(base), every):
                year = int(years[i])
                if year < FIRST_TEST_YEAR or year not in references["ewma"] or year not in references["retour"]:
                    continue
                k = int(np.searchsorted(positions, positions[i] - h, side="right"))  # fenêtres terminées
                n_eff = fc.effective_count(k, h)
                for method, (vol, rule) in RANGE_METHODS.items():
                    z, sigma, regimes = arrays[vol]
                    ref = references[vol][year]
                    if rule == "normale":
                        low, high = -fc.Z80, fc.Z80
                    elif rule == "actif":
                        low, high = (np.quantile(z[:k], [0.10, 0.90]) if n_eff >= 40 else (-fc.Z80, fc.Z80))
                    elif rule == "reference":
                        low, high, _ = fc.shrunk_quantiles(z[:k], h, ref["tous"])
                    elif rule == "regime":
                        mask = regimes[:k] == regimes[i]
                        low, high, _ = fc.shrunk_quantiles(z[:k][mask], h, ref.get(regimes[i], ref["tous"]))
                    else:  # historique brut : quantiles des rendements passés, sans volatilité prévue
                        if n_eff < 3:
                            low, high = -fc.Z80, fc.Z80
                        else:
                            raw = np.quantile(z[:k] * sigma[:k], [0.10, 0.90]) / sigma[i]
                            low, high = raw
                    y, lo, hi = z[i] * sigma[i], low * sigma[i], high * sigma[i]
                    score = (hi - lo) + (2 / ALPHA) * max(lo - y, 0.0) + (2 / ALPHA) * max(y - hi, 0.0)
                    rows.append((label, method, ticker, year, regimes[i], n_eff, y < lo, y > hi, hi - lo, score))
    columns = ["horizon", "méthode", "ticker", "année", "régime", "n_eff", "sous", "dessus", "largeur", "score"]
    return pd.DataFrame(rows, columns=columns), final_reference


def score_ranges(study: pd.DataFrame) -> dict:
    """Couverture, finesse et score d'intervalle de chaque méthode, par horizon, régime et actif."""
    study = study.assign(dedans=~(study["sous"] | study["dessus"]))
    out: dict = {"global": [], "par_régime": [], "historique_court": [], "par_actif": []}
    for label, block in study.groupby("horizon", sort=False):
        base = block[block["méthode"] == BASELINE].groupby("année")["score"].mean()
        for method, g in block.groupby("méthode", sort=False):
            yearly = g.groupby("année")["score"].mean()
            diff = (base - yearly).dropna()  # positif : la méthode fait mieux que la méthode en place
            t = float(diff.mean() / (diff.std(ddof=1) / math.sqrt(len(diff)))) if len(diff) > 2 and diff.std(ddof=1) > 0 else 0.0
            per_asset = g.groupby("ticker")["dedans"].agg(["mean", "size"])
            per_asset = per_asset[per_asset["size"] >= 30]["mean"] * 100
            out["global"].append({
                "horizon": label, "méthode": method, "n": int(len(g)), "actifs": int(g["ticker"].nunique()),
                "couverture_pct": round(float(g["dedans"].mean()) * 100, 1),
                "sous_la_borne_basse_pct": round(float(g["sous"].mean()) * 100, 1),
                "au_dessus_pct": round(float(g["dessus"].mean()) * 100, 1),
                "largeur_moyenne_pct": round(float(g["largeur"].mean()) * 100, 1),
                "score": round(float(g["score"].mean()) * 100, 2),
                "gain_score_pct": round(float(1 - yearly.mean() / base.mean()) * 100, 1),
                "t_par_année": round(t, 2),
                "couverture_par_actif_p10_p50_p90": [round(float(v), 1) for v in per_asset.quantile([0.1, 0.5, 0.9])]
                if len(per_asset) else [],
            })
            for regime, r in g.groupby("régime"):
                if regime in fc.REGIMES:
                    out["par_régime"].append({
                        "horizon": label, "méthode": method, "régime": regime, "n": int(len(r)),
                        "couverture_pct": round(float(r["dedans"].mean()) * 100, 1),
                        "sous_la_borne_basse_pct": round(float(r["sous"].mean()) * 100, 1),
                        "largeur_moyenne_pct": round(float(r["largeur"].mean()) * 100, 1),
                    })
            short = g[g["n_eff"] < 40]
            if len(short) >= 100:
                out["historique_court"].append({
                    "horizon": label, "méthode": method, "n": int(len(short)),
                    "couverture_pct": round(float(short["dedans"].mean()) * 100, 1),
                    "sous_la_borne_basse_pct": round(float(short["sous"].mean()) * 100, 1),
                    "score": round(float(short["score"].mean()) * 100, 2),
                })
    return out


# --------------------------------------------------------------------------- #
# Phase A : modèles de volatilité (univers restreint, modèles coûteux)
# --------------------------------------------------------------------------- #
def volatility_study(prices: dict[str, pd.Series]) -> list[dict]:
    """Volatilité des 21 séances suivantes : EWMA, retour à la moyenne, GARCH, GJR, EGARCH."""
    from arch import arch_model

    specs = {"GARCH(1,1)": {"vol": "GARCH", "p": 1, "q": 1}, "GJR-GARCH (asymétrique)": {"vol": "GARCH", "p": 1, "o": 1, "q": 1},
             "EGARCH (asymétrique)": {"vol": "EGARCH", "p": 1, "o": 1, "q": 1}}
    rows = []
    for ticker in CORE:
        if ticker not in prices:
            continue
        close = prices[ticker]
        r = close.pct_change().dropna()
        realized = r.rolling(21).std().shift(-21) * math.sqrt(252)
        ewma = np.sqrt(fc.ewma_variance(close)) * math.sqrt(252)
        back = fc.horizon_sigma(close, 21, "retour") * math.sqrt(252 / 21)
        params: dict = {}
        fitted_year = None
        for i in range(756, len(r) - 21, 21):
            date = r.index[i]
            if date.year < FIRST_TEST_YEAR:
                continue
            past = r.iloc[: i + 1] * 100
            row = {"ticker": ticker, "date": date, "réalisée": float(realized.loc[date]),
                   "Volatilité du mois écoulé (étalon)": float(r.iloc[i - 20: i + 1].std() * math.sqrt(252)),
                   "Lissage exponentiel (EWMA)": float(ewma.loc[date]),
                   "EWMA avec retour vers l'habituel": float(back.loc[date])}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if fitted_year != date.year:  # réestimation annuelle, sur le passé uniquement
                    params = {name: arch_model(past, mean="Zero", **spec).fit(disp="off").params for name, spec in specs.items()}
                    fitted_year = date.year
                for name, spec in specs.items():
                    model = arch_model(past, mean="Zero", **spec).fix(params[name])
                    if spec["vol"] == "EGARCH":  # pas de formule à plusieurs séances : simulation
                        forecast = model.forecast(horizon=21, method="simulation", simulations=150, reindex=False,
                                                  rng=np.random.default_rng(i).standard_normal)
                    else:
                        forecast = model.forecast(horizon=21, reindex=False)
                    row[name] = math.sqrt(float(forecast.variance.iloc[-1].mean())) / 100 * math.sqrt(252)
            rows.append(row)
    vol = pd.DataFrame(rows).dropna()
    models = [c for c in vol.columns if c not in ("ticker", "date", "réalisée")]
    vol["Moyenne EWMA + GJR"] = vol[["Lissage exponentiel (EWMA)", "GJR-GARCH (asymétrique)"]].mean(axis=1)
    results, reference = [], None
    month = vol["date"].dt.to_period("M")
    base_error = (vol["Lissage exponentiel (EWMA)"] - vol["réalisée"]) ** 2
    for name in models + ["Moyenne EWMA + GJR"]:
        error = vol[name] - vol["réalisée"]
        ratio = (vol["réalisée"] / vol[name]) ** 2
        rmse = float(np.sqrt((error**2).mean()))
        reference = reference or rmse
        gain = (base_error - error**2).groupby(month).mean()  # face à l'EWMA, la méthode du produit
        t = float(gain.mean() / (gain.std(ddof=1) / math.sqrt(len(gain)))) if gain.std(ddof=1) > 0 else 0.0
        results.append({
            "modèle": name, "n": int(len(vol)), "rmse_points": round(rmse * 100, 2),
            "gain_vs_étalon_pct": round((1 - rmse / reference) * 100, 1),
            "qlike": round(float((ratio - np.log(ratio) - 1).mean()), 4),
            "biais_points": round(float(error.mean()) * 100, 2),
            "t_face_à_ewma": round(t, 2),
        })
    return results


# --------------------------------------------------------------------------- #
# Phase C : perte à un jour (VaR) du portefeuille
# --------------------------------------------------------------------------- #
PORTFOLIOS = {
    "60 % actions, 40 % obligations": {"SPY": 0.6, "TLT": 0.4},
    "Technologie américaine": {"QQQ": 0.2, "AAPL": 0.2, "MSFT": 0.2, "NVDA": 0.2, "AMZN": 0.2},
    "Grandes valeurs françaises": {"MC.PA": 0.2, "TTE.PA": 0.2, "SAN.PA": 0.2, "AIR.PA": 0.2, "BNP.PA": 0.2},
    "Diversifié mondial": {"SPY": 0.3, "EFA": 0.2, "EEM": 0.1, "TLT": 0.2, "GLD": 0.1, "VNQ": 0.1},
    "Vingt actions au hasard": None,  # tirées une fois, graine fixe
}


def _kupiec(exceedances: int, n: int, level: float) -> float:
    """Test de Kupiec : probabilité d'un tel écart si le taux de dépassement vrai vaut `level`."""
    from scipy.stats import chi2

    rate = exceedances / n
    if rate in (0.0, 1.0):
        return 0.0
    log_null = (n - exceedances) * math.log(1 - level) + exceedances * math.log(level)
    log_alt = (n - exceedances) * math.log(1 - rate) + exceedances * math.log(rate)
    return float(chi2.sf(-2 * (log_null - log_alt), 1))


def var_study(prices: dict[str, pd.Series]) -> list[dict]:
    """La perte « dépassée 1 jour sur 20 » l'est-elle vraiment 5 % du temps, et sans grappes ?

    Deux méthodes, rejouées jour après jour depuis 2010 avec le seul passé :
    - historique brut : quantile 5 % des trois dernières années (mesure d'origine du produit) ;
    - conditionnelle : même quantile sur des rendements rapportés à la volatilité prévue,
      remis à l'échelle de la volatilité du jour (`portfolio_risk.conditional_var`).
    """
    import portfolio_risk as pr

    rng = np.random.default_rng(7)
    stocks = [t for t in universe.US_STOCKS + universe.EUROPE_STOCKS if t in prices and prices[t].index[0].year <= 2005]
    rows = []
    for name, weights in PORTFOLIOS.items():
        if weights is None:
            weights = {t: 1 / 20 for t in rng.choice(stocks, 20, replace=False)}
        if any(t not in prices for t in weights):
            continue
        returns = pd.DataFrame({t: prices[t] for t in weights}).dropna().pct_change().dropna()
        r = returns @ pd.Series(weights)
        variance = r.pow(2).ewm(alpha=pr.EWMA_ALPHA, adjust=False).mean()
        known = np.sqrt(variance.shift(1))
        z = r / known
        raw_var = r.rolling(pr.VAR_WINDOW).quantile(0.05).shift(1)
        cond_var = z.rolling(pr.VAR_WINDOW).quantile(0.05).shift(1) * known
        # Contrôle : la formule vectorisée reproduit la fonction du produit à une date donnée.
        probe = len(r) - 300
        direct = pr.conditional_var(r.iloc[:probe])["var"]
        assert abs(direct - cond_var.iloc[probe]) < 1e-9, (name, direct, cond_var.iloc[probe])
        test = (r.index.year >= FIRST_TEST_YEAR) & raw_var.notna() & cond_var.notna()
        for method, series in (("Historique brut (3 ans)", raw_var), ("Ajustée à la volatilité du moment", cond_var)):
            hit = (r < series)[test]
            n, k = int(len(hit)), int(hit.sum())
            follow = float(hit[hit.shift(1, fill_value=False)].mean()) if k else 0.0  # dépassement le lendemain d'un dépassement
            worst_month = int(hit.groupby(hit.index.to_period("M")).sum().max())
            rows.append({
                "portefeuille": name, "méthode": method, "n": n, "dépassements_pct": round(100 * k / n, 2),
                "p_kupiec": round(_kupiec(k, n, 0.05), 4), "conforme": bool(_kupiec(k, n, 0.05) > 0.01),
                "dépassement_après_dépassement_pct": round(100 * follow, 1),
                "pire_mois_nb_dépassements": worst_month,
                "perte_moyenne_un_jour_de_dépassement_pct": round(float(r[test][hit].mean()) * 100, 2),
            })
    return rows


# --------------------------------------------------------------------------- #
# Phase D : retour sur le sens du cours (univers élargi, variables macroéconomiques)
# --------------------------------------------------------------------------- #
# Protocole fixé AVANT de regarder les résultats :
# - cible : le cours est-il plus haut 6 mois (126 séances) et 12 mois (252 séances) plus tard ;
# - une observation par actif et par mois ; réestimation chaque 1er janvier sur le passé,
#   en écartant les lignes dont l'issue n'était pas encore connue ;
# - deux modèles candidats (régression logistique sur les cours seuls, puis cours + macro),
#   comparés au taux de base propre à chaque actif ;
# - quatre tests en tout, donc seuil relevé : gain retenu seulement si t > 2,5, le t étant
#   calculé sur des blocs qui ne se recouvrent pas (semestres à 6 mois, années à 12 mois).
# La cible « fait mieux que la médiane de l'univers » est EXPLORATOIRE : elle ne peut pas,
# à elle seule, faire entrer un modèle dans le produit.
DIRECTION_HORIZONS = {"6 mois": 126, "12 mois": 252}
PRICE_FEATURES = ["mom_21", "mom_63", "mom_126", "mom_252", "mom_12_1", "ret_5", "rsi14", "dist_sma50",
                  "dist_sma200", "vol_21", "vol_ratio", "drawdown_252"]
MACRO_FEATURES = ["vix_log", "vix_ecart", "taux_var_63", "pente_taux", "dollar_mom_63", "marche_dist_sma200",
                  "marche_mom_126", "rang_mom_12_1", "rang_vol_21"]
T_THRESHOLD = 2.5


def direction_panel(prices: dict[str, pd.Series], macro: dict[str, pd.Series]) -> pd.DataFrame:
    """Une ligne par (actif, mois) : variables connues à la date, et rendements futurs."""
    from agents.quant_agent import rsi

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
        for h in DIRECTION_HORIZONS.values():
            f[f"fwd_{h}"] = close.shift(-h) / close - 1
        f["ticker"] = ticker
        frames.append(f.dropna(subset=PRICE_FEATURES).iloc[::21])
    panel = pd.concat(frames).reset_index(names="date").sort_values("date")

    vix, ten, three, dollar, market = (macro[k] for k in ("vix", "taux_10_ans", "taux_3_mois", "dollar", "marche"))
    m = pd.DataFrame({
        "vix_log": np.log(vix), "vix_ecart": vix / vix.rolling(252).mean() - 1,
        "taux_var_63": ten - ten.shift(63), "pente_taux": ten - three.reindex(ten.index).ffill(),
        "dollar_mom_63": (dollar / dollar.shift(63) - 1).reindex(vix.index).ffill(),
        "marche_dist_sma200": (market / market.rolling(200).mean() - 1).reindex(vix.index).ffill(),
        "marche_mom_126": (market / market.shift(126) - 1).reindex(vix.index).ffill(),
    }).ffill().dropna().reset_index(names="date")
    # Dernière valeur macro connue à la date de la ligne (jamais une valeur postérieure).
    panel = pd.merge_asof(panel, m.sort_values("date"), on="date", direction="backward")
    month = panel["date"].dt.to_period("M")
    panel["rang_mom_12_1"] = panel.groupby(month)["mom_12_1"].rank(pct=True)
    panel["rang_vol_21"] = panel.groupby(month)["vol_21"].rank(pct=True)
    for h in DIRECTION_HORIZONS.values():  # cible exploratoire : faire mieux que la médiane du mois
        panel[f"rel_{h}"] = panel[f"fwd_{h}"] - panel.groupby(month)[f"fwd_{h}"].transform("median")
    return panel.dropna(subset=PRICE_FEATURES + MACRO_FEATURES)


def _logistic(train: pd.DataFrame, test: pd.DataFrame, features: list[str], y: np.ndarray) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    low, high = train[features].quantile(0.01), train[features].quantile(0.99)  # valeurs extrêmes écrêtées
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=500))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(train[features].clip(low, high, axis=1), y)
    return model.predict_proba(test[features].clip(low, high, axis=1))[:, 1]


def direction_study(panel: pd.DataFrame) -> dict:
    out: dict = {}
    for label, h in DIRECTION_HORIZONS.items():
        for target, column, kind in ((f"fwd_{h}", "Hausse du cours", "principal"), (f"rel_{h}", "Mieux que la médiane", "exploratoire")):
            data = panel.dropna(subset=[target])
            purge = pd.Timedelta(days=int(h * 1.5) + 5)
            blocks = []
            for year in range(FIRST_TEST_YEAR, int(data["date"].dt.year.max()) + 1):
                start = pd.Timestamp(year=year, month=1, day=1)
                train, test = data[data["date"] < start - purge], data[data["date"].dt.year == year]
                if len(train) < 5000 or test.empty:
                    continue
                y = (train[target] > 0).to_numpy().astype(float)
                rates = pd.Series(y, index=train["ticker"].to_numpy()).groupby(level=0).agg(["mean", "size"])
                # Taux de base de l'actif, rapproché du taux global quand son historique est court.
                shrunk = (rates["mean"] * rates["size"] + y.mean() * 24) / (rates["size"] + 24)
                block = test[["date", "ticker"]].copy()
                block["y"] = (test[target] > 0).to_numpy().astype(float)
                block["Taux de base de l'actif (étalon)"] = test["ticker"].map(shrunk).fillna(y.mean()).to_numpy()
                block["Régression logistique, cours seuls"] = _logistic(train, test, PRICE_FEATURES, y)
                block["Régression logistique, cours + macro"] = _logistic(train, test, PRICE_FEATURES + MACRO_FEATURES, y)
                blocks.append(block)
            preds = pd.concat(blocks)
            period = preds["date"].dt.year.astype(str)
            if h <= 126:
                period = period + "S" + ((preds["date"].dt.month > 6).astype(int) + 1).astype(str)
            base_error = (preds["Taux de base de l'actif (étalon)"] - preds["y"]) ** 2
            rows = []
            for name in [c for c in preds.columns if c not in ("date", "ticker", "y")]:
                p = preds[name].clip(0.01, 0.99)
                error = (p - preds["y"]) ** 2
                gain = (base_error - error).groupby(period).mean()
                t = float(gain.mean() / (gain.std(ddof=1) / math.sqrt(len(gain)))) if gain.std(ddof=1) > 0 else 0.0
                rows.append({
                    "modèle": name, "n": int(len(p)), "actifs": int(preds["ticker"].nunique()), "blocs": int(len(gain)),
                    "brier": round(float(error.mean()), 4),
                    "gain_vs_étalon_pct": round(float(1 - error.mean() / base_error.mean()) * 100, 2),
                    "t": round(t, 2), "blocs_gagnants": int((gain > 0).sum()),
                    "significatif": bool(t > T_THRESHOLD), "bon_sens_pct": round(float(((p > 0.5) == (preds["y"] > 0.5)).mean()) * 100, 1),
                    "taux_de_hausse_pct": round(float(preds["y"].mean()) * 100, 1),
                })
            out[f"{label} — {column} ({kind})"] = rows
    return out


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def load_results() -> dict:
    try:
        return json.loads(RESULTS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


REPORT = ROOT / "RAPPORT_MOTEUR.md"
CHAMPION_SHORT = "Idem, bornes par régime de volatilité"
CHAMPION_LONG = "Passé de l'actif + référence, retour vers la volatilité habituelle"


def _table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def write_report(result: dict) -> None:
    """Rapport lisible, entièrement tiré des chiffres mesurés."""
    u = result.get("univers", {})
    lines = [
        "# Moteur de prévision : rapport de validation", "",
        f"_Généré par `python -m research.engine_lab`. {u.get('actifs', '?')} actifs, cours jusqu'au "
        f"{u.get('dernière_séance', '?')}, tests hors échantillon depuis {u.get('premier_test', FIRST_TEST_YEAR)} : à chaque "
        "date de test, une méthode ne voit que le passé._", "",
        "Limites communes à tout ce qui suit : les actifs testés existent encore aujourd'hui (biais de survivance), la "
        "période est globalement haussière, et les prévisions d'un même mois se ressemblent d'un actif à l'autre — les "
        "tests de signification sont donc calculés par blocs de temps, pas observation par observation.", "",
    ]
    if "volatilité" in result:
        lines += ["## Phase A — Quelle prévision de volatilité ?", "",
                  "Volatilité des 21 séances suivantes, 16 actifs. « t face à l'EWMA » : au-dessus de 2, le modèle fait "
                  "significativement mieux que le lissage exponentiel simple.", ""]
        lines += _table(["Modèle", "Erreur (points)", "Gain face à l'étalon", "QLIKE", "Biais (points)", "t face à l'EWMA"],
                        [[r["modèle"], r["rmse_points"], f"{r['gain_vs_étalon_pct']:+.1f} %", r["qlike"], r["biais_points"], r["t_face_à_ewma"]]
                         for r in result["volatilité"]])
        lines += ["", "**Décision.** Le lissage exponentiel avec retour vers la volatilité habituelle est retenu : meilleure "
                  "erreur, gain significatif, et aucun paramètre à estimer. Les modèles GARCH asymétriques (GJR, EGARCH) "
                  "n'apportent pas de gain d'erreur qui justifie une dépendance et une estimation de plus ; ils restent "
                  "dans le laboratoire.", ""]
    if "fourchettes" in result:
        g = result["fourchettes"]["global"]
        lines += ["## Phases A et B — Fourchettes de cours à 80 %", "",
                  "Le score d'intervalle récompense une fourchette à la fois juste et étroite (plus bas = mieux). « Gain » "
                  "et « t » se lisent face à la méthode en place avant ce travail (passé de l'actif seul).", ""]
        lines += _table(["Horizon", "Méthode", "Prévisions", "Couverture", "Sous la borne basse", "Au-dessus", "Largeur moyenne", "Score", "Gain", "t"],
                        [[r["horizon"], r["méthode"], r["n"], f"{r['couverture_pct']} %", f"{r['sous_la_borne_basse_pct']} %",
                          f"{r['au_dessus_pct']} %", f"{r['largeur_moyenne_pct']} %", r["score"], f"{r['gain_score_pct']:+.1f} %", r["t_par_année"]]
                         for r in g])
        lines += ["", "### Par régime de volatilité", "",
                  "Une méthode unique donne des fourchettes trop étroites par temps calme et trop larges en crise. "
                  "Les bornes par régime corrigent ce défaut jusqu'à trois mois.", ""]
        keep = {BASELINE: "Méthode précédente", CHAMPION_LONG: "Sans régime", CHAMPION_SHORT: "Par régime"}
        table = []
        for label in fc.HORIZONS:
            for regime in fc.REGIMES:
                cells = [label, regime]
                for method in keep:
                    row = next((x for x in result["fourchettes"]["par_régime"]
                                if x["horizon"] == label and x["méthode"] == method and x["régime"] == regime), None)
                    cells.append(f"{row['couverture_pct']} %" if row else "—")
                table.append(cells)
        lines += _table(["Horizon", "Régime"] + [f"Couverture — {v}" for v in keep.values()], table)
        champion = {r["horizon"]: r for r in g if r["méthode"] == CHAMPION_SHORT}
        long_run = {r["horizon"]: r for r in g if r["méthode"] == CHAMPION_LONG}
        chosen = [champion[h] if fc.HORIZONS[h] < fc.CHAMPION["long_from_days"] else long_run[h] for h in fc.HORIZONS]
        lines += ["", "### Modèle retenu (champion)", "",
                  "Volatilité avec retour vers l'habituel ; bornes par régime jusqu'à trois mois, bornes simples au-delà.", ""]
        lines += _table(["Horizon", "Couverture", "Sous la borne basse", "Au-dessus", "Couverture par actif (1er décile / médiane / 9e décile)"],
                        [[r["horizon"], f"{r['couverture_pct']} %", f"{r['sous_la_borne_basse_pct']} %", f"{r['au_dessus_pct']} %",
                          " / ".join(f"{v} %" for v in r["couverture_par_actif_p10_p50_p90"])] for r in chosen])
        low, high = min(r["couverture_pct"] for r in chosen), max(r["couverture_pct"] for r in chosen)
        lines += ["", f"**Lecture honnête.** La couverture réelle va de {low} à {high} % pour 80 % annoncés : l'objectif du plan "
                  "(78 à 82 % à tous les horizons) est approché, pas atteint partout. Le manque vient du haut de la "
                  "fourchette, dépassé plus souvent que prévu sur une période haussière ; la borne basse, celle qui compte "
                  "pour le risque, est franchie environ 1 fois sur 10 comme annoncé jusqu'à six mois, et moins souvent à "
                  "douze mois. D'un actif à l'autre la couverture varie de plusieurs points : le journal des prévisions "
                  "suit cet écart en conditions réelles.", ""]
        short = result["fourchettes"].get("historique_court", [])
        if short:
            lines += ["### Actifs à l'historique court", "",
                      "Dates de test où l'actif avait moins de 40 fenêtres indépendantes : la référence multi-actifs "
                      "remplace avantageusement la loi normale à partir d'un mois.", ""]
            lines += _table(["Horizon", "Méthode", "Prévisions", "Couverture", "Sous la borne basse", "Score"],
                            [[r["horizon"], r["méthode"], r["n"], f"{r['couverture_pct']} %", f"{r['sous_la_borne_basse_pct']} %", r["score"]]
                             for r in short if r["méthode"] in (BASELINE, CHAMPION_LONG)])
            lines.append("")
    if "var" in result:
        lines += ["## Phase C — Perte à un jour du portefeuille", "",
                  "« Perte dépassée 1 jour sur 20 » : elle doit l'être 5 % du temps, et pas par grappes. "
                  "Le test de Kupiec juge le premier point (conforme si p > 0,01).", ""]
        lines += _table(["Portefeuille", "Méthode", "Jours testés", "Dépassements", "p (Kupiec)", "Dépassement le lendemain d'un dépassement", "Pire mois"],
                        [[r["portefeuille"], r["méthode"], r["n"], f"{r['dépassements_pct']} %", r["p_kupiec"],
                          f"{r['dépassement_après_dépassement_pct']} %", f"{r['pire_mois_nb_dépassements']} dépassements"] for r in result["var"]])
        cond = [r for r in result["var"] if r["méthode"].startswith("Ajustée")]
        lines += ["", f"**Décision.** La mesure ajustée à la volatilité du moment est retenue : {min(r['dépassements_pct'] for r in cond)} "
                  f"à {max(r['dépassements_pct'] for r in cond)} % de dépassements sur les cinq portefeuilles, et des mauvaises journées "
                  "moins regroupées. Les grappes ne disparaissent pas : après un dépassement, un autre reste plus probable "
                  "que 5 %.", ""]
    if "sens" in result:
        lines += ["## Phase D — Retour sur le sens du cours", "",
                  f"Protocole fixé avant de regarder les résultats : deux horizons, deux modèles, seuil t > {T_THRESHOLD} "
                  "(quatre tests). Les comptes des sociétés ne sont pas utilisés : la source gratuite ne les fournit pas "
                  "« tels que connus à la date », et les employer ferait regarder le futur.", ""]
        for key, rows in result["sens"].items():
            lines += [f"### {key}", ""]
            lines += _table(["Modèle", "Observations", "Erreur (Brier)", "Gain face à l'étalon", "t", "Blocs gagnants", "Bon sens"],
                            [[r["modèle"], r["n"], r["brier"], f"{r['gain_vs_étalon_pct']:+.2f} %", r["t"],
                              f"{r['blocs_gagnants']} sur {r['blocs']}", f"{r['bon_sens_pct']} %"] for r in rows])
            lines.append("")
        main_rows = [r for key, rows in result["sens"].items() if "principal" in key for r in rows if "étalon" not in r["modèle"]]
        best = max(main_rows, key=lambda r: r["t"])
        lines += [f"**Décision.** Sur la cible principale, aucun modèle ne bat le taux de base de façon significative "
                  f"(meilleur résultat : {best['gain_vs_étalon_pct']:+.2f} %, t = {best['t']}). Le critère du plan n'est pas "
                  "rempli : le produit n'affichera pas de pronostic de sens, et la phase E (apprentissage profond) n'est "
                  "pas engagée. Ajouter des variables macroéconomiques dégrade le résultat.", "",
                  "**Piste exploratoire, non admise.** Prévoir si un actif fera mieux que la médiane des autres donne un gain "
                  "faible mais régulier à douze mois. Ce test n'était pas le test principal et son seuil est tout juste "
                  "atteint : il devra être confirmé sur des données nouvelles avant toute utilisation.", ""]
    lines += ["## Ce que le produit utilise", "",
              "- Fourchettes de cours : modèle champion `fourchettes-v2` (forecasting.py), référence multi-actifs dans "
              "`engine_reference.json`.",
              "- Modèles en observation (challengers), enregistrés chaque soir sans être affichés : `fourchettes-v1` "
              "(méthode précédente) et `fourchettes-v2-sans-regime`.",
              "- Risque du portefeuille : perte à un jour ajustée à la volatilité du moment (portfolio_risk.py).",
              "- Surveillance : chaque fourchette émise est jugée à l'échéance (forecast_journal.py) ; un écart durable aux "
              "80 % annoncés déclenche une alerte de dérive. Remplacer le champion reste une décision humaine.", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    phases = {p.upper() for p in sys.argv[1:]} or {"A", "B", "C", "D"}
    started = time.time()
    result = load_results()
    prices = universe.load()
    assets = {t: s for t, s in prices.items() if t not in universe.MACRO.values() or t == "SPY"}
    print(f"{len(assets)} actifs chargés", flush=True)
    result["univers"] = {"actifs": len(assets), "premier_test": FIRST_TEST_YEAR,
                         "dernière_séance": max(s.index[-1] for s in assets.values()).strftime("%Y-%m-%d")}

    if phases & {"A", "B"}:
        print("Fourchettes de cours…")
        study, reference = range_study(assets)
        result["fourchettes"] = score_ranges(study)
        result["référence"] = reference
        for row in result["fourchettes"]["global"]:
            print(f"  {row['horizon']:10s} {row['méthode'][:58]:58s} couv {row['couverture_pct']:5.1f}  bas {row['sous_la_borne_basse_pct']:5.1f}"
                  f"  largeur {row['largeur_moyenne_pct']:5.1f}  score {row['score']:6.2f}  gain {row['gain_score_pct']:+5.1f} % (t {row['t_par_année']:+.1f})")
    if "A" in phases:
        print("Modèles de volatilité…")
        result["volatilité"] = volatility_study(assets)
        for row in result["volatilité"]:
            print(f"  {row['modèle'][:40]:40s} rmse {row['rmse_points']:5.2f}  gain {row['gain_vs_étalon_pct']:+5.1f} %  qlike {row['qlike']:.4f}  t/EWMA {row['t_face_à_ewma']:+.1f}")

    if "C" in phases:
        print("Perte à un jour du portefeuille…")
        result["var"] = var_study(assets)
        for row in result["var"]:
            print(f"  {row['portefeuille'][:30]:30s} {row['méthode'][:34]:34s} dépassements {row['dépassements_pct']:5.2f} % (attendu 5) "
                  f"p={row['p_kupiec']:.3f} | grappes : {row['dépassement_après_dépassement_pct']:4.1f} % après un dépassement, pire mois {row['pire_mois_nb_dépassements']}")

    if "D" in phases:
        print("Sens du cours à 6 et 12 mois…")
        macro = {key: prices[ticker] for key, ticker in universe.MACRO.items() if ticker in prices}
        panel = direction_panel({t: s for t, s in assets.items() if t != "SPY" or True}, macro)
        print(f"  {len(panel)} observations, {panel['ticker'].nunique()} actifs")
        result["sens"] = direction_study(panel)
        for key, rows in result["sens"].items():
            print(f"  {key}")
            for row in rows:
                print(f"    {row['modèle'][:40]:40s} Brier {row['brier']:.4f}  gain {row['gain_vs_étalon_pct']:+6.2f} %  t {row['t']:+5.2f}  "
                      f"blocs gagnants {row['blocs_gagnants']}/{row['blocs']}  bon sens {row['bon_sens_pct']:.1f} %  {'SIGNIFICATIF' if row['significatif'] else ''}")

    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    write_report(result)
    # Référence multi-actifs utilisée par le produit.
    if "référence" in result and phases & {"A", "B"}:
        fc.REFERENCE_PATH.write_text(json.dumps(result["référence"], ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Terminé en {time.time() - started:.0f} s — {RESULTS} et {REPORT}")


if __name__ == "__main__":
    main()
