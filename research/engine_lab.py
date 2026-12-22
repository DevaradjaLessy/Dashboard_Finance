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
# Orchestration
# --------------------------------------------------------------------------- #
def load_results() -> dict:
    try:
        return json.loads(RESULTS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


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

    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Terminé en {time.time() - started:.0f} s — {RESULTS}")


if __name__ == "__main__":
    main()
