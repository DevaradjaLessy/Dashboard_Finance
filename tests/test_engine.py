"""Moteur de prévision : volatilité, régimes, fourchettes, journal et surveillance, page web."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

import forecast_journal as fj
import forecasting as fc


def series(n: int = 3000, vol: float = 0.01, seed: int = 1, freq: str = "B") -> pd.Series:
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2012-01-02", periods=n) if freq == "B" else pd.date_range("2018-01-01", periods=n)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0002, vol, n))), index=index)


# --- Volatilité ---------------------------------------------------------------------------
def test_retour_vers_la_volatilite_habituelle():
    calm = series(2500, 0.008, seed=2)
    shock = calm.copy()
    shock.iloc[-15:] = shock.iloc[-16] * np.exp(np.cumsum(np.random.default_rng(3).normal(0, 0.05, 15)))  # choc récent
    flat_5, back_5 = fc.horizon_sigma(shock, 5, "ewma").iloc[-1], fc.horizon_sigma(shock, 5, "retour").iloc[-1]
    flat_252, back_252 = fc.horizon_sigma(shock, 252, "ewma").iloc[-1], fc.horizon_sigma(shock, 252, "retour").iloc[-1]
    assert back_5 == pytest.approx(flat_5, rel=0.06)  # à une semaine, presque rien ne change
    assert back_252 < 0.7 * flat_252  # à un an, on ne prolonge pas la panique
    usual = float(np.sqrt(fc.long_run_variance(shock).iloc[-1] * 252))
    assert usual < back_252 < flat_252  # entre le niveau habituel et le niveau du moment
    # Sans choc, les deux prévisions restent proches.
    assert fc.horizon_sigma(calm, 252, "retour").iloc[-1] == pytest.approx(fc.horizon_sigma(calm, 252, "ewma").iloc[-1], rel=0.35)


def test_tout_est_causal():
    """Une valeur datée de J ne change pas quand on ajoute des cours postérieurs à J."""
    close = series(1500, seed=5)
    cut = close.iloc[:1200]
    for vol in ("ewma", "retour"):
        full = fc.horizon_sigma(close, 21, vol)
        assert fc.horizon_sigma(cut, 21, vol).iloc[-1] == pytest.approx(full.iloc[1199])
    assert fc.regime_series(cut).iloc[-1] == fc.regime_series(close).iloc[1199]
    past = fc.outcome_samples(cut, 21)
    assert past["position"].max() + 21 <= len(cut) - 1  # seules les fenêtres terminées comptent
    assert past["z"].to_numpy() == pytest.approx(fc.outcome_samples(close, 21).loc[past.index, "z"].to_numpy())


def test_regimes():
    rng = np.random.default_rng(7)
    steps = np.r_[rng.normal(0, 0.006, 1500), rng.normal(0, 0.05, 40)]
    close = pd.Series(100 * np.exp(np.cumsum(steps)), index=pd.bdate_range("2015-01-01", periods=1540))
    regimes = fc.regime_series(close)
    assert (regimes.iloc[:251] == "inconnu").all()  # pas de régime sans un an d'historique
    assert regimes.iloc[-1] == "crise" and fc.current_regime(close) == "crise"
    assert set(regimes.iloc[300:1400]) <= {"calme", "tendu", "crise"} and (regimes.iloc[300:1400] == "calme").mean() > 0.3


# --- Bornes -------------------------------------------------------------------------------
def test_bornes_rapprochees_de_la_reference():
    reference = (-1.0, 1.5)
    assert fc.shrunk_quantiles(np.array([0.1, 0.2]), 21, reference) == (-1.0, 1.5, 0.0)  # trop peu : référence seule
    assert fc.shrunk_quantiles(np.array([]), 21, None)[:2] == (-fc.Z80, fc.Z80)  # ni passé ni référence : loi normale
    z = np.random.default_rng(1).normal(0, 2.0, 4000)  # 4 000 observations hebdomadaires à un mois ≈ 952 fenêtres
    low, high, weight = fc.shrunk_quantiles(z, 21, reference)
    own_low, own_high = np.quantile(z, [0.1, 0.9])
    assert weight == pytest.approx(952.4 / 972.4, abs=0.001)
    assert low == pytest.approx(weight * own_low + (1 - weight) * -1.0) and own_low < low < -1.0
    assert high == pytest.approx(weight * own_high + (1 - weight) * 1.5)
    assert fc.effective_count(100, 252) == pytest.approx(100 * 5 / 252)  # 100 semaines ≈ 2 années indépendantes


def test_prevision_du_champion_et_des_challengers(monkeypatch):
    close = series(4000, seed=9)
    champion = fc.forecast(close)
    assert [f["horizon"] for f in champion] == list(fc.HORIZONS)
    assert [f["rule"] for f in champion] == ["regime", "regime", "regime", "reference", "reference"]
    assert all(f["low_pct"] < 0 < f["high_pct"] and f["model"] == "fourchettes-v2" for f in champion)
    widths = [f["high_pct"] - f["low_pct"] for f in champion]
    assert widths == sorted(widths)
    # Les bornes sont exactement celles de la règle documentée.
    month = champion[1]
    samples = fc.outcome_samples(close, month["bars"], "retour")
    z = samples["z"].to_numpy()[samples["regime"].to_numpy() == month["regime"]]
    ref = tuple(fc.load_reference()["1 mois"]["retour"][month["regime"]])
    low, high, weight = fc.shrunk_quantiles(z, month["bars"], ref)
    sigma = float(fc.horizon_sigma(close, month["bars"], "retour").iloc[-1])
    assert month["low_pct"] == pytest.approx(low * sigma * 100, abs=0.006) and month["own_weight"] == round(weight, 2)
    assert month["high_pct"] == pytest.approx(high * sigma * 100, abs=0.006)

    old = fc.forecast(close, fc.CHALLENGERS[0])
    assert old[1]["own_weight"] == 1.0 and old[4]["own_weight"] == 0.0  # ancienne méthode : loi normale à 12 mois
    assert old[4]["high_pct"] == pytest.approx(-old[4]["low_pct"], rel=1e-6)

    # Sans fichier de référence, le moteur fonctionne encore (repli sur la loi normale).
    monkeypatch.setattr(fc, "REFERENCE_PATH", fc.REFERENCE_PATH.with_name("absent.json"))
    assert len(fc.forecast(series(400, seed=3))) == 5


def test_reference_publiee():
    reference = fc.load_reference()
    assert set(reference) == set(fc.HORIZONS)
    for label in fc.HORIZONS:
        for vol in ("ewma", "retour"):
            block = reference[label][vol]
            assert block["n"] > 10_000 and all(block[k][0] < 0 < block[k][1] for k in ("tous", *fc.REGIMES))


def test_couverture_sur_marche_a_volatilite_changeante():
    """Volatilité qui alterne calme et tempête : la fourchette à 80 % doit rester proche de 80 %."""
    rng = np.random.default_rng(21)
    vol = np.where((np.arange(7000) // 350) % 4 == 3, 0.025, 0.008)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 1, 7000) * vol)), index=pd.bdate_range("1998-01-01", periods=7000))
    inside = below = total = 0
    for end in range(2500, 6900, 21):
        f = fc.forecast(close.iloc[: end + 1], horizons={"1 mois": 30})[0]
        realized = (close.iloc[end + f["bars"]] / close.iloc[end] - 1) * 100
        inside += f["low_pct"] <= realized <= f["high_pct"]
        below += realized < f["low_pct"]
        total += 1
    assert 0.74 <= inside / total <= 0.86 and 0.05 <= below / total <= 0.15


# --- Journal et surveillance ----------------------------------------------------------------
def flat_prices(start: str = "2026-01-01", n: int = 400, value: float = 100.0) -> pd.Series:
    return pd.Series(value, index=pd.date_range(start, periods=n))


def test_journal_enregistre_et_juge(tmp_path):
    db = tmp_path / "j.db"
    ranges = [{"horizon": "1 semaine", "calendar_days": 7, "low_pct": -3.0, "high_pct": 3.0},
              {"horizon": "1 mois", "calendar_days": 30, "low_pct": -6.0, "high_pct": 6.0}]
    assert fj.record("aaa", "2026-01-05", 100.0, ranges, "m1", db_path=db) == 2
    assert fj.record("AAA", "2026-01-05", 100.0, ranges, "m1", db_path=db) == 0  # même séance : pas de doublon
    assert fj.record("AAA", "2026-01-05", 100.0, ranges, "m2", "challenger", db_path=db) == 2

    prices = flat_prices()
    prices.loc["2026-01-12":] = 104.0  # +4 % : hors de la fourchette à une semaine, dans celle à un mois
    judged, errors = fj.evaluate_due(lambda t: prices, db, today=date(2026, 1, 20))
    assert (judged, errors) == (2, {})  # seules les échéances à une semaine sont passées (champion et challenger)
    line = next(c for c in fj.calibration(db) if c["horizon"] == "1 semaine")
    assert line["coverage_pct"] == 0.0 and line["above_pct"] == 100.0 and line["verdict"] == "trop tôt"
    assert next(c for c in fj.calibration(db) if c["horizon"] == "1 mois")["waiting"] == 1
    assert fj.evaluate_due(lambda t: prices, db, today=date(2026, 3, 1))[0] == 2
    assert next(c for c in fj.calibration(db) if c["horizon"] == "1 mois")["coverage_pct"] == 100.0
    assert {c["model"] for c in fj.calibration(db, role="challenger")} == {"m2"}


def test_prevision_injugeable_et_source_en_panne(tmp_path):
    db = tmp_path / "j.db"
    week = [{"horizon": "1 semaine", "calendar_days": 7, "low_pct": -3.0, "high_pct": 3.0}]
    fj.record("AAA", "2026-01-05", 100.0, week, "m1", db_path=db)
    fj.record("BBB", "2026-01-05", 100.0, week, "m1", db_path=db)
    gap = flat_prices().drop(pd.date_range("2026-01-10", "2026-02-10"))  # cotation suspendue un mois

    def fetch(ticker):
        if ticker == "BBB":
            raise RuntimeError("source indisponible")
        return gap

    judged, errors = fj.evaluate_due(fetch, db, today=date(2026, 3, 1))
    assert judged == 0 and errors == {"BBB": "source indisponible"}
    assert fj.calibration(db) == [{"model": "m1", "horizon": "1 semaine", "n": 0, "n_independent": 0, "waiting": 1,
                                   "coverage_pct": None, "below_pct": None, "above_pct": None,
                                   "coverage_independent_pct": None, "p_value": None, "verdict": "trop tôt"}]


def fill(db, inside_share: float, n: int = 60, seed: int = 0) -> None:
    """Simule n prévisions hebdomadaires indépendantes dont une part donnée tombe dans la fourchette."""
    rng = np.random.default_rng(seed)
    week = [{"horizon": "1 semaine", "calendar_days": 7, "low_pct": -3.0, "high_pct": 3.0}]
    index = pd.date_range("2024-01-01", periods=n * 7 + 30)
    values = np.full(len(index), 100.0)
    level = 100.0
    for k in range(n):
        fj.record("AAA", index[k * 7].strftime("%Y-%m-%d"), level, week, "m1", db_path=db)
        move = 0.01 if rng.random() < inside_share else -0.06  # dedans, ou nettement sous la borne basse
        level *= 1 + move
        values[(k + 1) * 7:] = level
    fj.evaluate_due(lambda t: pd.Series(values, index=index), db, today=index[-1].date())


def test_derive_detectee_et_pas_de_fausse_alerte(tmp_path):
    healthy, broken = tmp_path / "ok.db", tmp_path / "ko.db"
    fill(healthy, inside_share=0.80)
    line = fj.calibration(healthy)[0]
    assert line["n_independent"] == 60 and line["verdict"] == "conforme" and fj.drift_messages(healthy) == []
    fill(broken, inside_share=0.55)  # dégradation simulée : les fourchettes sont devenues trop étroites
    line = fj.calibration(broken)[0]
    assert line["verdict"] == "dérive" and line["p_value"] < 0.01
    assert "Dérive du modèle m1 à 1 semaine" in fj.drift_messages(broken)[0]


def test_previsions_recouvrantes_ne_comptent_qu_une_fois(tmp_path):
    db = tmp_path / "j.db"
    month = [{"horizon": "1 mois", "calendar_days": 30, "low_pct": -5.0, "high_pct": 5.0}]
    for day in pd.date_range("2026-01-01", periods=60):  # une prévision à un mois chaque jour
        fj.record("AAA", day.strftime("%Y-%m-%d"), 100.0, month, "m1", db_path=db)
    fj.evaluate_due(lambda t: flat_prices(), db, today=date(2026, 6, 1))
    line = fj.calibration(db)[0]
    assert line["n"] == 60 and line["n_independent"] == 2 and line["verdict"] == "trop tôt"


def test_test_binomial():
    assert fj._binomial_two_sided(48, 60, 0.8) == pytest.approx(1.0)
    assert fj._binomial_two_sided(33, 60, 0.8) < 0.001
    assert fj._binomial_two_sided(60, 60, 0.8) < 0.001  # trop de succès est aussi un écart : fourchettes trop larges


# --- Page web -----------------------------------------------------------------------------
def test_page_web(monkeypatch, tmp_path):
    import opportunity
    import site_builder
    from config import get_settings
    from tests.conftest import make_ohlcv
    from agents import quant_agent

    data = make_ohlcv()
    quant, data = quant_agent.analyze("AAA", data, "test", get_settings())
    card = opportunity.build_card(quant, data["Close"], name="Société <b>Test</b>")
    monkeypatch.setattr(opportunity, "scan", lambda tickers, capital, settings: ([card], {"ZZZ": "symbole inconnu"}))
    monkeypatch.setattr(site_builder, "live_quote", lambda ticker: {"price": 101.0, "previous_close": 100.0, "change_pct": 1.0,
                                                                   "time": "2026-12-22T16:00:00Z", "session_open": False})
    monkeypatch.setattr(site_builder, "_history", lambda ticker, points=252: ([1.0, float("nan"), 3.0], ["2026-01-05", "2026-01-06", "2026-01-07"]))
    monkeypatch.setenv("DB_PATH", str(tmp_path / "p.db"))
    target = site_builder.write_site(tmp_path / "site")
    payload = json.loads(target.read_text(encoding="utf-8"))  # JSON strict : pas de NaN
    asset = payload["assets"][0]
    assert asset["ticker"] == "AAA" and asset["history"] == [1.0, None, 3.0] and asset["analysis"] is None
    assert [r["horizon"] for r in asset["ranges"]] == list(fc.HORIZONS) and asset["regime"]
    assert "scenarios" not in asset and payload["errors"] == {"ZZZ": "symbole inconnu"}
    assert len(payload["markets"]) == len(site_builder.MARKETS) and payload["refresh_minutes"] in (15, 120)
    assert {c["horizon"] for c in payload["calibration"]} <= set(fc.HORIZONS)
    html = (tmp_path / "site" / "index.html").read_text(encoding="utf-8")
    import re as _re

    # Aucune ressource externe : les seuls fichiers chargés sont ceux de la page elle-même (l'assistant de discussion).
    # (icône incluse dans la page et police embarquée mises à part).
    loaded = [u for u in _re.findall(r'<(?:script|link)[^>]*(?:src|href)="([^"]+)"', html) if not u.startswith("data:")]
    assert 'fetch("data.json?ts="' in html and sorted(loaded) == ["chat.css", "chat.js", "fonts/inter-latin.woff2", "investir.js"]
    assert not any(u.startswith(("http", "//")) for u in loaded)
    assert "portfolio" not in json.dumps(payload).lower()  # le portefeuille n'est jamais publié


# --- Risque conditionnel du portefeuille ----------------------------------------------------
def test_var_conditionnelle_suit_la_volatilite_du_moment():
    import portfolio_risk as pr

    rng = np.random.default_rng(3)
    calm = pd.Series(rng.normal(0, 0.01, 1500))
    result = pr.conditional_var(calm)
    assert result["var"] == pytest.approx(-0.0164, abs=0.004) and result["cvar"] < result["var"] < 0
    stormy = pd.concat([calm, pd.Series(rng.normal(0, 0.04, 30))], ignore_index=True)  # un mois de tempête
    after = pr.conditional_var(stormy)
    assert after["vol_now"] > 2.5 * result["vol_now"] and after["var"] < 2.5 * result["var"]
    # L'historique brut, lui, n'a presque pas bougé : c'est le défaut que la mesure corrige.
    assert np.quantile(stormy.iloc[-756:], 0.05) > 1.3 * result["var"]
    assert pr.conditional_var(calm.iloc[:40]) is None  # historique trop court


def test_parts_de_risque_et_reperes_de_repartition():
    import portfolio_risk as pr

    # Trois actifs : un calme, un agité, un agité et opposé au second.
    covariance = np.array([[0.01, 0.0, 0.0], [0.0, 0.09, -0.045], [0.0, -0.045, 0.09]])
    weights = np.array([1 / 3, 1 / 3, 1 / 3])
    shares = pr.risk_contributions(covariance, weights)
    assert shares.sum() == pytest.approx(1.0) and shares[1] > 4 * shares[0]  # l'actif agité porte le risque
    equal = pr.equal_risk_weights(covariance)
    assert equal.sum() == pytest.approx(1.0) and (equal > 0).all()
    assert pr.risk_contributions(covariance, equal) == pytest.approx(np.full(3, 1 / 3), abs=1e-4)
    minimal = pr.min_variance_weights(covariance)
    assert minimal.sum() == pytest.approx(1.0) and (minimal >= 0).all()
    variance = lambda w: float(w @ covariance @ w)  # noqa: E731
    assert variance(minimal) <= min(variance(equal), variance(weights)) + 1e-12
    # Sans vente à découvert : un actif très risqué et corrélé aux autres reçoit un poids nul.
    correlated = np.array([[0.01, 0.018, 0.0], [0.018, 0.09, 0.0], [0.0, 0.0, 0.01]])
    assert pr.min_variance_weights(correlated)[1] == pytest.approx(0.0, abs=1e-6)


def test_scenarios_et_parts_de_risque_dans_le_rapport():
    import portfolio as pf
    import portfolio_risk as pr
    from config import get_settings
    from tests.test_portfolio import DATES, market, random_walk, tx

    index_path, wild = random_walk(1), random_walk(2)
    wild = [100 * (p / wild[0]) ** 3 for p in wild]  # actif trois fois plus agité
    m = market(AAA=index_path, WILD=wild, **{"IWDA.AS": index_path})
    journal = [tx(0, "AAA", "ACHAT", 80, index_path[0]), tx(0, "WILD", "ACHAT", 20, wild[0])]
    summary = pf.summarize(journal, m, {"WILD": {"sector": "Technologie", "asset_class": "Actions"}}, today=DATES[-1].date())
    rates = pd.Series(4.0 + np.cumsum(np.random.default_rng(5).normal(0, 0.05, len(DATES))), index=DATES)
    report = pr.assess(summary, m, get_settings(), rates=rates)
    scenarios = [s.scenario for s in report.stress]
    assert [s for s in scenarios if s.startswith("L'indice de référence perd")] == [
        f"L'indice de référence perd {x} %" for x in (5, 10, 20, 30)]
    assert any("taux américain à 10 ans monte de 1 point" in s for s in scenarios)
    assert any(s.startswith("Votre premier secteur") for s in scenarios)
    assert report.var95_1d_now_pct < 0 and report.cvar95_1d_now_pct <= report.var95_1d_now_pct and report.volatility_now_pct > 0
    shares = {r.ticker: r for r in report.risk_shares}
    assert sum(r.risk_pct for r in report.risk_shares) == pytest.approx(100, abs=0.3)
    assert shares["WILD"].risk_pct > shares["WILD"].weight_pct  # pèse plus en risque qu'en capital
    assert shares["WILD"].equal_risk_pct < shares["AAA"].equal_risk_pct
    assert pr.assess(summary, m, get_settings()).stress  # sans série de taux : le scénario est simplement omis


# --- Catalogue ------------------------------------------------------------------------------
def test_ligne_du_catalogue_et_actif_trop_recent():
    import catalogue
    from tests.conftest import make_ohlcv

    frame = make_ohlcv()
    row = catalogue.describe("AAA", "Actions France", frame, {"name": "Société A", "currency": "EUR"})
    assert row["name"] == "Société A" and row["analysable"] and row["regime"] in fc.REGIMES
    assert row["range_low_pct"] < 0 < row["range_high_pct"] and row["volatility_pct"] > 0
    assert row["day_pct"] == pytest.approx((frame["Close"].iloc[-1] / frame["Close"].iloc[-2] - 1) * 100, abs=0.01)
    assert row["year_pct"] == pytest.approx((frame["Close"].iloc[-1] / frame["Close"].iloc[-262] - 1) * 100, abs=0.01)

    recent = catalogue.describe("NEW", "Actions États-Unis", frame.iloc[-23:], {})  # cinq semaines de cotation
    assert recent["name"] == "NEW" and not recent["analysable"] and recent["sessions"] == 23
    assert recent["regime"] is None and recent["range_low_pct"] is None and recent["volatility_pct"] is None
    assert recent["year_pct"] is None and recent["month_pct"] is not None


def test_catalogue_construit_reutilise_et_protege(monkeypatch):
    import catalogue
    from datetime import datetime, timezone
    from tests.conftest import make_ohlcv

    frame = make_ohlcv()
    calls = []

    def fetch(ticker):
        calls.append(ticker)
        if ticker == "KO":
            raise RuntimeError("source indisponible")
        return frame, {"name": f"Nom {ticker}", "currency": "USD"}

    now = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)
    categories = {"A": ["OK1", "KO"], "B": ["OK2"]}
    built = catalogue.build(categories, fetch=fetch, workers=1, now=now)
    assert [a["ticker"] for a in built["assets"]] == ["OK1", "OK2"] and built["failed"] == ["KO"] and built["categories"] == ["A", "B"]
    # Un actif momentanément indisponible garde sa ligne précédente, signalée comme ancienne.
    previous = {"assets": [{"ticker": "KO", "name": "Ancien", "category": "A", "price": 1.0}]}
    kept = catalogue.build(categories, fetch=fetch, workers=1, previous=previous, now=now)
    assert next(a for a in kept["assets"] if a["ticker"] == "KO")["stale"] is True and kept["failed"] == []

    real = catalogue.load_or_build.__wrapped__ if hasattr(catalogue.load_or_build, "__wrapped__") else None
    assert real is None  # la fixture remplace la fonction : on teste la vraie logique via le module rechargé ci-dessous
    import importlib

    fresh_module = importlib.reload(catalogue)
    recent = {"generated_at": "2026-12-23T11:30:00Z", "categories": ["A", "B"], "assets": built["assets"], "failed": []}
    monkeypatch.setattr(fresh_module, "published", lambda url, timeout=20: recent)
    calls.clear()
    assert fresh_module.load_or_build("https://x/catalogue.json", now=now, categories=categories, fetch=fetch) is recent and calls == []
    # Un catalogue récent mais publié avant l'ajout des mini-courbes est refait tout de suite.
    bare = {**recent, "assets": [{k: v for k, v in asset.items() if k != "spark"} for asset in built["assets"]]}
    monkeypatch.setattr(fresh_module, "published", lambda url, timeout=20: bare)
    assert fresh_module.load_or_build("https://x/catalogue.json", now=now, categories=categories, fetch=fetch, workers=1) is not bare and calls
    monkeypatch.setattr(fresh_module, "published", lambda url, timeout=20: recent)
    calls.clear()
    old = {**recent, "generated_at": "2026-12-23T06:00:00Z"}
    monkeypatch.setattr(fresh_module, "published", lambda url, timeout=20: old)
    rebuilt = fresh_module.load_or_build("https://x/catalogue.json", now=now, categories=categories, fetch=fetch, workers=1)
    assert rebuilt["generated_at"] == "2026-12-23T12:00:00Z" and len(calls) == 3
    # Source qui refuse presque tout : la version publiée est conservée plutôt qu'un catalogue vide.
    big = {**old, "assets": built["assets"] * 3}
    monkeypatch.setattr(fresh_module, "published", lambda url, timeout=20: big)
    failing = lambda ticker: (_ for _ in ()).throw(RuntimeError("limite d'appels"))  # noqa: E731
    assert fresh_module.load_or_build("https://x/catalogue.json", now=now, categories={"A": ["Z1", "Z2", "Z3"]}, fetch=failing, workers=1) is big


def test_suivi_simple_d_un_actif_trop_recent(monkeypatch, tmp_path):
    import opportunity
    import site_builder

    monkeypatch.setattr(opportunity, "scan", lambda tickers, capital, settings: (
        [], {"ANT": "historique trop court pour ANT : 23 séances (320 au minimum)", "ZZZ": "symbole inconnu"}))
    monkeypatch.setattr(site_builder, "live_quote", lambda ticker: {"price": 137.85, "previous_close": 148.5, "change_pct": -7.17,
                                                                   "time": "2026-12-22T21:00:00Z", "session_open": False})
    monkeypatch.setattr(site_builder, "_history", lambda ticker, points=252: ([100.0 + i for i in range(23)], [f"2026-11-{i + 1:02d}" for i in range(23)]))
    monkeypatch.setattr(site_builder, "get_metadata", lambda ticker: {"name": "Anthropic, PBC", "currency": "USD"})
    monkeypatch.setenv("GITHUB_REPOSITORY", "Proprio/Depot")
    assert site_builder._catalogue_url() == "https://proprio.github.io/Depot/catalogue.json"
    target = site_builder.write_site(tmp_path / "site")
    payload = json.loads(target.read_text(encoding="utf-8"))
    simple = payload["assets"][0]
    assert simple["ticker"] == "ANT" and simple["simple"] is True and "23 séances" in simple["note"] and simple["name"] == "Anthropic, PBC"
    assert payload["errors"] == {"ZZZ": "symbole inconnu"}  # une vraie erreur reste une erreur
    assert json.loads((tmp_path / "site" / "catalogue.json").read_text(encoding="utf-8"))["assets"] == []


def test_fiche_de_synthese_d_une_analyse():
    import brief

    row = {
        "ticker": "AAA", "entry_price": 100.0, "invalidation_price": None, "position_size_pct": 0.0,
        "models": json.dumps({"news": "m1", "cio": "m2"}),
        "decision_json": json.dumps({
            "decision": {"these_haussiere": ["Fondamentaux : le chiffre d'affaires `progresse` de **12 %**.", "Sans titre ni deux-points"],
                         "these_baissiere": ["Technique — la tendance reste baissière."], "scenario_haussier": "Reprise.", "scenario_baissier": "",
                         "justification_incertitude": "Signaux contradictoires.", "limites": ["Titres seulement."]},
            "recommendation": {"confidence_cap": 60, "size_meaning": "aucune position nouvelle", "band_low": 90.0, "band_high": 110.0},
            "fundamentals": {"years": [{}], "last_fiscal_year": "2026-01-31", "per": 14.5, "per_median_history": 46.2, "roe_pct": None,
                             "signals": [{"tone": "favorable", "text": "Croissance."}]}}),
        "risk_json": json.dumps({"niveau_risque": "élevé", "argument_le_plus_fort": "Rien n'est démontré.",
                                 "scenarios_baisse": [{"titre": "Rechute", "gravite": "élevée", "declencheur": "Cassure."}, "illisible"]}),
        "news_json": json.dumps({"disponible": True, "n_titres": 44, "analyse": {"sentiment": "négatif", "score_sentiment": -2,
                                 "catalyseurs": [{"titre": "Résultats", "impact": "haussier", "echeance": "janvier", "description": "Publication."}]}}),
    }
    sheet = brief.build(row)
    assert sheet["bull"][0] == {"label": "Fondamentaux", "text": "le chiffre d'affaires progresse de 12 %."}  # marques de mise en forme retirées
    assert sheet["bull"][1]["label"] is None and sheet["bear"][0]["label"] == "Technique"
    assert [s["kind"] for s in sheet["scenarios"]] == ["haussier"]  # un scénario vide n'est pas affiché
    assert sheet["band_low"] == 90.0 and sheet["invalidation_price"] is None and sheet["confidence_cap"] == 60
    assert sheet["downside"] == [{"title": "Rechute", "severity": "élevée", "trigger": "Cassure."}]
    assert sheet["news"]["available"] and sheet["news"]["catalysts"][0]["impact"] == "haussier" and sheet["news"]["headlines"] == 44
    assert [m["label"] for m in sheet["accounts"]["metrics"]] == ["Cours / bénéfice (PER)"] and "46,2" in sheet["accounts"]["metrics"][0]["hint"]
    # Une ligne sans décision lisible ne donne pas de fiche : la page garde alors le rapport seul.
    assert brief.build({"decision_json": "pas du json"}) is None and brief.build({"decision_json": None}) is None
    assert brief.build({**row, "risk_json": None, "news_json": "[]"})["news"]["available"] is False


def test_veille_etat_mis_a_l_abri_avant_la_page_et_passe_sautee_si_memoire_illisible(tmp_path, monkeypatch):
    """Si la construction de la page échoue après la veille, ce qui a été lu et payé reste mémorisé."""
    import site_builder
    import watcher

    kept = tmp_path / "etat" / "watch.json"
    monkeypatch.setenv("WATCH_STATE_PATH", str(kept))
    monkeypatch.setenv("GITHUB_REPOSITORY", "Proprio/Depot")
    ran = []
    monkeypatch.setattr(watcher, "run", lambda settings, previous=None: ran.append(previous) or {
        "generated_at": "2026-12-23T10:00:00Z", "seen": {"AAA": ["k"]}, "signals": [], "notes": [],
        "usage": {"month": "2026-12", "calls": 1, "cost_usd": 0.001}, "model": "m", "titles": {"AAA": 1}})
    monkeypatch.setattr(site_builder, "build_data", lambda settings, watch=None: (_ for _ in ()).throw(SystemExit("aucun actif")))
    with pytest.raises(SystemExit):
        site_builder.write_site(tmp_path / "site")
    assert json.loads(kept.read_text(encoding="utf-8"))["seen"] == {"AAA": ["k"]} and ran == [None]

    # Mémoire momentanément illisible (ni fichier, ni page) : rien n'est lu, rien n'est écrasé.
    kept.unlink()
    monkeypatch.setattr(watcher, "load_previous", lambda url, timeout=20, attempts=3: (None, "réponse HTTP 503"))
    seen = {}
    monkeypatch.setattr(site_builder, "build_data", lambda settings, watch=None: seen.update(watch=watch) or {"generated_at": "x", "markets": [], "assets": [], "errors": {}})
    try:
        site_builder.write_site(tmp_path / "site2")
    except Exception:
        pass
    assert len(ran) == 1 and not kept.exists() and not (tmp_path / "site2" / "watch.json").exists()
    assert "passe sautée" in seen["watch"]["notes"][0]


def test_reserve_videe_apres_enregistrement_et_tarif_inconnu_jamais_nul(tmp_path):
    import database
    import usage_log

    db = tmp_path / "reserve.db"
    database.cache_put("AAA", "2026-12-22", "news", "m", "x" * 5000, db)
    database.cache_put("BBB", "2026-12-22", "news", "m", "y", db)
    database.cache_clear("AAA", "2026-12-22", db)
    assert database.cache_get("AAA", "2026-12-22", "news", db) is None and database.cache_get("BBB", "2026-12-22", "news", db) == "y"
    # Un modèle sans tarif connu compte au tarif le plus élevé, jamais pour zéro : les plafonds restent actifs.
    dearest = max(usage_log.PRICES.values(), key=lambda price: price[1])
    assert usage_log.prudent_cost("modele-inconnu", 1_000_000, 1_000_000) == pytest.approx(dearest[0] + dearest[1])
    assert usage_log.prudent_cost("claude-haiku-5-5", 1_000_000, 0) == pytest.approx(0.10)


def test_fourchettes_plancher_et_risque_de_forte_baisse():
    """Une borne basse ne descend jamais sous une perte totale, et le risque de −10 % suit le passé de l'actif."""
    import forecasting

    rng = np.random.default_rng(7)
    index = pd.bdate_range(end="2026-12-22", periods=1300)
    # Actif extrêmement volatil (9 % par séance) : sans plancher, la borne basse à 12 mois passait sous −100 %.
    wild = pd.Series(100 * np.cumprod(1 + np.clip(rng.normal(0, 0.09, len(index)), -0.6, 1.5)), index=index)
    ranges = forecasting.forecast(wild)
    assert all(r["low_pct"] >= -99.0 and r["low"] >= 0 for r in ranges) and any(r["floored"] for r in ranges)
    # Queues épaisses : le risque affiché à une semaine n'est pas inférieur à ce que la loi normale seule annonçait,
    # et il reste une probabilité.
    shocks = rng.standard_t(3, 6000) * 0.012
    fat = pd.Series(100 * np.cumprod(1 + np.clip(shocks, -0.5, 0.5)), index=pd.bdate_range(end="2026-12-22", periods=6000))
    week = forecasting.forecast(fat)[0]
    sigma = float(forecasting.horizon_sigma(fat, week["bars"], "retour").iloc[-1])
    observed = float((forecasting.outcome_samples(fat, week["bars"], "retour")["z"] <= -0.10 / sigma).mean()) * 100
    assert 0 <= week["prob_loss_10_pct"] <= 100 and not week["floored"]
    assert abs(week["prob_loss_10_pct"] - observed) < max(0.6, observed)  # proche de la fréquence passée, pas de la queue normale


def test_calibration_tient_compte_des_actifs_juges_aux_memes_dates():
    import forecast_journal as fj

    def rows(pattern):  # pattern : {date: [résultats des actifs ce jour-là]}
        return [{"made_on": day, "result": result, "ticker": f"T{i}"} for day, results in pattern.items() for i, result in enumerate(results)]

    # Un seul actif par date : aucune correction.
    assert fj.design_effect(rows({f"2026-01-{d:02d}": ["dedans"] for d in range(1, 11)})) == 1.0
    # Dix dates, dix actifs qui réussissent ou échouent toujours ensemble : dix observations, pas cent.
    together = rows({f"2026-01-{d:02d}": (["dedans"] * 10 if d % 5 else ["sous"] * 10) for d in range(1, 11)})
    assert fj.design_effect(together) == pytest.approx(10.0)
    # Résultats sans lien d'un actif à l'autre : correction faible.
    rng = np.random.default_rng(3)
    mixed = rows({f"2026-{m:02d}-01": list(rng.choice(["dedans", "sous"], 10, p=[0.8, 0.2])) for m in range(1, 13)})
    assert fj.design_effect(mixed) < 2.0
    # Journal trop court pour mesurer la corrélation : valeur prudente par défaut.
    assert fj.design_effect(rows({"2026-01-01": ["dedans"] * 5, "2026-02-01": ["dedans"] * 5})) == pytest.approx(1 + 4 * fj.DEFAULT_SAME_DATE_CORRELATION)


def test_vente_apres_division_d_actions_acceptee(tmp_path, monkeypatch):
    import portfolio as pf

    db = tmp_path / "pf.db"
    monkeypatch.setattr(pf, "_known_splits", lambda tickers: {t: [("2024-06-10", 10.0)] if t == "NVDA" else [] for t in tickers})
    pf.add_transaction(pf.Transaction(trade_date="2023-03-01", ticker="NVDA", kind="ACHAT", quantity=10, price=230, currency="USD"), db)
    # 10 titres achetés avant la division 10 pour 1 en valent 100 : en vendre 50 est possible, 150 non.
    pf.add_transaction(pf.Transaction(trade_date="2025-02-03", ticker="NVDA", kind="VENTE", quantity=50, price=120, currency="USD"), db)
    with pytest.raises(pf.PortfolioError):
        pf.add_transaction(pf.Transaction(trade_date="2025-03-03", ticker="NVDA", kind="VENTE", quantity=60, price=120, currency="USD"), db)
    # Sans division connue, la règle d'origine reste : on ne vend pas plus que ce qu'on détient.
    pf.add_transaction(pf.Transaction(trade_date="2024-01-02", ticker="AAA", kind="ACHAT", quantity=5, price=10, currency="EUR"), db)
    with pytest.raises(pf.PortfolioError):
        pf.add_transaction(pf.Transaction(trade_date="2024-02-02", ticker="AAA", kind="VENTE", quantity=6, price=10, currency="EUR"), db)


def test_correlation_et_beta_mesures_a_la_semaine_quand_les_places_ferment_a_des_heures_differentes():
    """Deux séries qui portent le même mouvement avec un jour de décalage sont presque parfaitement liées."""
    rng = np.random.default_rng(11)
    index = pd.bdate_range(end="2026-12-22", periods=780)
    moves = rng.normal(0, 0.012, len(index))
    early = pd.Series(100 * np.cumprod(1 + moves), index=index)                # clôture avant le mouvement du soir
    late = pd.Series(100 * np.cumprod(1 + np.roll(moves, -1)), index=index)     # même mouvement, compté la veille
    prices = pd.DataFrame({"A": early, "B": late})
    daily = prices.pct_change().dropna().corr().loc["A", "B"]
    weekly = prices.resample("W-FRI").last().dropna().pct_change().dropna().corr().loc["A", "B"]
    assert abs(daily) < 0.2 and weekly > 0.7


def test_catalogue_conserve_prioritaire(tmp_path, monkeypatch):
    import importlib

    import catalogue

    real = importlib.reload(catalogue)
    now = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)
    recent = {"generated_at": "2026-12-23T11:30:00Z", "categories": ["A"], "assets": [{"ticker": "AAA", "spark": [1, 2]}], "failed": []}
    path = tmp_path / "etat" / "catalogue.json"
    path.parent.mkdir()
    path.write_text(json.dumps(recent), encoding="utf-8")
    monkeypatch.setattr(real, "published", lambda url, timeout=20: (_ for _ in ()).throw(AssertionError("la page publiée ne doit pas être relue")))
    assert real.load_or_build("https://x/catalogue.json", now=now, state_path=path, categories={"A": ["AAA"]}) == recent
    assert real.kept(tmp_path / "absent.json") is None and real.kept(None) is None


def test_journal_des_publications(tmp_path, monkeypatch):
    import site_builder

    monkeypatch.setenv("WATCH_STATE_PATH", str(tmp_path / "etat" / "watch.json"))
    monkeypatch.setenv("GITHUB_WORKFLOW", "Page en direct")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setenv("RUN_SCHEDULE", "7,37 6-21 * * 1-5")
    monkeypatch.setenv("GITHUB_RUN_NUMBER", "120")
    first = site_builder._record_run("2026-12-23T17:22:00Z")
    monkeypatch.setenv("GITHUB_RUN_NUMBER", "121")
    second = site_builder._record_run("2026-12-23T19:41:00Z")
    assert [r["number"] for r in second] == [120, 121] and first[0]["event"] == "schedule" and second[1]["schedule"].startswith("7,37")
    # Journal borné, et fichier abîmé toléré.
    (tmp_path / "etat" / "runs.json").write_text("pas du json", encoding="utf-8")
    assert len(site_builder._record_run("2026-12-23T20:07:00Z")) == 1
    for i in range(site_builder.MAX_RUNS + 5):
        runs = site_builder._record_run(f"2026-12-24T00:{i % 60:02d}:00Z")
    assert len(runs) == site_builder.MAX_RUNS
    # Hors GitHub et sans dossier conservé : une seule ligne, rien d'écrit.
    for name in ("WATCH_STATE_PATH", "GITHUB_WORKFLOW", "GITHUB_EVENT_NAME", "GITHUB_RUN_NUMBER", "GITHUB_RUN_ATTEMPT", "GITHUB_ACTOR", "RUN_SCHEDULE"):
        monkeypatch.delenv(name, raising=False)
    assert site_builder._record_run("2026-12-24T08:00:00Z") == [{"at": "2026-12-24T08:00:00Z", "workflow": "local", "event": "local", "schedule": "", "number": None, "attempt": None, "loop": False}]
    # Lancement par la boucle de cadence : déclenché « à la main » mais par le robot de GitHub.
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("GITHUB_ACTOR", "github-actions[bot]")
    assert site_builder._record_run("2026-12-24T08:15:00Z")[-1]["loop"] is True
    monkeypatch.setenv("GITHUB_ACTOR", "DevaradjaLessy")
    assert site_builder._record_run("2026-12-24T08:30:00Z")[-1]["loop"] is False


def _listing():
    rows = []
    for i in range(12):
        rows.append({"ticker": f"A{i}", "name": f"Société {i}", "category": "Actions" if i < 8 else "Cryptos", "day_pct": round(-2.0 + 0.5 * i, 1),
                     "month_pct": round(1.5 * i - 6, 1), "year_pct": 10.0 + i, "regime": ["calme", "tendu", "crise"][i % 3]})
    details = {r["ticker"]: {"trend": {"sma200_pct": 3.0 if i % 2 else -1.0}} for i, r in enumerate(rows)}
    return {"generated_at": "2026-12-24T06:00:00Z", "categories": ["Actions", "Cryptos"], "assets": rows, "details": details}


def test_resume_de_marche_chiffres_verifies(monkeypatch):
    import market_brief as mb
    from config import get_settings

    listing = _listing()
    source = mb.facts_text(mb.facts(listing))
    assert "Actifs suivis : 12" in source and "Société 11 +3,5 %" in source and "Société 0 −2,0 %" in source
    # Sans clé de modèle : résumé écrit par le calcul.
    plain = mb.build(listing)
    assert plain["source"] == "calcul" and "12 actifs suivis" in plain["resume"] and mb.unverified(plain["resume"] + " ".join(plain["points"]), source) == []
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    settings = get_settings()
    good = lambda role, system, user, schema, s: schema(titre="Séance partagée", resume="Sur les 12 actifs, 58 % ont monté. La plus forte hausse est Société 11 (+3,5 %).",
                                                        points=["Société 0 recule de −2,0 %.", "50 % des actifs sont au-dessus de leur moyenne de 200 séances."])
    kept = mb.build(listing, settings, ask=good)
    assert kept["source"] == "modèle" and kept["titre"] == "Séance partagée" and len(kept["points"]) == 2
    # Un seul chiffre absent des données (ici 7,3 %) : le texte du modèle est écarté, le calcul prend la place.
    invented = lambda role, system, user, schema, s: schema(titre="Hausse", resume="Le marché gagne 7,3 % et devrait continuer.", points=[])
    rejected = mb.build(listing, settings, ask=invented)
    assert rejected["source"] == "calcul" and "écarté" in rejected["note"]
    assert mb.unverified("Hausse de 7,3 % sur 3 mois", source) == ["7,3"]  # « 3 mois » est une durée, pas une mesure
    broken = mb.build(listing, settings, ask=lambda *a: (_ for _ in ()).throw(RuntimeError("panne")))
    assert broken["source"] == "calcul" and "n'a pas répondu" in broken["note"]
    assert mb.build({"assets": [], "categories": []})["titre"] == "Catalogue vide"


def test_deuxieme_source_symboles_lecture_et_sonde():
    import requests

    import stooq

    assert [stooq.symbol(t) for t in ("AAPL", "MC.PA", "^GSPC", "BTC-USD", "EURUSD=X", "GC=F", "BRK-B", "SAP.DE")] == \
        ["aapl.us", "mc.fr", "^spx", "btc.v", "eurusd", "gc.f", "brk-b.us", "sap.de"]
    assert stooq.symbol("^INCONNU") is None and stooq.symbol("XYZ.ZZ") is None and stooq.symbol("BTC-EUR") is None
    csv = "Date,Open,High,Low,Close,Volume\n2026-12-22,728.9,729.1,724.5,728.7,100\n2026-12-23,728.5,734.8,726.9,734.44,120\n"
    frame = stooq.parse(csv)
    assert len(frame) == 2 and frame["Close"].iloc[-1] == 734.44
    with pytest.raises(stooq.StooqError):
        stooq.parse("No data")
    with pytest.raises(stooq.StooqError):
        stooq.parse("Exceeded the daily hits limit")

    class Reply:
        def __init__(self, text, status=200): self.text, self.status_code = text, status

    def get(url, params=None, headers=None, timeout=None):
        if params["s"] == "aapl.us": return Reply("No data")
        if params["s"] == "mc.fr": raise requests.ConnectionError("coupure")
        if params["s"] == "btc.v": return Reply("", 503)
        return Reply(csv)

    lines = {l["ticker"]: l for l in stooq.probe({"SPY": ("2026-12-23", 734.44), "^GSPC": ("2026-12-23", 700.0), "GC=F": ("2026-12-24", 3600.0)},
                                                tickers=("SPY", "^GSPC", "GC=F", "AAPL", "MC.PA", "BTC-USD", "EURUSD=X", "^INCONNU"), get=get)}
    assert lines["SPY"]["status"] == "concorde" and lines["SPY"]["diff_pct"] == 0.0 and lines["SPY"]["rows"] == 2
    assert lines["^GSPC"]["status"] == "écart" and lines["^GSPC"]["diff_pct"] == pytest.approx(4.92)
    assert lines["GC=F"]["status"] == "date différente" and lines["EURUSD=X"]["status"] == "lu, sans point de comparaison"
    assert "réponse inattendue" in lines["AAPL"]["status"] and "injoignable" in lines["MC.PA"]["status"] and "503" in lines["BTC-USD"]["status"]
    assert lines["^INCONNU"]["status"] == "aucune correspondance de symbole"


def test_fiche_detaillee_d_un_actif_du_catalogue():
    import catalogue
    from tests.conftest import make_ohlcv

    frame = make_ohlcv(900, seed=3)
    row = catalogue.describe("AAA", "Actions", frame, {"name": "Société A", "currency": "EUR"})
    sheet = catalogue.detail(row, frame, {})
    assert len(sheet["history"]) == catalogue.DETAIL_SESSIONS == len(sheet["dates"]) and [r["horizon"] for r in sheet["ranges"]] == list(fc.HORIZONS)
    trend = sheet["trend"]
    assert trend["from_high_pct"] <= 0 <= trend["from_low_pct"] and trend["sma200_pct"] is not None and trend["year_pct"] is not None
    assert any("moyennes" in s or "moyenne" in s for s in sheet["reading"]) and sheet["reading"][-1].startswith("La tendance décrit le passé")
    assert all(r["low"] < float(frame["Close"].iloc[-1]) < r["high"] for r in sheet["ranges"])
    # Historique court : pas de fourchette, et la fiche le dit au lieu d'inventer.
    short = catalogue.detail(row, frame.iloc[-40:], {})
    assert short["ranges"] == [] and "trop court" in short["reading"][0]
    assert catalogue.safe_name("^FCHI") == "_FCHI" and catalogue.safe_name("GC=F") == "GC_F" and catalogue.safe_name("MC.PA") == "MC.PA"
    built = catalogue.build({"Actions": ["AAA"]}, fetch=lambda t: (frame, {"name": "Société A", "currency": "EUR"}), workers=1)
    assert set(built["details"]) == {"AAA"} and built["assets"][0]["ticker"] == "AAA"


def test_delai_attendu_selon_l_heure():
    import site_builder

    assert site_builder.refresh_minutes(datetime(2026, 12, 24, 9, 0, tzinfo=timezone.utc)) == 15    # jeudi, en séance
    assert site_builder.refresh_minutes(datetime(2026, 12, 24, 23, 0, tzinfo=timezone.utc)) == 120  # jeudi soir
    assert site_builder.refresh_minutes(datetime(2026, 12, 26, 9, 0, tzinfo=timezone.utc)) == 120   # samedi


def test_cout_du_resume_de_marche_compte_dans_le_suivi(tmp_path, monkeypatch):
    import site_builder

    state = tmp_path / "etat"
    state.mkdir()
    monkeypatch.setenv("WATCH_STATE_PATH", str(state / "watch.json"))
    month = datetime.now(timezone.utc).strftime("%Y-%m")
    (state / "catalogue.json").write_text(json.dumps({"assets": [], "summary_usage": {"month": month, "calls": 4, "cost_usd": 0.003}}), encoding="utf-8")
    watch = {"generated_at": "x", "usage": {"month": month, "calls": 10, "cost_usd": 0.004}, "signals": []}
    merged = site_builder._with_summary_cost(watch)
    assert merged["usage"] == {"month": month, "calls": 14, "cost_usd": 0.007} and watch["usage"]["calls"] == 10  # l'état du veilleur reste intact
    (state / "catalogue.json").write_text(json.dumps({"assets": [], "summary_usage": {"month": "2020-01", "calls": 4, "cost_usd": 0.003}}), encoding="utf-8")
    assert site_builder._with_summary_cost(watch) is watch and site_builder._with_summary_cost(None) is None  # autre mois : rien à ajouter


def test_compte_rendu_de_la_boucle_de_cadence(tmp_path, monkeypatch):
    import site_builder

    assert site_builder._cadence_log() == []  # hors GitHub : rien
    log = tmp_path / "journal.txt"
    log.write_text("2026-12-24T07:45:02Z | tour 3 | page | ok\nligne abîmée\n2026-12-24T08:00:01Z | tour 3 | relance | échec : HTTP 403 <b>refusé</b> | suite\n", encoding="utf-8")
    monkeypatch.setenv("CADENCE_LOG_PATH", str(log))
    lines = site_builder._cadence_log()
    assert [l["step"] for l in lines] == ["page", "relance"] and lines[0]["result"] == "ok"
    assert "<" not in lines[1]["result"] and "HTTP 403" in lines[1]["result"] and "suite" in lines[1]["result"]
    monkeypatch.setenv("CADENCE_LOG_PATH", str(tmp_path / "absent.txt"))
    assert site_builder._cadence_log() == []


def test_etat_des_automatisations(tmp_path, monkeypatch):
    import site_builder

    assert site_builder._workflows_state() is None  # hors GitHub
    (tmp_path / "automatisations.txt").write_text(
        "cadence.yml | 3 | push | queued | null | 2026-12-24T08:04:10Z\nsite.yml | 45 | push | completed | success | 2026-12-24T08:09:00Z\nligne abîmée\n", encoding="utf-8")
    (tmp_path / "erreurs.txt").write_text("ci.yml | lecture impossible\n\nHTTP 403 <b>x</b>\n", encoding="utf-8")
    monkeypatch.setenv("WORKFLOWS_STATE_DIR", str(tmp_path))
    state = site_builder._workflows_state()
    assert state["runs"][0] == {"workflow": "Cadence de la page", "number": "3", "event": "push", "status": "queued", "conclusion": "", "at": "2026-12-24T08:04:10Z"}
    assert state["runs"][1]["conclusion"] == "success" and len(state["runs"]) == 2
    assert state["errors"] == ["ci.yml | lecture impossible", "HTTP 403  b x /b"]


def test_assistant_de_discussion_publie_sans_aucune_cle(monkeypatch, tmp_path):
    """La page publie l'assistant (code, apparence, bibliothèque officielle d'Anthropic) ; aucun de ces fichiers ne contient de clé."""
    import re

    import data_provider
    import site_builder

    monkeypatch.setenv("WATCHLIST", "AAA")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-" + "x" * 40)   # même présentes dans l'environnement,
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-" + "y" * 40)      # les clés ne doivent jamais atteindre la page
    monkeypatch.setattr(data_provider, "fetch_closed_ohlcv", lambda ticker, **kwargs: (_frame(), "synthétique"))
    out = tmp_path / "site"
    site_builder.write_site(out)
    page = (out / "index.html").read_text(encoding="utf-8")
    assert 'src="chat.js"' in page and 'href="chat.css"' in page and "window.tableau" in page
    for name in ("chat.js", "chat.css", "vendor/anthropic-sdk.js", "investir.js"):
        assert (out / name).is_file() and (out / name).stat().st_size > 1000, name
    simulator = (out / "investir.js").read_text(encoding="utf-8")
    assert "innerHTML" not in simulator and "fetch(\"http" not in simulator          # texte jamais interprété, aucun appel extérieur
    assert json.loads((out / "data.json").read_text(encoding="utf-8"))["rules"] == {"max_position_pct": 20.0, "risk_per_trade_pct": 1.0, "round_trip_cost_pct": 0.2}
    secret = re.compile(r"sk-(ant|or)-[A-Za-z0-9_-]{20,}")
    for published in out.rglob("*"):
        if published.is_file() and published.suffix in (".js", ".css", ".html", ".json"):
            assert not secret.search(published.read_text(encoding="utf-8", errors="ignore")), published.name
    chat = (out / "chat.js").read_text(encoding="utf-8")
    # Le texte d'un modèle n'est jamais injecté comme du HTML, et le modèle par défaut est le moins cher.
    assert "innerHTML" not in chat and "outerHTML" not in chat and "insertAdjacentHTML" not in chat and "eval(" not in chat
    assert 'model: "claude-haiku-5-5"' in chat and "dangerouslyAllowBrowser: true" in chat
    # Seuls les deux services de modèles sont appelés, et la bibliothèque vient de la page elle-même.
    hosts = set(re.findall(r"https://([a-z0-9.-]+)/", chat))
    assert hosts <= {"openrouter.ai", "exemple.fr"} | {"api.anthropic.com"} and 'import("./vendor/anthropic-sdk.js")' in chat


def test_coffre_de_l_assistant(monkeypatch, tmp_path):
    """Les clés ne sont publiées que chiffrées, avec un code assez long ; un code faible ou absent ne publie rien."""
    import json
    import re

    import coffre
    import data_provider
    import site_builder

    code = "tulipe orage violon marée"
    sealed = coffre.seal({"anthropic": "sk-ant-api03-" + "a" * 30, "openrouter": "sk-or-v1-" + "b" * 30, "autre": "ignorée"}, code)
    assert sealed["cipher"] == "AES-256-GCM" and sealed["iterations"] >= 600_000 and sealed["services"] == ["anthropic", "openrouter"]
    assert "sk-" not in json.dumps(sealed)                                                   # rien en clair
    assert coffre.unseal(sealed, code) == {"anthropic": "sk-ant-api03-" + "a" * 30, "openrouter": "sk-or-v1-" + "b" * 30}
    assert coffre.unseal(sealed, "  " + code + " ") == coffre.unseal(sealed, code)           # espaces autour ignorés
    with pytest.raises(ValueError, match="code incorrect"):
        coffre.unseal(sealed, "tulipe orage violon maree")
    assert coffre.seal({"anthropic": "x" * 20}, code)["data"] != coffre.seal({"anthropic": "x" * 20}, code)["data"]  # sel et vecteur neufs à chaque fois
    for weak in ("1234", "soleil2024", "12345678901234567", "aaaaaaaaaaaaaaaaaa", ""):
        assert coffre.strength_problem(weak) is not None
        with pytest.raises(ValueError):
            coffre.seal({"anthropic": "sk-ant-x"}, weak)
    assert coffre.strength_problem(code) is None
    with pytest.raises(ValueError, match="aucune clé"):
        coffre.seal({"anthropic": ""}, code)

    # Dans la page : publié seulement avec un code solide ; jamais de clé en clair dans un fichier publié.
    monkeypatch.setenv("WATCHLIST", "AAA")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-" + "c" * 40)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-" + "d" * 40)
    monkeypatch.setattr(data_provider, "fetch_closed_ohlcv", lambda ticker, **kwargs: (_frame(), "synthétique"))
    out = tmp_path / "site"
    data = json.loads(site_builder.write_site(out).read_text(encoding="utf-8"))
    assert data["assistant"] == {"vault": False} and not (out / "cles.json").exists()        # pas de code : rien
    monkeypatch.setenv("CODE_ASSISTANT", "1234")
    data = json.loads(site_builder.write_site(out).read_text(encoding="utf-8"))
    assert data["assistant"]["vault"] is False and "au moins 14" in data["assistant"]["problem"] and not (out / "cles.json").exists()
    assert "1234" not in data["assistant"]["problem"]                                        # le code lui-même n'est jamais publié
    monkeypatch.setenv("CODE_ASSISTANT", code)
    data = json.loads(site_builder.write_site(out).read_text(encoding="utf-8"))
    assert data["assistant"] == {"vault": True, "services": ["anthropic", "openrouter"]}
    vault = json.loads((out / "cles.json").read_text(encoding="utf-8"))
    assert coffre.unseal(vault, code)["anthropic"] == "sk-ant-api03-" + "c" * 40
    secret = re.compile(r"sk-(ant|or)-[A-Za-z0-9_-]{20,}")
    for published in out.rglob("*"):
        if published.is_file() and published.suffix in (".js", ".css", ".html", ".json"):
            text = published.read_text(encoding="utf-8", errors="ignore")
            assert not secret.search(text) and code not in text, published.name
    # Le code retiré : le coffre publié auparavant disparaît.
    monkeypatch.delenv("CODE_ASSISTANT")
    site_builder.write_site(out)
    assert not (out / "cles.json").exists()
