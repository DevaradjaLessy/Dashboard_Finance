"""Tests du portefeuille et du risque, sur données de marché construites à la main (aucun réseau)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

import portfolio as pf
import portfolio_risk as pr
from config import get_settings

DATES = pd.bdate_range("2026-01-05", periods=200)


def market(**closes) -> pf.MarketData:
    """Marché fictif : AAA en euros, BBB en dollars (1 USD = 0,90 EUR, puis 0,99 après le 100e jour)."""
    m = pf.MarketData(base="EUR")
    for ticker, values in closes.items():
        series = pd.Series(values, index=DATES[: len(values)], dtype=float)
        m.prices[ticker] = series
        m.adjusted[ticker] = series
        m.meta[ticker] = {"name": f"Société {ticker}", "instrument_type": "EQUITY",
                          "currency": "USD" if ticker == "BBB" else "EUR"}
    m.fx["USD"] = pd.Series([0.90] * 100 + [0.99] * 100, index=DATES)
    return m


def tx(day: int, ticker: str, kind: str, quantity: float, price: float, fees: float = 0.0, currency: str = "EUR"):
    return pf.Transaction(trade_date=DATES[day].strftime("%Y-%m-%d"), ticker=ticker, kind=kind,
                          quantity=quantity, price=price, fees=fees, currency=currency)


def flat(value: float, n: int = 200) -> list[float]:
    return [value] * n


# --- Journal ---------------------------------------------------------------------------
def test_journal_controles(tmp_path):
    db = tmp_path / "p.db"
    first = pf.add_transaction(tx(0, "aaa", "achat", 10, 100, 5), db)
    assert pf.list_transactions(db)[0].ticker == "AAA"
    with pytest.raises(pf.PortfolioError):
        pf.add_transaction(tx(1, "AAA", "VENTE", 11, 100), db)  # plus que détenu
    with pytest.raises(pf.PortfolioError):
        pf.add_transaction(tx(1, "AAA", "ACHAT", 0, 100), db)
    with pytest.raises(pf.PortfolioError):
        pf.add_transaction(tx(1, "AAA", "ACHAT", 1, -5), db)
    with pytest.raises(pf.PortfolioError):
        pf.add_transaction(pf.Transaction(trade_date="2999-01-01", ticker="AAA", kind="ACHAT",
                                          quantity=1, price=1, currency="EUR"), db)
    pf.add_transaction(tx(5, "AAA", "VENTE", 10, 110), db)
    with pytest.raises(pf.PortfolioError):
        pf.delete_transaction(first, db)  # la vente deviendrait impossible
    assert len(pf.list_transactions(db)) == 2


def test_fiche_actif(tmp_path):
    db = tmp_path / "p.db"
    pf.save_asset("aaa", db, sector="Luxe", zone="Europe", ter_pct=0.2)
    assert pf.get_assets(db)["AAA"]["sector"] == "Luxe"
    with pytest.raises(pf.PortfolioError):
        pf.save_asset("AAA", db, mot_de_passe="x")


# --- Positions -------------------------------------------------------------------------
def test_prix_de_revient_vente_partielle_et_dividende():
    m = market(AAA=flat(120))
    journal = [
        tx(0, "AAA", "ACHAT", 10, 100, fees=10),   # coût 1 010
        tx(10, "AAA", "ACHAT", 10, 110, fees=10),  # coût 1 110 -> 2 120 pour 20 titres
        tx(20, "AAA", "VENTE", 5, 130, fees=5),    # encaisse 645, coût sorti 530 -> +115
        tx(30, "AAA", "DIVIDENDE", 0, 30),
    ]
    summary = pf.summarize(journal, m, today=DATES[-1].date())
    position = summary.positions[0]
    assert position.quantity == 15
    assert position.avg_cost == pytest.approx(106.0)
    assert position.invested_base == pytest.approx(1590.0)
    assert position.realized_base == pytest.approx(115.0)
    assert position.dividends_base == 30.0
    assert position.value_base == pytest.approx(1800.0)
    assert position.pnl_base == pytest.approx(210.0)
    assert summary.total_gain_base == pytest.approx(210 + 115 + 30)
    assert summary.fees_base == 25.0 and position.weight_pct == 100.0


def test_effet_de_change():
    m = market(BBB=flat(100))
    summary = pf.summarize([tx(0, "BBB", "ACHAT", 10, 100, currency="USD")], m, today=DATES[-1].date())
    position = summary.positions[0]
    assert position.invested_base == pytest.approx(900.0)  # 1 000 USD à 0,90
    assert position.value_base == pytest.approx(990.0)  # 1 000 USD à 0,99
    assert position.pnl_pct == pytest.approx(10.0)  # gain dû au seul dollar
    assert position.pnl_local_pct == pytest.approx(0.0)
    assert summary.by_currency[0].label == "USD"


def test_cours_manquant_ou_perime():
    m = market(AAA=flat(100, 50))  # cotation arrêtée au 50e jour
    journal = [tx(0, "AAA", "ACHAT", 1, 100), tx(0, "ZZZ", "ACHAT", 1, 100)]
    summary = pf.summarize(journal, m, today=DATES[-1].date())
    assert summary.missing == ["ZZZ"]
    assert {p.ticker: p.stale for p in summary.positions} == {"AAA": True, "ZZZ": True}


# --- Performance -----------------------------------------------------------------------
def test_performance_insensible_aux_apports():
    prices = [100.0] * 50 + [110.0] * 150  # +10 % au 50e jour, rien d'autre
    m = market(AAA=prices)
    lump = pf.value_history([tx(0, "AAA", "ACHAT", 10, 100)], m)
    assert lump["index"].iloc[-1] == pytest.approx(110.0)
    # Gros versement APRÈS la hausse : la valeur double, la performance ne bouge pas.
    later = pf.value_history([tx(0, "AAA", "ACHAT", 10, 100), tx(100, "AAA", "ACHAT", 100, 110)], m)
    assert later["index"].iloc[-1] == pytest.approx(110.0)
    assert later["value"].iloc[-1] == pytest.approx(110 * 110)
    assert later["flow"].sum() == pytest.approx(1000 + 11000)


def test_frais_et_dividendes_dans_la_performance():
    m = market(AAA=flat(100))
    history = pf.value_history([tx(0, "AAA", "ACHAT", 10, 100, fees=20), tx(50, "AAA", "DIVIDENDE", 0, 51)], m)
    # 1 020 déboursés pour 1 000 de titres (-1,96 %), puis 51 de dividende (+5,1 %).
    assert history["index"].iloc[0] == pytest.approx(100 * 1000 / 1020)
    assert history["index"].iloc[-1] == pytest.approx(100 * 1000 / 1020 * 1.051)


def test_etalon_indice_et_tableau():
    m = market(AAA=flat(100), IDX=[100.0] * 100 + [120.0] * 100)
    history = pf.value_history([tx(0, "AAA", "ACHAT", 10, 100), tx(150, "AAA", "ACHAT", 10, 100)], m)
    equivalent = pf.benchmark_equivalent(history, m.adjusted["IDX"])
    # 1 000 placés à 100 (devenus 1 200) + 1 000 placés à 120.
    assert equivalent.iloc[-1] == pytest.approx(2200.0)
    table = pf.performance_table(history["index"], m.adjusted["IDX"])
    origin = next(r for r in table if r["Période"] == "Depuis l'origine")
    assert origin["Portefeuille (%)"] == 0.0 and origin["Indice de référence (%)"] == pytest.approx(20.0)
    assert not any(r["Période"] == "1 an" for r in table)  # portefeuille plus jeune qu'un an


# --- Risque ----------------------------------------------------------------------------
def random_walk(seed: int, n: int = 200) -> list[float]:
    rng = np.random.default_rng(seed)
    return list(100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))))


def test_risque_concentration_et_correlation():
    a = random_walk(1)
    m = market(AAA=a, CCC=[x * 2 for x in a], DDD=random_walk(2), **{"IWDA.AS": random_walk(1)})
    journal = [tx(0, "AAA", "ACHAT", 60, a[0]), tx(0, "CCC", "ACHAT", 10, 2 * a[0]), tx(0, "DDD", "ACHAT", 10, 100)]
    summary = pf.summarize(journal, m, today=DATES[-1].date())
    report = pr.assess(summary, m, get_settings())
    assert report.available and report.n_sessions == 199
    assert ("AAA", "CCC", 1.0) in report.high_pairs
    assert any("AAA pèse" in w for w in report.warnings)
    assert any("AAA et CCC" in w for w in report.warnings)
    assert report.effective_positions < 2.5 and report.top_weight_pct > 60
    assert report.max_drawdown_pct <= 0 and report.cvar95_1d_pct <= report.var95_1d_pct <= 0
    assert report.beta == pytest.approx(0.89, abs=0.12)  # AAA et CCC suivent l'indice, DDD non
    crash = next(s for s in report.stress if "indice de référence perd 20" in s.scenario)
    assert crash.loss_pct == pytest.approx(report.beta * -20, abs=0.11)


def test_risque_de_change_et_cas_vides():
    m = market(BBB=random_walk(3))
    summary = pf.summarize([tx(0, "BBB", "ACHAT", 10, 100, currency="USD")], m, today=DATES[-1].date())
    report = pr.assess(summary, m, get_settings())
    assert report.foreign_pct == 100.0
    fx = next(s for s in report.stress if "devises étrangères" in s.scenario)
    assert fx.loss_pct == -10.0 and fx.loss_base == pytest.approx(-0.10 * summary.value_base, abs=0.02)
    assert any("dépend du USD" in w for w in report.warnings)

    empty = pf.summarize([], market(AAA=flat(100)), today=DATES[-1].date())
    assert not pr.assess(empty, m, get_settings()).available

    short = market(AAA=flat(100, 30))
    summary = pf.summarize([tx(0, "AAA", "ACHAT", 1, 100)], short, today=DATES[29].date())
    assert not pr.assess(summary, short, get_settings()).available


# --- Taille de position ------------------------------------------------------------------
def test_taille_de_position():
    size = pr.size_position(capital=10_000, entry=50, stop=45, risk_pct=1, max_position_pct=20)
    assert size.quantity == 20 and size.amount_base == 1000 and size.risk_base == 100
    assert size.risk_pct == 1.0 and size.position_pct == 10.0 and not size.capped

    capped = pr.size_position(capital=10_000, entry=100, stop=99, risk_pct=1, max_position_pct=20)
    assert capped.capped and capped.quantity == 20 and capped.risk_pct == pytest.approx(0.2)

    with_fees = pr.size_position(capital=10_000, entry=50, stop=45, risk_pct=1, fee_per_order=5)
    assert with_fees.quantity == 18 and with_fees.risk_base == 100.0  # 18 × 5 + 10 de frais

    dollars = pr.size_position(capital=10_000, entry=50, stop=45, risk_pct=1, fx_rate=0.9)
    assert dollars.quantity == 22  # 100 / (5 × 0,9)

    crypto = pr.size_position(capital=1_000, entry=40_000, stop=36_000, risk_pct=1, allow_fractions=True)
    assert crypto.quantity == pytest.approx(0.0025) and crypto.position_pct == 10.0
    assert pr.size_position(capital=1_000, entry=40_000, stop=36_000).quantity == 0

    tiny = pr.size_position(capital=500, entry=50, stop=45, risk_pct=1, fee_per_order=5)
    assert tiny.quantity == 0 and "frais" in tiny.warnings[0]
    with pytest.raises(ValueError):
        pr.size_position(capital=1000, entry=50, stop=55)


def test_plafond_par_position_ne_vise_pas_les_fonds():
    a = random_walk(1)
    m = market(AAA=a, DDD=random_walk(2))
    m.meta["AAA"]["instrument_type"] = "ETF"
    summary = pf.summarize([tx(0, "AAA", "ACHAT", 90, a[0]), tx(0, "DDD", "ACHAT", 10, 100)], m, today=DATES[-1].date())
    report = pr.assess(summary, m, get_settings())
    assert not any("AAA pèse" in w for w in report.warnings)
    assert not any("Diversification faible" in w for w in report.warnings)


def test_cours_en_retard_signale():
    m = market(AAA=flat(100), DDD=flat(100, 196))  # DDD s'arrête quatre séances plus tôt
    summary = pf.summarize([tx(0, "AAA", "ACHAT", 1, 100), tx(0, "DDD", "ACHAT", 1, 100)], m, today=DATES[-1].date())
    assert len(summary.late) == 1 and summary.late[0].startswith("DDD")
    assert any("Cours en retard pour DDD" in w for w in pr.assess(summary, m, get_settings()).warnings)
