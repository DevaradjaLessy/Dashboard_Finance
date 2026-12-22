"""Tests du simulateur d'investissement et de la comparaison d'ETF (aucun réseau)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import etf
import portfolio as pf
import simulator as sim


# --- Projection ------------------------------------------------------------------------
def test_projection_interets_composes():
    rows = sim.project(initial=1000, monthly=0, years=10, annual_return_pct=7)
    assert rows[-1].capital == pytest.approx(1000 * 1.07**10, rel=1e-6)
    assert rows[-1].contributed == 1000 and len(rows) == 10

    flat = sim.project(initial=0, monthly=100, years=2, annual_return_pct=0)
    assert flat[-1].capital == 2400 and flat[-1].gains == 0

    # Versements mensuels : valeur future d'une rente, versement en début de mois.
    r = 1.06 ** (1 / 12) - 1
    expected = 100 * (1 + r) * ((1 + r) ** 120 - 1) / r
    assert sim.project(0, 100, 10, 6)[-1].capital == pytest.approx(expected, rel=1e-6)


def test_projection_frais_impot_dividendes():
    base = sim.project(10_000, 0, 20, 6)[-1]
    with_fees = sim.project(10_000, 0, 20, 6, annual_fee_pct=1.5)[-1]
    assert with_fees.capital < base.capital * 0.78  # 1,5 % par an coûte plus d'un cinquième sur 20 ans

    entry = sim.project(1000, 0, 1, 0, entry_fee_pct=2)[-1]
    assert entry.capital == pytest.approx(980.0) and entry.contributed == 1000

    taxed = sim.project(1000, 0, 10, 7, tax_pct=30)[-1]
    assert taxed.net_if_sold == pytest.approx(taxed.capital - 0.30 * taxed.gains, abs=0.01)
    loss = sim.project(1000, 0, 5, -5, tax_pct=30)[-1]
    assert loss.net_if_sold == loss.capital  # pas d'impôt sur une perte

    paid_out = sim.project(10_000, 0, 10, 6, dividend_yield_pct=3, reinvest_dividends=False, tax_pct=30)[-1]
    assert paid_out.capital < base.capital and paid_out.dividends_paid > 0
    with pytest.raises(ValueError):
        sim.project(1000, 0, 0, 5)


# --- Stratégies sur historique ------------------------------------------------------------
def series(values, start="2020-01-01") -> pd.Series:
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def test_strategies_sur_cours_constants_et_hausse_reguliere():
    flat = series([100.0] * 520)
    latest, rolling = sim.compare_strategies(flat, total=12_000, months=12)
    by_key = {r.key: r for r in latest}
    assert all(by_key[k].gain_pct == 0.0 for k in ("unique", "mensuel", "hebdomadaire", "progressif"))
    assert by_key["correction"].orders == 0 and by_key["correction"].cash_left == pytest.approx(12_000)
    assert by_key["unique"].orders == 1 and by_key["mensuel"].orders in (12, 13)

    rising = series(100 * 1.0005 ** np.arange(780))
    latest, rolling = sim.compare_strategies(rising, total=12_000, months=12)
    by_key = {r.key: r for r in latest}
    # En hausse continue, entrer tout de suite fait toujours mieux qu'étaler.
    assert by_key["unique"].gain_pct > by_key["progressif"].gain_pct > by_key["mensuel"].gain_pct > 0
    monthly = next(r for r in rolling if r.key == "mensuel")
    assert monthly.beat_lump_sum_pct == 0.0 and monthly.n_windows >= 12


def test_strategie_correction_et_frais():
    prices = series([100.0] * 260 + [85.0] * 260)  # chute de 15 % à mi-parcours
    latest, _ = sim.compare_strategies(prices, total=12_000, months=12, fee_per_order=10)
    by_key = {r.key: r for r in latest}
    dip = by_key["correction"]
    assert dip.orders >= 1 and dip.avg_price == pytest.approx(85.0)
    assert by_key["mensuel"].fees == 10 * by_key["mensuel"].orders
    assert by_key["hebdomadaire"].fees > by_key["mensuel"].fees  # plus d'ordres, plus de frais
    with pytest.raises(ValueError):
        sim.compare_strategies(prices, 1000, 60)  # historique trop court pour 5 ans


# --- Monte-Carlo -----------------------------------------------------------------------
def test_monte_carlo():
    constant = pd.Series([0.01] * 60)
    result = sim.monte_carlo(constant, initial=1000, monthly=0, years=5, n_paths=200)
    assert result.p10[-1] == result.p90[-1] == pytest.approx(1000 * 1.01**60, abs=0.01)
    assert result.prob_loss_pct == 0.0

    rng = np.random.default_rng(3)
    noisy = pd.Series(rng.normal(0.005, 0.05, 120))
    result = sim.monte_carlo(noisy, initial=10_000, monthly=100, years=10, n_paths=500, seed=1)
    assert result.p10[-1] < result.p25[-1] < result.p50[-1] < result.p75[-1] < result.p90[-1]
    assert result.contributed[-1] == 10_000 + 100 * 120 and 0 <= result.prob_loss_pct <= 100
    again = sim.monte_carlo(noisy, initial=10_000, monthly=100, years=10, n_paths=500, seed=1)
    assert again.p50 == result.p50  # même graine, même résultat
    with pytest.raises(ValueError):
        sim.monte_carlo(pd.Series([0.01] * 10), 1000, 0, 5)
    # Historique plus court que l'horizon : le résultat le dit.
    assert "plus court" in sim.monte_carlo(noisy, 1000, 0, 20, n_paths=50).warning
    assert sim.monte_carlo(noisy, 1000, 0, 5, n_paths=50).warning == ""


def test_rendements_mensuels_excluent_le_mois_en_cours():
    dates = pd.bdate_range("2026-01-01", "2026-03-06")
    daily = pd.Series([{1: 100.0, 2: 110.0, 3: 121.0}[d.month] for d in dates], index=dates)
    monthly = sim.monthly_returns(daily)
    assert list(monthly.round(4)) == [0.1]  # janvier -> février ; mars, incomplet, exclu


# --- Comparaison d'ETF ------------------------------------------------------------------
def etf_market() -> pf.MarketData:
    dates = pd.bdate_range("2021-01-04", periods=1400)
    rng = np.random.default_rng(5)
    base = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, 1400)))
    m = pf.MarketData(base="EUR")
    data = {
        "AAA": base,                                        # référence
        "BBB": base * 0.9998 ** np.arange(1400),            # même indice, plus cher : -5 % par an environ
        "CCC": 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.012, 1400))),  # autre marché
        "USD1": base / 2,                                   # même fonds coté en dollars
    }
    # Autre place de cotation : mêmes cours, mais publiés avec un jour de décalage.
    data["DECALE"] = np.r_[base[0], base[:-1]]
    for ticker, values in data.items():
        m.adjusted[ticker] = pd.Series(values, index=dates)
        m.prices[ticker] = m.adjusted[ticker]
        m.meta[ticker] = {"name": ticker, "instrument_type": "ETF", "currency": "USD" if ticker == "USD1" else "EUR"}
    m.fx["USD"] = pd.Series(0.9, index=dates)
    return m


def test_comparaison_ecart_de_suivi_et_doublons():
    m = etf_market()
    result = etf.compare(["AAA", "BBB", "CCC", "USD1"], m, {"BBB": {"ter_pct": 0.5}})
    lines = {line.ticker: line for line in result.lines}
    assert result.reference == "AAA" and lines["AAA"].tracking_difference_pct is None
    assert lines["BBB"].tracking_difference_pct < -3  # le fonds plus cher décroche
    assert lines["BBB"].tracking_error_pct < 0.5 < lines["CCC"].tracking_error_pct
    assert lines["BBB"].fee_cost_10y == pytest.approx(10_000 * (1 - 0.995**10), abs=1)
    assert lines["USD1"].perf_1y_pct == pytest.approx(lines["AAA"].perf_1y_pct, abs=0.01)  # conversion faite
    pairs = {(a, b) for a, b, _ in result.duplicates}
    assert ("AAA", "BBB") in pairs and ("AAA", "USD1") in pairs and ("AAA", "CCC") not in pairs
    assert lines["AAA"].perf_5y_annual_pct is not None and result.common_years > 5

    # Un décalage d'un jour entre deux places ne masque pas le doublon.
    shifted = etf.compare(["AAA", "DECALE"], m)
    assert [(a, b) for a, b, _ in shifted.duplicates] == [("AAA", "DECALE")]
    assert shifted.lines[1].tracking_error_pct < 6

    chart = etf.normalized(["AAA", "CCC"], m)
    assert list(chart.iloc[0]) == [100.0, 100.0]


def test_comparaison_actifs_manquants():
    m = etf_market()
    result = etf.compare(["ZZZ", "AAA"], m)
    assert result.reference == "AAA" and any("ZZZ" in note for note in result.notes)
    short = pf.MarketData(base="EUR")
    assert etf.compare(["AAA"], short).lines == []
