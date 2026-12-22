"""Tests de l'analyse fondamentale sur des comptes construits à la main (aucun réseau)."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest

import fundamentals as F

YEARS = [pd.Timestamp("2025-12-31"), pd.Timestamp("2024-12-31"), pd.Timestamp("2023-12-31"), pd.Timestamp("2022-12-31")]
TODAY = datetime(2026, 6, 30)


def statements(**overrides):
    income = pd.DataFrame(
        {
            "Total Revenue": [1000.0, 800.0, 640.0, 512.0],
            "Gross Profit": [600.0, 480.0, 380.0, 300.0],
            "Operating Income": [200.0, 150.0, 110.0, 80.0],
            "EBIT": [200.0, 150.0, 110.0, 80.0],
            "EBITDA": [250.0, 190.0, 140.0, 100.0],
            "Net Income Common Stockholders": [120.0, 90.0, 60.0, 40.0],
            "Diluted EPS": [12.0, 9.0, 6.0, 4.0],
            "Interest Expense": [20.0, 20.0, 20.0, 20.0],
            "Pretax Income": [180.0, 130.0, 90.0, 60.0],
            "Tax Provision": [45.0, 32.5, 22.5, 15.0],
        },
        index=YEARS,
    ).T
    balance = pd.DataFrame(
        {
            "Common Stock Equity": [600.0, 500.0, 420.0, 370.0],
            "Total Debt": [400.0, 380.0, 350.0, 300.0],
            "Cash Cash Equivalents And Short Term Investments": [150.0, 120.0, 100.0, 90.0],
            "Invested Capital": [1000.0, 880.0, 770.0, 670.0],
            "Ordinary Shares Number": [10.0, 10.0, 10.0, 10.0],
            "Current Assets": [500.0, 450.0, 400.0, 350.0],
            "Current Liabilities": [250.0, 240.0, 230.0, 220.0],
        },
        index=YEARS,
    ).T
    cashflow = pd.DataFrame({"Free Cash Flow": [100.0, 70.0, 50.0, 30.0]}, index=YEARS).T
    for name, values in overrides.items():
        frame = {"income": income, "balance": balance, "cashflow": cashflow}[name.split("__")[0]]
        frame.loc[name.split("__")[1]] = values
    return income, balance, cashflow


def prices() -> pd.Series:
    # 60 en fin 2022, 90 fin 2023, 180 fin 2024, 240 fin 2025, 300 aujourd'hui.
    index = pd.to_datetime(["2022-12-30", "2023-12-29", "2024-12-31", "2025-12-31", "2026-06-29"])
    return pd.Series([60.0, 90.0, 180.0, 240.0, 300.0], index=index)


def test_ratios_calcules():
    income, balance, cashflow = statements()
    f = F.build("TEST", income, balance, cashflow, prices=prices(), name="Société test", currency="EUR", today=TODAY)
    assert f.last_fiscal_year == "2025-12-31" and not f.stale and f.price == 300.0
    assert f.market_cap == 3000.0
    # Croissance
    assert f.revenue_growth_pct == 25.0 and f.net_income_growth_pct == pytest.approx(33.3)
    assert f.revenue_cagr_3y_pct == 25.0 and f.eps_growth_pct == pytest.approx(33.3)
    # Rentabilité
    assert (f.gross_margin_pct, f.operating_margin_pct, f.net_margin_pct, f.fcf_margin_pct) == (60.0, 20.0, 12.0, 10.0)
    assert f.roe_pct == pytest.approx(120 / 550 * 100, abs=0.06)
    assert f.roic_pct == pytest.approx(200 * 0.75 / 940 * 100, abs=0.06)  # impôt de 25 %
    # Bilan
    assert f.net_debt == 250.0 and f.net_debt_to_ebitda == 1.0 and f.debt_to_equity == pytest.approx(0.67)
    assert f.interest_coverage == 10.0 and f.current_ratio == 2.0
    # Valorisation
    assert f.per == 25.0 and f.per_basis == "dernier exercice"
    assert [y.per_at_close for y in f.years] == [20.0, 20.0, 15.0, 15.0] and f.per_median_history == 17.5
    assert f.peg == pytest.approx(0.75) and f.price_to_book == 5.0 and f.price_to_sales == 3.0
    assert f.ev_to_ebitda == 13.0 and f.fcf_yield_pct == pytest.approx(3.33)
    assert f.missing == []


def test_signaux_de_lecture():
    income, balance, cashflow = statements()
    f = F.build("TEST", income, balance, cashflow, prices=prices(), today=TODAY)
    texts = " | ".join(f"{s.tone}: {s.text}" for s in f.signals)
    assert "favorable: Chiffre d'affaires : +25,0 %" in texts
    assert "favorable: Marge opérationnelle en hausse" in texts
    assert "favorable: Dette nette : 1,0 fois l'EBITDA" in texts
    assert "défavorable: PER de 25,0, contre une médiane de 17,5" in texts  # +43 % au-dessus de l'historique


def test_societe_deficitaire_et_donnees_absentes():
    income, balance, cashflow = statements(
        **{"income__Net Income Common Stockholders": [-50.0, 90.0, 60.0, 40.0],
           "income__Diluted EPS": [-5.0, 9.0, 6.0, 4.0],
           "cashflow__Free Cash Flow": [-30.0, 70.0, 50.0, 30.0]}
    )
    income = income.drop(index=["EBITDA", "Interest Expense"])
    f = F.build("TEST", income, balance, cashflow, prices=prices(), today=TODAY)
    assert f.per is None and f.peg is None and f.eps_growth_pct is not None
    assert f.net_debt_to_ebitda is None and f.ev_to_ebitda is None and f.interest_coverage is None
    assert "PER" in f.missing and "dette nette / EBITDA" in f.missing
    tones = {s.text: s.tone for s in f.signals}
    assert tones["Société déficitaire sur le dernier exercice."] == "défavorable"
    assert any("Flux de trésorerie disponible négatif" in text for text in tones)
    # Croissance non calculée depuis une base négative.
    assert F._growth(10.0, -5.0) is None and F._growth(None, 5.0) is None


def test_benefice_sur_douze_mois_glissants():
    income, balance, cashflow = statements()
    quarters = pd.DataFrame(
        {"Diluted EPS": [5.0, 4.0, 3.5, 2.5]},
        index=pd.to_datetime(["2026-03-31", "2025-12-31", "2025-09-30", "2025-06-30"]),
    ).T
    f = F.build("TEST", income, balance, cashflow, quarterly_income=quarters, prices=prices(), today=TODAY)
    assert f.per_basis == "12 derniers mois" and f.per == 20.0  # 300 / 15
    # Trimestres pas plus récents que le dernier exercice : on garde l'exercice.
    old = quarters.copy(); old.columns = pd.to_datetime(["2025-12-31", "2025-09-30", "2025-06-30", "2025-03-31"])
    assert F.build("TEST", income, balance, cashflow, quarterly_income=old, prices=prices(), today=TODAY).per_basis == "dernier exercice"


def test_dividendes_rythme_et_arret():
    income, balance, cashflow = statements()
    # Acompte et solde chaque année : le versement de décembre 2025 ne doit pas être compté deux fois.
    paid = pd.Series([2.0, 3.0, 2.0, 4.0], index=pd.to_datetime(["2025-04-28", "2025-12-02", "2026-04-28", "2026-06-20"]))
    f = F.build("TEST", income, balance, cashflow, prices=prices(), dividends=paid, today=TODAY)
    assert f.dividend_yield_pct == 2.0 and f.payout_ratio_pct == 50.0  # (2 + 4) / 300 et 6 / 12

    stopped = pd.Series([2.0], index=pd.to_datetime(["2024-04-28"]))
    f = F.build("TEST", income, balance, cashflow, prices=prices(), dividends=stopped, today=TODAY)
    assert f.dividend_yield_pct is None

    huge = pd.Series([10.0, 10.0], index=pd.to_datetime(["2025-06-01", "2026-06-01"]))
    f = F.build("TEST", income, balance, cashflow, prices=prices(), dividends=huge, today=TODAY)
    assert any("n'est pas couvert" in s.text for s in f.signals) is False  # 10 < 12 : couvert
    assert f.payout_ratio_pct == 83.0


def test_comptes_perimes_et_absents():
    income, balance, cashflow = statements()
    f = F.build("TEST", income, balance, cashflow, prices=prices(), today=datetime(2028, 1, 1))
    assert f.stale and any("plus de 18 mois" in note for note in f.notes)
    with pytest.raises(F.FundamentalsError):
        F.build("ETF", pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
