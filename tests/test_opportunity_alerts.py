"""Tests de la fiche de décision (fourchettes, score, scénarios) et des alertes (aucun réseau)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

import alerts
import fundamentals as F
import opportunity as op
from agents import quant_agent as qa
from config import get_settings
from tests.conftest import make_ohlcv
from tests.test_fundamentals import TODAY, prices, statements


@pytest.fixture(scope="module")
def quant():
    report, data = qa.analyze("TEST", make_ohlcv(), "synthétique", get_settings())
    return report, data


def accounts(**overrides) -> F.Fundamentals:
    income, balance, cashflow = statements(**overrides)
    return F.build("TEST", income, balance, cashflow, prices=prices(), currency="EUR", today=TODAY)


# --- Fourchettes ------------------------------------------------------------------------
def test_fourchettes_de_cours(quant):
    _, data = quant
    close = data["Close"]
    ranges = op.price_ranges(close)
    price = float(close.iloc[-1])
    assert [r.horizon for r in ranges] == ["1 semaine", "1 mois", "3 mois"]
    widths = [r.high - r.low for r in ranges]
    assert widths[0] < widths[1] < widths[2]  # plus l'horizon est long, plus la fourchette est large
    assert all(r.low < price < r.high for r in ranges)
    assert ranges[0].prob_loss_10_pct <= ranges[2].prob_loss_10_pct <= 50
    # Jours calendaires convertis en séances (jeu d'essai sans jour férié : 261 séances par an).
    assert [op.horizon_bars(close, d) for d in (7, 30, 91)] == [5, 21, 65]
    # Bornes = quantiles 10 % et 90 % du passé de l'actif, en écarts-types prévus.
    bars = op.horizon_bars(close, 30)
    outcomes = op.standardized_outcomes(close, bars)
    q_low, q_high, calibrated = op.range_quantiles(outcomes)
    sigma = op.ewma_volatility(close) * np.sqrt(bars)
    assert calibrated and ranges[1].calibrated
    assert ranges[1].low == pytest.approx(price * (1 + q_low * sigma), rel=1e-6)
    assert ranges[1].high == pytest.approx(price * (1 + q_high * sigma), rel=1e-6)
    assert ((outcomes >= q_low) & (outcomes <= q_high)).mean() == pytest.approx(0.80, abs=0.04)


def test_fourchettes_crypto_et_historique_court():
    # Actif coté 7 jours sur 7 : « 3 mois » fait 91 séances, pas 63.
    rng = np.random.default_rng(4)
    daily = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.03, 1500))), index=pd.date_range("2022-01-01", periods=1500))
    assert [op.horizon_bars(daily, d) for d in (7, 30, 91)] == [7, 30, 91]
    assert op.bars_per_year(daily) == pytest.approx(365.25, abs=1)
    ranges = op.price_ranges(daily)
    # 1 500 jours ne donnent que 16 fenêtres de 91 jours : trop peu pour calibrer, on le dit.
    assert ranges[0].calibrated and not ranges[2].calibrated
    assert op.range_quantiles(np.zeros(10)) == (-op.Z80, op.Z80, False)


def test_couverture_des_fourchettes_sur_marche_aleatoire():
    """Sur des rendements gaussiens, une fourchette à 80 % doit contenir le cours environ 80 % du temps."""
    rng = np.random.default_rng(11)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 6000))), index=pd.bdate_range("2000-01-03", periods=6000))
    inside = total = 0
    for end in range(1000, 5900, 21):
        r = op.price_ranges(close.iloc[: end + 1])[1]
        inside += r.low <= close.iloc[end + 21] <= r.high
        total += 1
    assert 0.74 <= inside / total <= 0.86


# --- Score ------------------------------------------------------------------------------
def test_score_explicable_et_ponderations(quant):
    report, data = quant
    card = op.build_card(report, data["Close"], accounts())
    assert card.kind == "société" and 0 <= card.score <= 100
    # Sans repères de marché (jeu d'essai hors ligne), la composante « contexte » est absente.
    assert sum(card.component_max.values()) == (100 if report.context else 90)
    for component, points in card.component_scores.items():
        own = [c for c in card.checks if c.component == component]
        assert points == pytest.approx(card.component_max[component] * sum(c.passed for c in own) / len(own), abs=0.06)
    assert all(c.detail for c in card.checks) and card.category in op.CATEGORIES
    comptes = [c for c in card.checks if c.component == "comptes"]
    assert len(comptes) == 5 and all(c.passed == 1.0 for c in comptes)  # société saine du jeu d'essai

    without = op.build_card(report, data["Close"], None)
    assert without.kind == "autre" and "comptes" not in without.component_max
    assert any("Pas de comptes" in note for note in without.notes)


def test_categories(quant):
    report, data = quant
    assert op._category(85, 0.8, 0.8, False, 20)[0] == "Opportunité intéressante"
    assert op._category(70, 0.8, 0.8, False, 20)[0] == "Achat à étudier"
    assert op._category(55, 0.8, 0.2, False, 20)[0] == "Attente d'un meilleur prix"
    assert op._category(55, 0.8, 0.8, False, 20)[0] == "Surveillance"
    assert op._category(60, 0.8, 0.8, True, 20)[0] == "Position à conserver"
    assert op._category(40, 0.8, 0.8, True, 20)[0] == "Vente à étudier"
    assert op._category(90, 0.2, 0.8, False, 20)[0] == "Risque élevé"
    assert op._category(90, 0.9, 0.9, True, 75)[0] == "Risque élevé"
    held = op.build_card(report, data["Close"], accounts(), held=True)
    assert held.category in ("Position à conserver", "Vente à étudier", "Risque élevé")


def test_societe_fragile_perd_des_points(quant):
    report, data = quant
    healthy = op.build_card(report, data["Close"], accounts())
    weak = op.build_card(report, data["Close"], accounts(
        **{"income__Net Income Common Stockholders": [-50.0, 90.0, 60.0, 40.0],
           "income__Total Revenue": [700.0, 800.0, 640.0, 512.0],
           "cashflow__Free Cash Flow": [-30.0, 70.0, 50.0, 30.0]}))
    assert weak.component_scores["comptes"] < healthy.component_scores["comptes"]
    assert weak.score < healthy.score


# --- Scénarios d'entrée --------------------------------------------------------------------
def test_scenarios_d_entree(quant):
    report, data = quant
    card = op.build_card(report, data["Close"], None, capital=10_000, risk_pct=1.0, fee_per_order=2.0, spread_pct=0.1)
    assert len(card.scenarios) >= 2 and card.scenarios[0].label == "Au cours actuel"
    atr = report.indicators.atr14
    for s in card.scenarios:
        assert s.stop == pytest.approx(s.entry - 2 * atr, rel=1e-6) and s.target > s.entry
        assert s.reward_risk == pytest.approx((s.target - s.entry) / (s.entry - s.stop), abs=0.01)
        # Sans tendance, la chance d'atteindre le niveau haut avant le stop vaut 1 / (1 + ratio).
        assert s.neutral_hit_prob_pct == pytest.approx(100 / (1 + (s.target - s.entry) / (s.entry - s.stop)), abs=0.06)
        if s.quantity:
            # Perte au stop : au plus 1 % du capital, plus l'écart achat/vente.
            assert -s.loss_at_stop <= 100 + s.amount * 0.001 + 0.01
            assert s.gain_at_target < s.quantity * (s.target - s.entry)  # frais et écart déduits
    assert card.scenarios[1].entry < card.scenarios[0].entry
    assert card.invalidation == report.level("achat_atr_2x").price


# --- Alertes ------------------------------------------------------------------------------
def frame(closes, volumes=None) -> pd.DataFrame:
    index = pd.bdate_range("2025-01-06", periods=len(closes))
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame({"Open": closes, "High": closes * 1.01, "Low": closes * 0.99, "Close": closes,
                         "Volume": volumes if volumes is not None else np.full(len(closes), 1000.0)}, index=index)


def test_chaque_type_d_alerte():
    flat = qa.compute_indicators(frame([100.0] * 260 + [112.0]))
    rule = lambda kind, threshold=None: alerts.Rule(ticker="AAA", kind=kind, threshold=threshold)
    assert "au-dessus de votre seuil" in alerts.evaluate(rule("prix_au_dessus", 110), flat)
    assert alerts.evaluate(rule("prix_au_dessus", 115), flat) is None
    assert alerts.evaluate(rule("prix_en_dessous", 120), flat) and alerts.evaluate(rule("prix_en_dessous", 90), flat) is None
    assert "croisement" not in (alerts.evaluate(rule("croisement_haussier"), flat) or "") and \
        "repasse au-dessus" in alerts.evaluate(rule("croisement_haussier"), flat)
    assert alerts.evaluate(rule("croisement_baissier"), flat) is None
    assert "fois son amplitude" in alerts.evaluate(rule("variation_inhabituelle", 3), flat)
    assert alerts.evaluate(rule("rsi_au_dessus", 70), flat) and alerts.evaluate(rule("rsi_en_dessous", 30), flat) is None

    drop = qa.compute_indicators(frame([100.0] * 260 + [80.0], np.r_[np.full(260, 1000.0), 5000.0]))
    assert "sous sa moyenne 200 jours" in alerts.evaluate(rule("croisement_baissier"), drop)
    assert "5,0 fois sa moyenne" in alerts.evaluate(rule("volume_anormal", 3), drop)
    assert "de son plus haut d'un an" in alerts.evaluate(rule("repli_depuis_plus_haut", 15), drop)
    assert alerts.evaluate(rule("repli_depuis_plus_haut", 25), drop) is None


def test_regles_silence_et_pannes(tmp_path):
    db = tmp_path / "a.db"
    with pytest.raises(alerts.AlertError):
        alerts.add_rule(alerts.Rule(ticker="AAA", kind="inconnue", threshold=1), db)
    with pytest.raises(alerts.AlertError):
        alerts.add_rule(alerts.Rule(ticker="AAA", kind="prix_au_dessus"), db)
    first = alerts.add_rule(alerts.Rule(ticker="aaa", kind="prix_au_dessus", threshold=110, note="objectif"), db)
    alerts.add_rule(alerts.Rule(ticker="AAA", kind="croisement_haussier", threshold=5), db)
    alerts.add_rule(alerts.Rule(ticker="ZZZ", kind="prix_au_dessus", threshold=1), db)
    assert [r.ticker for r in alerts.list_rules(db)] == ["AAA", "AAA", "ZZZ"]
    assert alerts.list_rules(db)[1].threshold is None  # seuil ignoré pour un croisement

    data = frame([100.0] * 260 + [112.0])

    def fetch(ticker):
        if ticker == "ZZZ":
            raise RuntimeError("source en panne")
        return data

    messages, errors = alerts.check_all(db, fetch)
    assert len(messages) == 2 and errors == {"ZZZ": "source en panne"}
    assert any("objectif" in m for m in messages)
    # Même séance : rien de nouveau. Séance suivante, pendant la période de silence : rien non plus.
    assert alerts.check_all(db, fetch)[0] == []
    data = frame([100.0] * 260 + [112.0, 113.0])
    assert alerts.check_all(db, fetch)[0] == []
    # Après la période de silence, l'alerte de prix revient (le croisement, lui, n'a pas lieu deux fois).
    data = frame([100.0] * 260 + [112.0] * 12)
    assert len(alerts.check_all(db, fetch)[0]) == 1
    assert len(alerts.recent_events(db_path=db)) == 3
    alerts.delete_rule(first, db)
    assert len(alerts.list_rules(db)) == 2 and len(alerts.recent_events(db_path=db)) == 1


def test_alerte_de_perte_sur_le_portefeuille():
    import portfolio as pf
    from tests.test_portfolio import DATES, flat, market, tx

    m = market(AAA=flat(80), DDD=flat(100))
    summary = pf.summarize([tx(0, "AAA", "ACHAT", 10, 100), tx(0, "DDD", "ACHAT", 10, 100)], m, today=DATES[-1].date())
    found = alerts.portfolio_loss_alerts(summary, 15)
    assert len(found) == 1 and found[0].startswith("AAA : perte latente de -20,0 %")
