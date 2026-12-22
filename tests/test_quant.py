"""Tests de l'agent quantitatif : formules, absence de regard vers le futur, cohérence."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agents import quant_agent as qa
from config import get_settings
from tests.conftest import make_ohlcv


def test_rsi_bornes_et_cas_limites():
    up = pd.Series(np.arange(1.0, 60.0))
    assert qa.rsi(up).iloc[-1] == pytest.approx(100.0)
    down = pd.Series(np.arange(60.0, 1.0, -1.0))
    assert qa.rsi(down).iloc[-1] == pytest.approx(0.0)
    flat = pd.Series(np.full(40, 10.0))
    assert qa.rsi(flat).iloc[-1] == 50.0


def test_moyennes_mobiles_et_atr(ohlcv):
    data = qa.compute_indicators(ohlcv)
    assert data["sma50"].iloc[-1] == pytest.approx(ohlcv["Close"].tail(50).mean())
    assert data["sma200"].iloc[-1] == pytest.approx(ohlcv["Close"].tail(200).mean())
    assert (data["atr14"].dropna() > 0).all()
    assert data["rsi14"].dropna().between(0, 100).all()


def test_indicateurs_ne_regardent_pas_le_futur(ohlcv):
    """Tronquer l'historique ne doit pas changer les indicateurs des dates conservées."""
    full = qa.compute_indicators(ohlcv)
    cut = qa.compute_indicators(ohlcv.iloc[:-100])
    day = cut.index[-1]
    for column in ["rsi14", "macd_hist", "sma50", "sma200", "atr14", "ret_20d_pct"]:
        assert cut.loc[day, column] == pytest.approx(full.loc[day, column])


def test_rendements_futurs_en_jours_calendaires():
    # Lundi 4 janvier 2021 -> J+7 = lundi 11 ; vendredi 8 -> J+7 = vendredi 15.
    index = pd.bdate_range("2021-01-04", periods=15)
    close = pd.Series(np.arange(100.0, 115.0), index=index)
    fwd = qa.forward_returns(close, 7)
    assert fwd.loc["2021-01-04"] == pytest.approx(close.loc["2021-01-11"] / 100.0 - 1)
    # Samedi inexistant : un mardi + 4 jours tombe un samedi -> lundi suivant.
    fwd4 = qa.forward_returns(close, 4)
    assert fwd4.loc["2021-01-05"] == pytest.approx(close.loc["2021-01-11"] / close.loc["2021-01-05"] - 1)
    # Fin d'historique : pas de séance future, donc pas de rendement.
    assert np.isnan(fwd.iloc[-1])


def test_rendement_futur_refuse_un_trou_de_cotation():
    index = pd.DatetimeIndex(["2021-01-04", "2021-01-05", "2021-03-01"])
    close = pd.Series([100.0, 101.0, 150.0], index=index)
    assert np.isnan(qa.forward_returns(close, 7).iloc[0])


def test_intervalle_de_wilson_et_test_binomial():
    low, high = qa.wilson_interval(30, 40)
    assert low == pytest.approx(0.598, abs=0.002) and high == pytest.approx(0.858, abs=0.002)
    assert qa.binomial_p_value(20, 40, 0.5) == pytest.approx(1.0)
    assert qa.binomial_p_value(30, 40, 0.5) == pytest.approx(0.0022, abs=0.0003)
    assert qa.binomial_p_value(5, 10, 0.0) == 1.0


def test_selection_des_analogues_respecte_l_espacement():
    index = pd.bdate_range("2022-01-03", periods=300)
    distances = pd.Series(np.linspace(0.1, 5.0, 300), index=index)
    selected = qa.select_analogs(distances, n=10, pool_quantile=0.5, min_gap_days=7)
    assert len(selected) == 10
    ordered = sorted(selected)
    assert all((b - a).days >= 7 for a, b in zip(ordered, ordered[1:]))


def test_rapport_complet_coherent(ohlcv):
    report, data = qa.analyze("TEST", ohlcv, "synthétique", get_settings())
    assert report.as_of == ohlcv.index[-1].strftime("%Y-%m-%d")
    assert report.n_analogs >= 20
    for h in report.horizons:
        assert h.ci_low_pct <= h.prob_up_pct <= h.ci_high_pct
        assert h.prob_up_pct + h.prob_down_pct <= 100.0 + 1e-9
        assert h.scen_up_pct + h.scen_flat_pct + h.scen_down_pct == pytest.approx(100.0, abs=0.2)
        # Les trajectoires de la simulation finissent exactement sur les statistiques.
        mean_path = np.mean([row[h.days] for row in report.paths.close])
        assert mean_path == pytest.approx(h.mean_return_pct, abs=0.02)
    # Aucune configuration retenue dans les 30 derniers jours (suite inconnue).
    last = ohlcv.index[-1]
    assert all((last - pd.Timestamp(d)).days >= 30 for d in report.paths.dates)
    assert report.confidence_cap in (50, 60, 85)


def test_niveaux_du_bon_cote_du_cours(ohlcv):
    report, _ = qa.analyze("TEST", ohlcv, "synthétique", get_settings())
    settings = get_settings()
    assert {"achat_atr_2x", "vente_atr_2x"} <= {lv.key for lv in report.levels}
    for lv in report.levels:
        assert (lv.price < report.last_close) if lv.side == "achat" else (lv.price > report.last_close)
        assert lv.base_size_pct <= settings.max_position_pct
        # Perte au stop = risque par trade, sauf si le plafond de taille s'applique.
        assert lv.base_size_pct * lv.distance_pct / 100 <= settings.risk_per_trade_pct + 0.06


def test_plus_bas_et_plus_haut_des_trajectoires_encadrent_la_cloture(ohlcv):
    report, _ = qa.analyze("TEST", ohlcv, "synthétique", get_settings())
    for close, low, high in zip(report.paths.close, report.paths.low, report.paths.high):
        assert all(lo <= c + 1e-6 for lo, c in zip(low[1:], close[1:]))
        assert all(hi >= c - 1e-6 for hi, c in zip(high[1:], close[1:]))
        # À partir du jour 1, le plus bas atteint ne peut que rester stable ou baisser.
        assert all(a >= b for a, b in zip(low[1:], low[2:]))


def test_historique_trop_court():
    with pytest.raises(qa.QuantError):
        qa.analyze("COURT", make_ohlcv(200), "synthétique", get_settings())
