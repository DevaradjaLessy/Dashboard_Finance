"""Tests du test glissant : absence de regard vers le futur, cohérence, effet sur la confiance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agents import backtest, quant_agent as qa
from config import get_settings
from tests.conftest import make_ohlcv


@pytest.fixture(scope="module")
def data():
    return qa.compute_indicators(make_ohlcv())


def test_identique_a_l_analyse_faite_ce_jour_la(data):
    """La probabilité rejouée pour une date passée doit être exactement celle que
    l'analyse aurait donnée ce jour-là, avec l'historique arrêté à cette date."""
    settings = get_settings()
    records = backtest.walk_forward(data, settings)
    assert len(records) > 100
    raw = make_ohlcv()
    for record in (records[5], records[len(records) // 2], records[-1]):
        report, _ = qa.analyze("T", raw.loc[: record["date"]], "synthétique", settings)
        for h in qa.HORIZONS:
            assert report.horizon(h).prob_up_pct == pytest.approx(record[f"p{h}"] * 100, abs=0.06)
            assert report.horizon(h).base_rate_up_pct == pytest.approx(record[f"base{h}"] * 100, abs=0.06)


def test_insensible_au_futur(data):
    """Modifier les cours après une date ne doit rien changer aux probabilités
    annoncées avant cette date."""
    settings = get_settings()
    before = {r["date"]: r for r in backtest.walk_forward(data, settings)}
    altered = make_ohlcv()
    cut = altered.index[-300]
    rng = np.random.default_rng(1)
    altered.loc[altered.index > cut, ["Open", "High", "Low", "Close"]] *= rng.uniform(0.5, 1.5)
    after = backtest.walk_forward(qa.compute_indicators(altered), settings)
    compared = 0
    for record in after:
        if record["date"] <= cut and record["date"] in before:
            for h in qa.HORIZONS:
                assert record[f"p{h}"] == before[record["date"]][f"p{h}"]
                assert record[f"base{h}"] == before[record["date"]][f"base{h}"]
            compared += 1
    assert compared > 50


def test_resume_et_poids():
    dates = pd.date_range("2024-01-01", periods=60, freq="7D")
    outcomes = [1.0, 0.0] * 30
    # Méthode clairvoyante : elle annonce 0,9 avant une hausse et 0,1 avant une baisse.
    perfect = [{"date": d, **{f"{k}{h}": v for h in qa.HORIZONS for k, v in
               (("p", 0.9 if y else 0.1), ("base", 0.5), ("y", y))}} for d, y in zip(dates, outcomes)]
    summary = backtest.summarize(perfect)
    assert summary.has_skill and summary.horizons[0].significant
    assert summary.horizons[0].brier_model == pytest.approx(0.01) and summary.horizons[0].brier_base == 0.25
    assert summary.horizons[0].blend_weight == 1.0

    # Méthode à contresens : aucun crédit, et la conclusion le dit.
    wrong = [{**r, **{f"p{h}": 1 - r[f"p{h}"] for h in qa.HORIZONS}} for r in perfect]
    summary = backtest.summarize(wrong)
    assert not summary.has_skill and summary.horizons[0].blend_weight == 0.0
    assert summary.horizons[0].skill_pct < 0 and "n'a pas fait mieux" in summary.conclusion

    assert backtest.summarize(perfect[:10]) is None  # trop peu de dates pour conclure


def test_pas_de_pouvoir_predictif_sur_du_hasard():
    """Sur des marches aléatoires, le test ne doit presque jamais « trouver » un pouvoir prédictif."""
    settings = get_settings()
    found = 0
    for seed in range(30):
        summary = backtest.run(qa.compute_indicators(make_ohlcv(1200, seed=seed, drift=0.0)), settings)
        found += summary.has_skill
    assert found <= 5


def test_probabilite_retenue_et_plafond():
    report, _ = qa.analyze("T", make_ohlcv(), "synthétique", get_settings())
    assert report.backtest is not None
    weights = {b.days: b.blend_weight for b in report.backtest.horizons}
    for h in report.horizons:
        low, high = sorted((h.base_rate_up_pct, h.prob_up_pct))
        assert low - 0.06 <= h.prob_up_adjusted_pct <= high + 0.06
        if weights[h.days] == 0:
            assert h.prob_up_adjusted_pct == h.base_rate_up_pct
    # Sans pouvoir prédictif démontré, pas de confiance au-dessus de 60.
    if not report.backtest.has_skill:
        assert report.confidence_cap <= 60

    edge = [h.model_copy(update={"edge": "hausse", "p_value": 0.001}) for h in report.horizons]
    unproven = report.backtest.model_copy(update={"has_skill": False})
    proven = report.backtest.model_copy(update={"has_skill": True})
    assert qa._confidence_cap(edge, unproven)[0] == 60
    assert qa._confidence_cap(edge, None)[0] == 60
    assert qa._confidence_cap(edge, proven)[0] == 85
