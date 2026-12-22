"""Tests du journal SQLite et de l'auto-évaluation à 7 et 30 jours."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

import database


def record(**overrides) -> dict:
    base = dict(
        ticker="TEST", asset_name="Test", verdict="INVESTIR", confidence=60,
        entry_date="2026-01-05", entry_price=100.0, invalidation_price=95.0,
        invalidation_rule="achat_atr_2x", position_size_pct=10.0,
        prob_up_7d=60.0, prob_up_30d=62.0, avg_return_7d=0.4, avg_return_30d=1.1, n_analogs=40,
        neutral_band_7d_pct=1.5, neutral_band_30d_pct=3.0,
        models="{}", quant_json="{}", news_json="{}", risk_json="{}", decision_json="{}", report_md="",
    )
    base.update(overrides)
    return base


def prices(closes: list[float], start: str = "2026-01-05", lows=None, highs=None) -> pd.DataFrame:
    index = pd.bdate_range(start, periods=len(closes))
    return pd.DataFrame(
        {
            "Open": closes,
            "High": highs or [c * 1.005 for c in closes],
            "Low": lows or [c * 0.995 for c in closes],
            "Close": closes,
            "Volume": [1.0] * len(closes),
        },
        index=index,
    )


def fetcher(df):
    return lambda ticker, start=None, **_: (df, "test")


def _read(db) -> dict[int, dict]:
    with database.connect(db) as conn:
        return {r["horizon_days"]: dict(r) for r in conn.execute("SELECT * FROM evaluations")}


def test_enregistrement_et_doublon(tmp_path):
    db = tmp_path / "t.db"
    first, created = database.save_prediction(record(), db)
    again, created_again = database.save_prediction(record(verdict="VENDRE"), db)
    assert created and not created_again and first == again
    assert database.get_prediction(first, db)["verdict"] == "INVESTIR"  # la première est conservée
    assert database.find_prediction("TEST", "2026-01-05", db) == first
    evals = _read(db)
    assert evals[7]["due_date"] == "2026-01-12" and evals[30]["due_date"] == "2026-02-04"
    assert all(e["outcome"] is None for e in evals.values())


def test_investir_gagnant_puis_en_attente(tmp_path):
    db = tmp_path / "t.db"
    database.save_prediction(record(), db)
    df = prices([100, 101, 102, 103, 104, 105, 106, 107])  # 5 au 14 janvier
    done = database.evaluate_due(fetcher(df), today=date(2026, 1, 20), db_path=db)
    assert [d["horizon_days"] for d in done] == [7]
    evals = _read(db)
    assert evals[7]["outcome"] == "GAGNANT"
    assert evals[7]["exit_date"] == "2026-01-12"
    assert evals[7]["return_pct"] == pytest.approx(5.0)
    assert evals[30]["outcome"] is None  # échéance non atteinte


def test_investir_perdant_si_invalidation_touchee_en_route(tmp_path):
    db = tmp_path / "t.db"
    database.save_prediction(record(), db)
    closes = [100, 99, 97, 101, 104, 106]
    lows = [99.5, 98, 94.0, 100, 103, 105]  # 94 < 95 : seuil touché le 3e jour
    done = database.evaluate_due(fetcher(prices(closes, lows=lows)), today=date(2026, 1, 20), db_path=db)
    assert done[0]["outcome"] == "PERDANT" and done[0]["invalidation_hit"] is True
    assert done[0]["return_pct"] > 0  # le cours finit plus haut, mais le stop a sauté


def test_vendre(tmp_path):
    db = tmp_path / "t.db"
    database.save_prediction(record(verdict="VENDRE", invalidation_price=105.0), db)
    df = prices([100, 99, 98, 97, 96, 95])
    done = database.evaluate_due(fetcher(df), today=date(2026, 1, 20), db_path=db)
    assert done[0]["outcome"] == "GAGNANT"

    db2 = tmp_path / "t2.db"
    database.save_prediction(record(verdict="VENDRE", invalidation_price=105.0), db2)
    df2 = prices([100, 99, 98, 97, 96, 95], highs=[100.5, 106.0, 99, 98, 97, 96])
    done2 = database.evaluate_due(fetcher(df2), today=date(2026, 1, 20), db_path=db2)
    assert done2[0]["outcome"] == "PERDANT"


@pytest.mark.parametrize("last_close, expected", [(101.0, "GAGNANT"), (103.0, "PERDANT"), (97.0, "PERDANT")])
def test_attendre_juge_sur_la_bande_neutre(tmp_path, last_close, expected):
    db = tmp_path / "t.db"
    database.save_prediction(record(verdict="ATTENDRE", invalidation_price=None), db)
    df = prices([100, 100, 100, 100, 100, last_close])
    done = database.evaluate_due(fetcher(df), today=date(2026, 1, 20), db_path=db)
    assert done[0]["outcome"] == expected  # bande neutre à 7 j : 1,5 %


def test_reste_en_attente_sans_seance_a_l_echeance(tmp_path):
    db = tmp_path / "t.db"
    database.save_prediction(record(), db)
    df = prices([100, 101, 102])  # s'arrête le 7 janvier, avant l'échéance du 12
    assert database.evaluate_due(fetcher(df), today=date(2026, 1, 20), db_path=db) == []
    # Séance d'échéance encore en cours (aujourd'hui) : on attend la clôture définitive.
    df2 = prices([100, 101, 102, 103, 104, 105])
    assert database.evaluate_due(fetcher(df2), today=date(2026, 1, 12), db_path=db) == []


def test_division_d_actions_entre_temps(tmp_path):
    db = tmp_path / "t.db"
    database.save_prediction(record(), db)
    # Division par 2 : tout l'historique téléchargé est désormais à moitié prix.
    df = prices([50, 50.5, 51, 51.5, 52, 52.5])
    done = database.evaluate_due(fetcher(df), today=date(2026, 1, 20), db_path=db)
    assert done[0]["return_pct"] == pytest.approx(5.0)
    assert done[0]["outcome"] == "GAGNANT"  # seuil ramené à 47,5 : non touché


def test_panne_de_donnees_ne_bloque_pas(tmp_path):
    db = tmp_path / "t.db"
    database.save_prediction(record(), db)

    def broken(ticker, start=None, **_):
        raise RuntimeError("réseau indisponible")

    assert database.evaluate_due(broken, today=date(2026, 1, 20), db_path=db) == []
    assert _read(db)[7]["outcome"] is None


def test_taux_de_reussite(tmp_path):
    db = tmp_path / "t.db"
    database.save_prediction(record(), db)
    database.save_prediction(record(ticker="AUTRE", verdict="VENDRE", invalidation_price=110.0), db)
    df = prices([100, 101, 102, 103, 104, 105])
    database.evaluate_due(fetcher(df), today=date(2026, 1, 20), db_path=db)
    perf = database.performance(db)
    assert perf["global"][7] == {"n": 2, "gagnantes": 1, "taux_reussite_pct": 50.0}
    assert perf["en_attente"] == 2
    rows = database.list_predictions(db_path=db)
    assert {r["ticker"]: r["outcome_7d"] for r in rows} == {"TEST": "GAGNANT", "AUTRE": "PERDANT"}
