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


def test_bilan_des_analyses_face_au_marche(tmp_path):
    """Résultat simulé de chaque analyse : en suivant le verdict, et en achetant quand même."""
    from datetime import date as day

    import bilan

    db = tmp_path / "bilan.db"
    # AAA : achat conseillé, le cours prend 10 % en 7 jours. BBB : attente conseillée, le cours prend aussi 10 %.
    database.save_prediction(record(ticker="AAA", verdict="INVESTIR", decision_json='{"request": {"level": "standard"}}',
                                    models='{"cio": "claude-opus-5-6"}', news_json='{"asset_class": "actions"}'), db)
    database.save_prediction(record(ticker="BBB", verdict="ATTENDRE", confidence=45, invalidation_price=None), db)
    # CCC : achat conseillé, mais le niveau d'invalidation (95) est touché en route : sortie à ce niveau.
    database.save_prediction(record(ticker="CCC", verdict="INVESTIR"), db)
    rising = prices([100, 102, 104, 106, 108, 110, 110, 110])
    stopped = prices([100, 97, 96, 99, 104, 108, 108, 108], lows=[100, 94, 95, 98, 103, 107, 107, 107])
    database.evaluate_due(lambda ticker, start=None, **_: ((stopped if ticker == "CCC" else rising), "test"), day(2026, 1, 13), db)

    report = bilan.build(db, prices={"AAA": 121.0, "BBB": 121.0}, cost_pct=0.2)
    by = {a["ticker"]: a for a in report["analyses"]}
    assert by["AAA"]["horizons"]["7"]["followed_eur"] == pytest.approx(98.0) == by["AAA"]["horizons"]["7"]["bought_eur"]  # +10 % moins 0,2 % de frais
    # L'attente n'engage rien : 0 en suivant le verdict, et le manque à gagner se lit dans la colonne voisine.
    assert by["BBB"]["horizons"]["7"]["followed_eur"] == 0.0 and by["BBB"]["horizons"]["7"]["bought_eur"] == pytest.approx(98.0)
    assert by["BBB"]["horizons"]["7"]["outcome"] == "PERDANT"  # le cours est sorti de la bande d'attente
    # Invalidation touchée : la perte est celle du niveau fixé à l'avance (−5 %), pas le cours final.
    assert by["CCC"]["horizons"]["7"]["invalidation_hit"] and by["CCC"]["horizons"]["7"]["followed_eur"] == pytest.approx(-52.0)
    assert by["CCC"]["horizons"]["7"]["bought_eur"] == pytest.approx(78.0)
    assert by["AAA"]["level"] == "standard" and by["AAA"]["model"] == "claude-opus-5-6" and by["BBB"]["level"] == "non précisé"
    assert not by["AAA"]["horizons"]["30"]["judged"] and by["AAA"]["now"]["return_pct"] == 21.0 and by["BBB"]["now"]["followed_eur"] == 0.0
    total = report["totals"]["7"]
    assert (total["n"], total["wins"]) == (3, 1) and total["followed_eur"] == pytest.approx(46.0) and total["bought_eur"] == pytest.approx(274.0)
    # Trois cas ne font pas un biais : chaque segment est « trop tôt », et le bilan le dit.
    assert report["segments"] and all(s["reading"] == "trop tôt" for s in report["segments"])
    assert (report["count"], report["judged"], report["waiting"]) == (3, 3, 0) and report["min_for_rules"] == 100
    assert bilan._wilson(0, 0) == (0.0, 100.0) and bilan._wilson(30, 40)[0] > 50
    assert bilan.followed_return("VENDRE", -8.0, False, 100, None) == 0.0
    assert bilan.build(tmp_path / "vide.db")["analyses"] == []


def test_archive_en_fichiers_texte_sans_doublon(tmp_path):
    """Chaque enregistrement est archivé une seule fois, dans le fichier de son mois ; la base n'est jamais modifiée."""
    import json
    from datetime import date as day, datetime, timezone

    import archive

    db, out = tmp_path / "a.db", tmp_path / "donnees"
    database.save_prediction(record(ticker="AAA", decision_json='{"request": {"level": "standard"}}', quant_json='{"rsi": 42}'), db)
    database.save_prediction(record(ticker="BBB", entry_date="2026-02-03"), db)
    database.record_incident("essai", "panne simulée", db)
    first = archive.run(out, db)
    assert first["analyses"] == 2 and first["jugements"] == 0 and first["incidents"] == 1
    assert sorted(p.name for p in (out / "analyses").iterdir()) == ["2026-01.jsonl", "2026-02.jsonl"]  # un fichier par mois
    line = json.loads((out / "analyses" / "2026-01.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert line["ticker"] == "AAA" and line["quant_json"] == {"rsi": 42} and line["decision_json"]["request"]["level"] == "standard"
    assert "id" not in line and (out / "LISEZ-MOI.md").exists()
    before = db.read_bytes()
    assert sum(archive.run(out, db).values()) == 0 and db.read_bytes() == before  # rien deux fois, base intacte
    # Un jugement qui arrive plus tard est un enregistrement de plus, sans réécrire l'analyse.
    database.evaluate_due(fetcher(prices([100, 102, 104, 106, 108, 110, 110, 110])), day(2026, 1, 13), db)
    later = archive.run(out, db)
    assert later["jugements"] == 1 and later["analyses"] == 0
    assert len((out / "analyses" / "2026-01.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    # Radar : seuls les événements repérés depuis plus d'un jour sont archivés, une fois.
    now = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
    state = {"events": [{"id": "vieux", "first_seen": "2026-12-22T10:00:00Z", "summary": "x", "links": []}, {"id": "neuf", "first_seen": "2026-12-24T11:00:00Z"}, "abîmé"]}
    assert [e["id"] for e in archive.radar_events(state, now=now)] == ["vieux"]
    assert archive._append(out / "evenements", archive.radar_events(state, now=now), "first_seen", ("id",)) == 1
    assert archive._append(out / "evenements", archive.radar_events(state, now=now), "first_seen", ("id",)) == 0
    assert sum(archive.run(tmp_path / "vide", tmp_path / "absente.db").values()) == 0  # base absente : rien, sans erreur
