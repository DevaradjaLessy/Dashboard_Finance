"""Conditions macro officielles (BCE, Eurostat, Réserve fédérale) : lecture source par source, dates, règles de
lecture, contrôle croisé, replis. Aucun test n'appelle ces sites : leurs réponses sont simulées."""

from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

import macro
import site_builder
from agents import news_agent
from config import get_settings

NOW = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)


def fed_csv(identifiers: list[str], rows: list[list[str]]) -> str:
    head = [["Series Description"] + ["Série"] * len(identifiers), ["Unit:"] + ["Percent"] * len(identifiers), ["Multiplier:"] + ["1"] * len(identifiers),
            ["Currency:"] + ["NA"] * len(identifiers), ["Unique Identifier: "] + ["H15/H15/" + i for i in identifiers], ["Time Period"] + identifiers]
    return "\n".join(",".join(f'"{c}"' for c in row) for row in head + rows) + "\n"


WEEKLY = fed_csv(["RIFSPFF_N.WW", "RIFSPBLP_N.WW"], [["2025-12-10", "3.89", "7.00"], ["2026-11-11", "3.88", "7.00"], ["2026-12-09", "4.13", "7.25"], ["2026-12-16", "4.14", "7.25"]])
TREASURY = fed_csv(["RIFLGFCY02_N.B", "RIFLGFCY10_N.B"], [["2025-12-22", "3.44", "4.17"], ["2026-11-20", "4.63", "4.92"], ["2026-12-21", "4.86", "4.93"],
                                                             ["2026-12-22", "4.85", "5.02"], ["2026-12-23", "ND", "ND"]])
ECB_RATES = """<html><body><table><tr><th>Date (with effect from)</th><th>Deposit facility</th><th>Main refinancing operations</th><th>Marginal lending facility</th></tr>
<tr><th></th><th></th><th>Fixed rate</th><th>Minimum bid rate</th><th></th></tr>
<tr><td>2026</td><td>23 Dec.</td><td>2.75</td><td>2.90</td><td>-</td><td>3.15</td></tr>
<tr><td></td><td>16 Sep.</td><td>2.50</td><td>2.65</td><td>-</td><td>2.90</td></tr>
<tr><td>2025</td><td>11 Jun.</td><td>2.00</td><td>2.15</td><td>-</td><td>2.40</td></tr>
<tr><td>2014</td><td>11 Jun.</td><td>&minus;0.10</td><td>0.15</td><td>-</td><td>0.40</td></tr></table></body></html>"""
EUROSTAT = {"value": {"0": 2.1, "1": 4.0, "2": 3.7}, "dimension": {"time": {"category": {"index": {"2025-11": 0, "2026-10": 1, "2026-11": 2}}}}}


def fx_zip(rows: list[tuple[str, str]]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("eurofxref-hist.csv", "Date,USD,JPY,\n" + "".join(f"{d},{v},150.0,\n" for d, v in rows))
    return buffer.getvalue()


FX = fx_zip([("2026-12-24", "1.0695"), ("2026-12-23", "1.0710"), ("2026-11-24", "1.0963"), ("2026-06-01", "N/A"), ("2025-12-24", "1.1787")])


class Sites:
    """Faux sites officiels : répondent selon l'adresse ; notent les demandes ; peuvent tomber en panne."""

    def __init__(self, broken=()):
        self.calls, self.broken = [], set(broken)

    def __call__(self, url, params=None, headers=None, timeout=None):
        self.calls.append(SimpleNamespace(url=url, params=dict(params or {}), headers=headers))
        name = ("fed_weekly" if (params or {}).get("series") == macro.FED_PACKAGES["weekly"] else "fed_treasury" if "federalreserve" in url
                else "ecb_rates" if "key_ecb_interest_rates" in url else "ecb_fx" if "eurofxref" in url else "eurostat")
        if name in self.broken:
            return SimpleNamespace(status_code=503, text="", content=b"", json=lambda: {})
        text = {"fed_weekly": WEEKLY, "fed_treasury": TREASURY, "ecb_rates": ECB_RATES}.get(name, "")
        return SimpleNamespace(status_code=200, text=text, content=FX if name == "ecb_fx" else text.encode(), json=lambda: EUROSTAT)


@pytest.fixture(autouse=True)
def _sans_attente(monkeypatch):
    monkeypatch.setattr(macro, "RETRY_WAIT", 0)
    monkeypatch.delenv("MACRO", raising=False)   # arrêté par défaut dans les autres tests ; actif ici, avec des sites simulés


def test_lecture_de_chaque_source():
    sites = Sites()
    state = macro.read(NOW, sites)
    by = {s["id"]: s for s in state["series"]}
    assert list(by) == ["FED", "BCE", "US10", "COURBE", "INFL_EZ", "EURUSD"] and state["failed"] == []
    assert len(sites.calls) == 5 and all(c.headers["User-Agent"] == macro.USER_AGENT for c in sites.calls)   # cinq requêtes, sous un nom explicite
    assert all(any(h in c.url for h in ("www.federalreserve.gov", "www.ecb.europa.eu", "ec.europa.eu/eurostat")) for c in sites.calls)
    assert not any("stlouisfed" in c.url or "chicagofed" in c.url or "bls.gov" in c.url for c in sites.calls)   # sources écartées : jamais appelées
    fed = by["FED"]
    assert (fed["value"], fed["date"], fed["month_ago"], fed["year_ago"]) == (4.14, "2026-12-16", 3.88, 3.89)
    assert fed["when"] == "moyenne de la semaine close le 16 déc. 2026" and "Réserve fédérale" in fed["source"] and not fed["stale"]
    # Taux de dépôt de la BCE : la décision en vigueur, et le taux en vigueur un an plus tôt (pas la décision précédente).
    ecb = by["BCE"]
    assert (ecb["value"], ecb["date"], ecb["when"], ecb["year_ago"], ecb["month_ago"]) == (2.75, "2026-12-23", "en vigueur depuis le 23 déc. 2026", 2.0, 2.5)
    # Taux longs : les jours sans cotation sont ignorés ; la courbe est calculée par l'outil, et c'est dit.
    assert (by["US10"]["value"], by["US10"]["date"], by["US10"]["year_ago"]) == (5.02, "2026-12-22", 4.17)
    curve = by["COURBE"]
    assert curve["value"] == 0.17 and curve["computed"] and "calculé par l'outil" in curve["when"] and curve["year_ago"] == 0.73
    assert (by["INFL_EZ"]["value"], by["INFL_EZ"]["when"], by["INFL_EZ"]["year_ago"], by["INFL_EZ"]["source"]) == (3.7, "novembre 2026", 2.1, "Eurostat")
    euro = by["EURUSD"]
    assert (euro["value"], euro["date"], euro["month_ago"], euro["year_ago"]) == (1.0695, "2026-12-24", 1.0963, 1.1787)


def test_regles_de_lecture_et_mentions():
    state = macro.read(NOW, Sites())
    text = " ".join(macro.readings(state["series"]))
    assert "Courbe des taux américaine normale : le taux à 10 ans dépasse le taux à 2 ans de 0,17 point." in text
    assert "Inflation en zone euro : 3,7 % sur un an, nettement au-dessus de la cible de 2 % de la BCE." in text
    assert "Le taux directeur américain a augmenté de 0,25 point en un an (de 3,89 % à 4,14 %)." in text
    assert "Le taux de dépôt de la BCE a augmenté de 0,75 point en un an (de 2,00 % à 2,75 %)." in text
    inverted = [dict(s, value=-0.25) if s["id"] == "COURBE" else s for s in state["series"]]
    assert "inversée (-0,25 point)" in " ".join(macro.readings(inverted))
    view = macro.public_view(state)
    assert view["sources"] == [macro.FED, macro.BCE, macro.EUROSTAT] and all(s["source"] in view["sources"] and "check" not in s for s in view["series"])
    # Mentions demandées par les sources : citation, chiffres non modifiés, calcul signalé, pas de caution des organismes.
    for words in ("Sources : ", "Banque centrale européenne", "Eurostat", "Réserve fédérale", "tels que publiés", "calculée par l'outil", "ne répondent pas"):
        assert words in view["notice"]
    # Un chiffre trop ancien est marqué et n'entre dans aucune lecture.
    late = macro.read(NOW + timedelta(days=200), Sites())
    assert all(s["stale"] for s in late["series"] if s["id"] != "BCE") and not next(s for s in late["series"] if s["id"] == "BCE")["stale"]
    assert all("BCE a" in r for r in macro.readings(late["series"]))


def test_source_en_panne_les_autres_restent():
    sites = Sites(broken={"fed_treasury", "eurostat"})
    state = macro.read(NOW, sites)
    assert [s["id"] for s in state["series"]] == ["FED", "BCE", "EURUSD"] and state["failed"] == ["Réserve fédérale, taux longs", "Eurostat, inflation"]
    assert len(sites.calls) == 7                                   # un second essai par source en panne, pas plus
    assert macro.public_view(macro.read(NOW, Sites(broken={"fed_weekly", "fed_treasury", "ecb_rates", "ecb_fx", "eurostat"}))) is None
    # Une réponse abîmée (tableau absent, fichier vide) est traitée comme une panne de cette source.
    class Garbled(Sites):
        def __call__(self, url, params=None, headers=None, timeout=None):
            super().__call__(url, params, headers, timeout)
            return SimpleNamespace(status_code=200, text="<html>maintenance</html>", content=b"pas une archive", json=lambda: {"erreur": True})
    assert macro.read(NOW, Garbled())["series"] == []


def test_relecture_toutes_les_six_heures_et_repli(tmp_path):
    sites = Sites()
    first = macro.refresh(None, NOW, sites)
    assert len(sites.calls) == 5
    assert macro.refresh(first, NOW + timedelta(hours=5), sites) is first and len(sites.calls) == 5     # pas de relecture avant six heures
    later = macro.refresh(first, NOW + timedelta(hours=7), sites)
    assert len(sites.calls) == 10 and later["generated_at"] != first["generated_at"] and "note" not in later
    # Une source en panne : ses chiffres de la lecture précédente sont gardés, à leur place, et c'est dit.
    partial = macro.refresh(first, NOW + timedelta(hours=7), Sites(broken={"eurostat"}))
    assert [s["id"] for s in partial["series"]] == [s["id"] for s in first["series"]] and "Eurostat, inflation" in partial["note"]
    assert "précédente" in macro.public_view(partial)["note"]
    # État gardé sur disque : relu tel quel ; un fichier abîmé ou d'un ancien format est ignoré.
    path = tmp_path / "macro.json"
    path.write_text(json.dumps(first), encoding="utf-8")
    assert macro.load_state(path) == first
    path.write_text(json.dumps({"generated_at": first["generated_at"], "series": [{"id": "DFF", "value": 3.6}]}), encoding="utf-8")
    assert macro.load_state(path) is None
    path.write_text("{abîmé", encoding="utf-8")
    assert macro.load_state(path) is None and macro.load_state(tmp_path / "absent.json") is None


def test_controle_croise_avec_le_catalogue():
    series = macro.read(NOW, Sites())["series"]
    close = macro.cross_check(series, {"details": {"EURUSD=X": {"dates": ["2026-12-23", "2026-12-24"], "history": [1.07, 1.0676]}}})
    assert len(close) == 1 and close[0]["agree"] and (close[0]["official"], close[0]["yahoo"]) == (1.0695, 1.0676) and close[0]["gap_pct"] < 1
    far = macro.cross_check(series, {"details": {"EURUSD=X": {"dates": ["2026-12-24"], "history": [1.17]}}})
    assert not far[0]["agree"] and far[0]["gap_pct"] > 6           # écart signalé, jamais corrigé en silence
    assert macro.cross_check(series, {"details": {"EURUSD=X": {"dates": ["2026-12-20"], "history": [1.07]}}}) == []   # pas la même date : pas de comparaison
    assert macro.cross_check(series, None) == []


def test_chiffres_transmis_a_l_analyste(monkeypatch, tmp_path):
    seen = {}

    def fake_llm(role, system, user, schema, settings=None):
        seen["system"], seen["user"] = system, user
        from tests.conftest import fake_news_analysis
        return fake_news_analysis()

    from tests.test_lecture import item
    monkeypatch.setattr(news_agent, "call_structured", fake_llm)
    monkeypatch.setattr(news_agent, "describe_asset", lambda ticker: ("Actif de test", "actions"))
    monkeypatch.setattr(news_agent, "fetch_news", lambda *a, **k: ([item("La BCE se réunit", "Journal A", category="macro")], []))
    monkeypatch.setenv("SENTINEL_STATE_DIR", str(tmp_path))
    state = macro.read(NOW, Sites())
    state["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")   # lecture récente : aucune requête
    (tmp_path / "macro.json").write_text(json.dumps(state), encoding="utf-8")
    monkeypatch.setattr(macro.requests, "get", lambda *a, **k: (_ for _ in ()).throw(AssertionError("aucun appel attendu")))
    news_agent.run("AAA", get_settings())
    assert "<macro>\nTaux directeur américain (taux effectif des fonds fédéraux) : 4.14 %, moyenne de la semaine close le 16 déc. 2026 (source : Conseil des gouverneurs de la Réserve fédérale), un mois avant : 3.88 %, un an avant : 3.89 %" in seen["user"]
    assert "Lecture de l'outil : Inflation en zone euro" in seen["user"] and "`<macro>`" in seen["system"] and "pas \\\nl'avis" not in seen["system"]
    # MACRO=0 l'arrête ; une panne ne bloque jamais l'analyse.
    monkeypatch.setenv("MACRO", "0")
    news_agent.run("AAA", get_settings())
    assert "<macro>" not in seen["user"]
    monkeypatch.delenv("MACRO")
    monkeypatch.setattr(macro, "refresh", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("panne")))
    assert news_agent.run("AAA", get_settings()).disponible


def test_page_etat_garde_entre_deux_constructions(monkeypatch, tmp_path):
    monkeypatch.setenv("WATCH_STATE_PATH", str(tmp_path / "etat" / "watch.json"))
    sites = Sites()
    monkeypatch.setattr(macro.requests, "get", sites)
    view = site_builder._macro({"details": {}})
    assert len(view["series"]) == 6 and (tmp_path / "etat" / "macro.json").exists()
    again = site_builder._macro({"details": {}})
    assert again["generated_at"] == view["generated_at"] and len(sites.calls) == 5      # deuxième construction : aucune requête
    monkeypatch.setenv("MACRO", "0")
    assert site_builder._macro(None) is None and len(sites.calls) == 5
    monkeypatch.delenv("MACRO")
    monkeypatch.setattr(macro, "refresh", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("panne")))
    assert site_builder._macro(None) is None
