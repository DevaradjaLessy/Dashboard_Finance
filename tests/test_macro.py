"""Conditions macro officielles (FRED) : lecture série par série, dates, règles de lecture, contrôle croisé, replis."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import macro
import site_builder
from agents import news_agent
from config import get_settings

NOW = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)
KEY = "0123456789abcdef0123456789abcdef"

# Dernière valeur, valeur un mois avant, valeur un an avant, pour chaque série.
VALUES = {"DFF": (3.6, 3.85, 4.35), "ECBDFR": (2.0, 2.0, 3.0), "DGS10": (4.1, 4.2, 4.5), "T10Y2Y": (-0.25, 0.1, 0.3),
          "CPIAUCSL": (3.4, 3.2, 2.7), "CP0000EZ19M086NEST": (2.1, 2.2, 2.4), "UNRATE": (4.4, 4.3, 4.1), "NFCI": (-0.48, -0.5, -0.6),
          "DEXUSEU": (1.1700, 1.16, 1.04)}


class Fred:
    """Faux FRED : répond par série ; note les demandes ; peut faire échouer certaines séries."""

    def __init__(self, broken=(), last_day="2026-12-24"):
        self.calls, self.broken, self.last_day = [], set(broken), last_day

    def __call__(self, url, params=None, timeout=None):
        self.calls.append(SimpleNamespace(url=url, params=dict(params)))
        sid = params["series_id"]
        if sid in self.broken:
            return SimpleNamespace(status_code=500, json=lambda: {})
        now, month, year = VALUES[sid]
        last = datetime.strptime(self.last_day, "%Y-%m-%d")
        rows = [{"date": (last + timedelta(days=1)).strftime("%Y-%m-%d"), "value": "."},        # valeur manquante : écartée
                {"date": self.last_day, "value": str(now)},
                {"date": (last - timedelta(days=33)).strftime("%Y-%m-%d"), "value": str(month)},
                {"date": (last - timedelta(days=368)).strftime("%Y-%m-%d"), "value": str(year)}]
        return SimpleNamespace(status_code=200, json=lambda: {"observations": rows})


def test_sans_cle_rien_ne_part(monkeypatch):
    fred = Fred()
    assert macro.key() == "" and macro.read(NOW, fred)["series"] == [] and fred.calls == []
    assert macro.public_view(macro.read(NOW, fred)) is None and macro.facts_text(None) == ""
    assert site_builder._macro(None) is None


def test_lecture_dates_et_demandes(monkeypatch):
    monkeypatch.setenv("FRED_API", f"ma clé : {KEY.upper()}")   # reconnue même entourée de texte, quelle que soit la casse
    fred = Fred()
    state = macro.read(NOW, fred)
    assert [s["id"] for s in state["series"]] == [s["id"] for s in macro.SERIES] and state["failed"] == []
    assert not {"BAMLH0A0HYM2", "VIXCLS"} & {c.params["series_id"] for c in fred.calls} and len(macro.SERIES) == 9
    call = fred.calls[0]
    assert call.url == "https://api.stlouisfed.org/fred/series/observations" and call.params["api_key"] == KEY and call.params["file_type"] == "json"
    by_call = {c.params["series_id"]: c.params for c in fred.calls}
    assert by_call["CPIAUCSL"]["units"] == "pc1" and "units" not in by_call["DFF"]     # l'inflation est demandée en variation sur un an
    fed = next(s for s in state["series"] if s["id"] == "DFF")
    assert (fed["value"], fed["date"], fed["month_ago"], fed["year_ago"], fed["stale"]) == (3.6, "2026-12-24", 3.85, 4.35, False)
    view = macro.public_view(state)
    assert KEY not in json.dumps(view) and all("check" not in s for s in view["series"]) and "FRED" in view["source"]


def test_regles_de_lecture(monkeypatch):
    monkeypatch.setenv("FRED_API", KEY)
    text = " ".join(macro.readings(macro.read(NOW, Fred())["series"]))
    assert "Courbe des taux inversée (-0,25 point)" in text
    assert "Inflation aux États-Unis : 3,4 % sur un an, nettement au-dessus de la cible de 2 %" in text
    assert "Inflation en zone euro : 2,1 % sur un an, proche de la cible" in text
    assert "plus souples que leur moyenne historique (indice à -0,48" in text
    assert "haut rendement" not in text and "VIX" not in text      # séries de sociétés privées : jamais lues
    assert "La Fed a abaissé son taux de 0,75 point en un an (de 4,35 % à 3,60 %)" in text
    assert "La BCE a abaissé son taux de 1,00 point" in text
    # Un chiffre trop ancien est affiché comme tel et n'entre dans aucune lecture.
    old = macro.read(NOW, Fred(last_day="2026-06-01"))["series"]
    assert all(s["stale"] for s in old) and macro.readings(old) == []


def test_serie_en_echec_les_autres_restent(monkeypatch):
    monkeypatch.setenv("FRED_API", KEY)
    state = macro.read(NOW, Fred(broken={"NFCI", "UNRATE"}))
    assert state["failed"] == ["UNRATE", "NFCI"] and len(state["series"]) == len(macro.SERIES) - 2
    assert macro.public_view(state)["failed"] == ["UNRATE", "NFCI"]
    assert not any("Conditions financières" in r for r in macro.readings(state["series"]))


def test_relecture_toutes_les_six_heures_et_panne(monkeypatch, tmp_path):
    monkeypatch.setenv("FRED_API", KEY)
    fred = Fred()
    first = macro.refresh(None, NOW, fred)
    assert len(fred.calls) == len(macro.SERIES)
    assert macro.refresh(first, NOW + timedelta(hours=5), fred) is first and len(fred.calls) == len(macro.SERIES)   # pas de relecture avant six heures
    later = macro.refresh(first, NOW + timedelta(hours=7), fred)
    assert len(fred.calls) == 2 * len(macro.SERIES) and later["generated_at"] != first["generated_at"]
    # FRED entièrement en panne : la lecture précédente est gardée, et c'est dit.
    down = macro.refresh(first, NOW + timedelta(hours=7), Fred(broken=set(VALUES)))
    assert down["series"] == first["series"] and "précédente" in down["note"]
    # État gardé sur disque : relu tel quel ; un fichier abîmé est ignoré.
    path = tmp_path / "macro.json"
    path.write_text(json.dumps(first), encoding="utf-8")
    assert macro.load_state(path) == first
    path.write_text("{abîmé", encoding="utf-8")
    assert macro.load_state(path) is None and macro.load_state(tmp_path / "absent.json") is None


def test_controle_croise_avec_le_catalogue(monkeypatch):
    monkeypatch.setenv("FRED_API", KEY)
    series = macro.read(NOW, Fred())["series"]
    close = macro.cross_check(series, {"details": {"EURUSD=X": {"dates": ["2026-12-23", "2026-12-24"], "history": [1.16, 1.1712]}}})
    assert len(close) == 1 and close[0]["agree"] and close[0]["yahoo"] == 1.1712 and close[0]["gap_pct"] < 1
    far = macro.cross_check(series, {"details": {"EURUSD=X": {"dates": ["2026-12-24"], "history": [1.25]}}})
    assert not far[0]["agree"] and far[0]["gap_pct"] > 6       # écart signalé, jamais corrigé en silence
    assert macro.cross_check(series, {"details": {"EURUSD=X": {"dates": ["2026-12-20"], "history": [1.17]}}}) == []   # pas la même date : pas de comparaison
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
    monkeypatch.setattr(news_agent, "fetch_news", lambda *a, **k: ([item("La Fed se réunit", "Journal A", category="macro")], []))
    news_agent.run("AAA", get_settings())
    assert "<macro>" not in seen["user"]                         # sans clé : uniquement les titres
    monkeypatch.setenv("FRED_API", KEY)
    monkeypatch.setenv("SENTINEL_STATE_DIR", str(tmp_path))
    state = macro.read(NOW, Fred())
    state["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")   # lecture récente : aucune requête
    (tmp_path / "macro.json").write_text(json.dumps(state), encoding="utf-8")
    monkeypatch.setattr(macro.requests, "get", lambda *a, **k: (_ for _ in ()).throw(AssertionError("aucun appel attendu")))
    news_agent.run("AAA", get_settings())
    assert "<macro>\nTaux directeur américain (Fed) : 3.6 % au 2026-12-24, un mois avant : 3.85 %, un an avant : 4.35 %" in seen["user"]
    assert "Lecture : Courbe des taux inversée" in seen["user"] and "`<macro>`" in seen["system"] and KEY not in seen["user"]
    # MACRO=0 l'arrête ; une panne ne bloque jamais l'analyse.
    monkeypatch.setenv("MACRO", "0")
    news_agent.run("AAA", get_settings())
    assert "<macro>" not in seen["user"]
    monkeypatch.delenv("MACRO")
    monkeypatch.setattr(macro, "refresh", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("panne")))
    assert news_agent.run("AAA", get_settings()).disponible


def test_page_etat_garde_entre_deux_constructions(monkeypatch, tmp_path):
    monkeypatch.setenv("FRED_API", KEY)
    monkeypatch.setenv("WATCH_STATE_PATH", str(tmp_path / "etat" / "watch.json"))
    fred = Fred()
    monkeypatch.setattr(macro.requests, "get", fred)
    view = site_builder._macro({"details": {}})
    assert len(view["series"]) == len(macro.SERIES) and (tmp_path / "etat" / "macro.json").exists() and KEY not in (tmp_path / "etat" / "macro.json").read_text()
    again = site_builder._macro({"details": {}})
    assert again["generated_at"] == view["generated_at"] and len(fred.calls) == len(macro.SERIES)   # deuxième construction : aucune requête
    monkeypatch.setenv("MACRO", "0")
    assert site_builder._macro(None) is None
    monkeypatch.delenv("MACRO")
    monkeypatch.setattr(macro, "refresh", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("panne")))
    assert site_builder._macro(None) is None
