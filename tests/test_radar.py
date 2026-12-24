"""Radar du monde : regroupement des titres, classement, hypothèses, mesure, et isolation en cas de panne."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

import catalogue
import radar
from agents.news_agent import NewsItem
from config import get_settings
from tests.test_openrouter import clear_keys

NOW = datetime(2026, 12, 24, 9, 0, tzinfo=timezone.utc)


def item(title: str, source: str, minute: int = 0) -> NewsItem:
    return NewsItem(title=f"{title} - {source}", source=source, published=f"2026-12-24 08:{minute:02d}", category="x", link="https://exemple.fr/a")


def listing() -> dict:
    dates = [(datetime(2026, 11, 1) + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(60)]
    def sheet(step): return {"dates": dates, "history": [100.0 + step * i for i in range(60)]}
    assets = [{"ticker": t, "name": t, "price": 150.0, "date": "2026-11-30", "volatility_pct": 20.0} for t in ("CL=F", "GLD", "^GSPC", "NVDA", "BTC-USD")]
    return {"assets": assets, "details": {"CL=F": sheet(1.0), "GLD": sheet(-1.0), "^GSPC": sheet(0.01), "NVDA": sheet(0.5)}}


@pytest.fixture
def world(monkeypatch):
    clear_keys(monkeypatch)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    state = {"titles": {d: [] for d in radar.DOMAINS}, "answers": [], "asked": []}
    state["titles"]["geopolitique"] = [
        item("Frappes massives sur la capitale ukrainienne cette nuit", "Journal A", 1), item("Ukraine : frappes massives sur la capitale cette nuit", "Journal B", 2),
        item("La capitale ukrainienne visée par des frappes massives", "Agence C", 3), item("Un titre isolé sans rapport avec le reste du monde", "Journal D", 4)]
    state["titles"]["societe"] = [
        item("Grève surprise des trains régionaux entre Marseille et Nice", "Quotidien E", 5), item("Trains régionaux Marseille Nice : grève surprise ce matin", "Radio F", 6),
        item("Marseille Nice : la grève surprise des trains régionaux se poursuit", "Site G", 7)]

    def fetch(domain, now):
        return state["titles"][domain]

    def ask(role, system, user, schema, settings):
        state["asked"].append(user)
        answer = state["answers"].pop(0)
        if isinstance(answer, Exception):
            raise answer
        return schema.model_validate(answer)

    state["run"] = lambda previous=None, now=NOW, **kw: radar.run(get_settings(), previous, listing(), now, fetch, ask, **kw)
    return state


def test_carte_des_liens_valide():
    """Chaque actif de la carte existe dans le catalogue, et chaque sens est un des trois prévus."""
    known = {ticker for tickers in catalogue.CATEGORIES.values() for ticker in tickers}
    links = radar.load_links()
    assert "autre" in links and links["autre"]["channels"] == []
    for kind, entry in links.items():
        assert entry["label"] and (kind in radar.KEYWORDS or kind == "autre")
        for channel in entry["channels"]:
            assert channel["direction"] in ("hausse", "baisse", "agitation") and channel["assets"]
            assert set(channel["assets"]) <= known, (kind, channel["label"], set(channel["assets"]) - known)


def test_regroupement_des_titres():
    groups = radar.cluster([item("Frappes massives sur la capitale ukrainienne cette nuit", "A"), item("Ukraine : frappes massives sur la capitale cette nuit", "B"),
                            item("La banque centrale abaisse son taux directeur de 25 points", "C"), item("Court", "D")])
    sizes = sorted(len(g) for g in groups)
    assert sizes == [1, 2]  # les deux titres sur les frappes ensemble, la banque centrale à part, le titre trop court écarté
    assert radar.tokens("Frappes massives sur la capitale - Le Journal du Soir") == {"frappes", "massives", "capitale"}  # sans le nom du média
    assert radar.keyword_type(["Earthquake hits the coast", "Séisme au large"]) == "catastrophe_naturelle_ou_climat" and radar.keyword_type(["Rien de tel"]) == "autre"


def test_passe_complete_hypotheses_et_evenement_local(world):
    world["answers"] = [{"evenements": [
        {"numero": 1, "type": "conflit_ou_tension_geopolitique", "portee": "mondiale", "resume": "Des frappes massives visent la capitale ukrainienne.", "meme_que": 0},
        {"numero": 2, "type": "mouvement_social_ou_greve", "portee": "locale", "resume": "Une grève touche 97 trains.", "meme_que": 0}]}]
    state = world["run"]()
    assert len(state["events"]) == 2 and len(world["asked"]) == 1 and state["usage"]["calls"] == 1
    war = next(e for e in state["events"] if e["domain"] == "geopolitique")
    assert war["sources"] == 3 and war["type"] == "conflit_ou_tension_geopolitique" and war["classified_by"] == "modèle"
    # Hypothèses : seuls les actifs présents dans le catalogue du jour, avec leur cours d'alors.
    oil = next(l for l in war["links"] if l["channel"] == "Pétrole et gaz")
    assert oil["direction"] == "hausse" and oil["assets"] == [{"ticker": "CL=F", "price": 150.0, "date": "2026-11-30"}]
    strike = next(e for e in state["events"] if e["domain"] == "societe")
    assert strike["scope"] == "locale" and strike["links"] == []  # un fait local ne crée aucune hypothèse de marché
    assert "97" not in strike["summary"]  # un chiffre absent des titres : le résumé du modèle est écarté, le titre reste
    # Passe suivante trop proche : rien n'est relu ni payé. Une heure plus tard, mêmes titres : aucun nouvel appel.
    assert world["run"](state, NOW + timedelta(minutes=10))["generated_at"] == state["generated_at"]
    later = world["run"](state, NOW + timedelta(minutes=70))
    assert len(world["asked"]) == 1 and len(later["events"]) == 2 and later["events"][0]["last_seen"] > state["events"][0]["first_seen"]


def test_meme_histoire_fusionnee_et_panne_du_modele(world):
    world["titles"]["economie"] = [item("Ukraine capital hit by massive overnight strikes", "Wire H", 8), item("Massive overnight strikes hit Ukraine capital", "Paper I", 9),
                                   item("Overnight strikes: Ukraine capital hit, massive damage", "Site J", 10)]
    world["answers"] = [{"evenements": [
        {"numero": 1, "type": "conflit_ou_tension_geopolitique", "portee": "mondiale", "resume": "Frappes sur la capitale.", "meme_que": 0},
        {"numero": 2, "type": "conflit_ou_tension_geopolitique", "portee": "mondiale", "resume": "Même fait, en anglais.", "meme_que": 1},
        {"numero": 3, "type": "autre", "portee": "locale", "resume": "Grève locale.", "meme_que": 0}]}]
    state = world["run"]()
    assert len(state["events"]) == 2 and max(e["sources"] for e in state["events"]) == 6  # une seule histoire, sources cumulées
    # Panne du modèle : classement par mots-clés, aucune hypothèse enregistrée, et la passe aboutit quand même.
    world["answers"] = [RuntimeError("panne")]
    broken = world["run"]()
    assert any("mots-clés" in note for note in broken["notes"]) and all(e["links"] == [] for e in broken["events"])
    assert {e["classified_by"] for e in broken["events"]} == {"mots-clés"}
    # Plafond de dépense atteint : même repli, sans appel.
    capped = world["run"]({"generated_at": "2026-12-01T00:00:00Z", "events": [], "usage": {"month": "2026-12", "calls": 9, "cost_usd": 5.0}}, budget_usd=3.0)
    assert len(world["asked"]) == 2 and any("Plafond" in note for note in capped["notes"])


def test_mesure_des_hypotheses_et_vue_publiee(world):
    world["answers"] = [{"evenements": [
        {"numero": 1, "type": "conflit_ou_tension_geopolitique", "portee": "mondiale", "resume": "Frappes sur la capitale.", "meme_que": 0},
        {"numero": 2, "type": "autre", "portee": "locale", "resume": "Grève.", "meme_que": 0}]}]
    state = world["run"]()
    measures = {(m["channel"], m["horizon"]): m for m in radar.measure(state, listing())}
    # Pétrole supposé en hausse : le cours simulé monte, l'hypothèse se vérifie. Or supposé en hausse : il baisse.
    assert measures[("Pétrole et gaz", 5)]["match_pct"] == 100 and measures[("Or, valeur refuge", 5)]["match_pct"] == 0
    assert measures[("Indices actions et indice de peur", 5)]["match_pct"] is None  # « agitation » : pas de sens supposé
    assert all(m["reading"] == "trop tôt" for m in measures.values())  # une observation n'est pas une mesure
    # Deux événements du même type le même jour ne comptent qu'une fois par actif.
    state["events"].append({**state["events"][0], "id": "copie"})
    assert {(m["channel"], m["horizon"]): m for m in radar.measure(state, listing())}[("Pétrole et gaz", 5)]["n"] == 1
    view = radar.public_view(state, listing(), ["CL=F"], NOW)
    assert view["events"][0]["touches_watchlist"] and view["events"][0]["links"][0]["assets"][0]["watched"] is True
    old = radar.public_view(state, listing(), [], NOW + timedelta(days=5))
    assert old["events"] == [] and old["tracked"] == 3  # plus affiché après 48 heures, mais gardé pour la mesure


def test_etat_abime_et_isolation(tmp_path, monkeypatch):
    assert radar.clean_state("texte") is None and radar.clean_state({"events": "x"}) is None
    kept = radar.clean_state({"events": [{"id": "a", "keys": [], "first_seen": "2026-12-24T09:00:00Z", "links": []}, {"id": 3}, "x"], "usage": {"calls": "x"}})
    assert len(kept["events"]) == 1 and kept["usage"]["calls"] == 0
    assert radar.load_state(tmp_path / "absent.json") is None and radar.load_state(None) is None
    # Une panne du radar ne doit jamais empêcher la page : la fonction d'intégration rend None et rien n'est levé.
    import site_builder

    monkeypatch.setenv("RADAR", "1")
    monkeypatch.setattr(radar, "run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("panne")))
    assert site_builder._radar(tmp_path, get_settings(), None) is None and not (tmp_path / "radar.json").exists()
    monkeypatch.setenv("RADAR", "0")
    assert site_builder._radar(tmp_path, get_settings(), None) is None
