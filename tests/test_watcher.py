"""Veilleur d'actualités : titres nouveaux, appel du modèle, signalements, plafond, pannes, identifiants Telegram."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

import usage_log
import watcher
from agents.llm_client import LLMError
from agents.news_agent import NewsItem
from config import get_settings
from tests.test_openrouter import clear_keys

NOW = datetime(2026, 12, 23, 10, 0, tzinfo=timezone.utc)


def item(title: str, link: str = "https://exemple.fr/a") -> NewsItem:
    return NewsItem(title=title, source="Journal", published="2026-12-23 09:30", category="actif", link=link)


@pytest.fixture
def world(monkeypatch):
    clear_keys(monkeypatch)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("WATCHLIST", "AAA,BBB")
    for name in ("WATCH_MONTHLY_BUDGET_USD", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        monkeypatch.delenv(name, raising=False)
    state = {"titles": {"AAA": [item("AAA publie ses résultats")], "BBB": [item("BBB : article général")]},
             "answers": [], "asked": [], "sent": []}

    def fetch(ticker, settings, now=None):
        return f"Société {ticker}", state["titles"][ticker]

    def ask(role, system, user, schema, settings):
        state["asked"].append(user)
        usage_log.record("openrouter", "anthropic/claude-haiku-5.5", role, 900, 80, 0.0011)
        answer = state["answers"].pop(0)
        if isinstance(answer, Exception):
            raise answer
        return schema.model_validate(answer)

    state["run"] = lambda previous=None: watcher.run(get_settings(), previous, NOW, fetch, ask, lambda text: state["sent"].append(text) or True)
    return state


def test_premiere_lecture_memorise_sans_appeler_le_modele(world):
    first = world["run"]()
    assert world["asked"] == [] and first["signals"] == [] and first["usage"] == {"month": "2026-12", "calls": 0, "cost_usd": 0.0}
    assert first["seen"]["AAA"] == [watcher.title_key("AAA publie ses résultats")]
    # Même titre à la casse et à la ponctuation près : il n'est pas « nouveau ».
    assert watcher.title_key("AAA publie ses RÉSULTATS !") == watcher.title_key("aaa publie ses résultats")
    again = world["run"](first)
    assert world["asked"] == [] and again["usage"]["calls"] == 0  # rien de nouveau : aucun appel, aucun coût


def test_titre_nouveau_signalement_et_notification(world):
    first = world["run"]()
    world["titles"]["AAA"] = [item("AAA abaisse sa prévision annuelle", "https://exemple.fr/b")] + world["titles"]["AAA"]
    world["titles"]["BBB"] = [item("BBB : nouvel avis d'analyste")] + world["titles"]["BBB"]
    world["answers"] = [{"niveau": "important", "resume": "La société abaisse sa prévision annuelle <b>d'après un titre</b>.", "titres": [1]},
                        {"niveau": "rien de notable", "resume": "Opinion sans fait nouveau.", "titres": []}]
    second = world["run"](first)
    assert len(world["asked"]) == 2 and "1. [2026-12-23 09:30 UTC] AAA abaisse sa prévision annuelle" in world["asked"][0]
    assert "AAA publie ses résultats" not in world["asked"][0]  # seuls les titres nouveaux sont soumis
    assert len(second["signals"]) == 1
    signal = second["signals"][0]
    assert (signal["ticker"], signal["niveau"], signal["notified"]) == ("AAA", "important", True)
    assert signal["titres"] == [{"title": "AAA abaisse sa prévision annuelle", "source": "Journal",
                                 "published": "2026-12-23 09:30", "link": "https://exemple.fr/b"}]
    assert world["sent"] == ["Veille — Société AAA (AAA) : important\n\n" + signal["resume"] + "\n\n- AAA abaisse sa prévision annuelle (Journal)"]
    assert second["usage"]["calls"] == 2 and second["usage"]["cost_usd"] == pytest.approx(0.0022)
    third = world["run"](second)  # même actualité à la passe suivante : pas de doublon
    assert len(world["asked"]) == 2 and len(third["signals"]) == 1 and len(world["sent"]) == 1


def test_panne_du_modele_les_titres_seront_relus(world):
    first = world["run"]()
    world["titles"]["AAA"] = [item("AAA : annonce importante")] + world["titles"]["AAA"]
    world["answers"] = [LLMError("agent veille : quota atteint")]
    second = world["run"](first)
    assert second["signals"] == [] and "lecture impossible" in second["notes"][0]
    assert watcher.title_key("AAA : annonce importante") not in second["seen"]["AAA"]
    world["answers"] = [{"niveau": "à surveiller", "resume": "Annonce à préciser.", "titres": [1]}]
    third = world["run"](second)
    assert third["signals"][0]["niveau"] == "à surveiller"


def test_plafond_mensuel_et_remise_a_zero(world, monkeypatch):
    monkeypatch.setenv("WATCH_MONTHLY_BUDGET_USD", "0.001")
    first = world["run"]()
    first["usage"] = {"month": "2026-12", "calls": 9, "cost_usd": 0.0015}
    world["titles"]["AAA"] = [item("AAA : nouveauté")] + world["titles"]["AAA"]
    second = world["run"](first)
    assert world["asked"] == [] and "Plafond mensuel de la veille atteint" in second["notes"][0]
    assert watcher.title_key("AAA : nouveauté") in second["seen"]["AAA"]  # mémorisé : pas de rattrapage coûteux ensuite
    first["usage"]["month"] = "2026-11"  # nouveau mois : le compteur repart et la lecture reprend
    world["answers"] = [{"niveau": "rien de notable", "resume": "Rien.", "titres": []}]
    resumed = world["run"](first)
    assert len(world["asked"]) == 1 and resumed["usage"]["month"] == "2026-12" and resumed["usage"]["calls"] == 1


def test_sans_cle_ou_flux_en_panne(world, monkeypatch):
    def broken(ticker, settings, now=None):
        raise RuntimeError("flux indisponible")

    state = watcher.run(get_settings(), None, NOW, broken, None, lambda text: True)
    assert state["signals"] == [] and all("titres indisponibles" in note for note in state["notes"])
    monkeypatch.delenv("OPENROUTER_API_KEY")
    asleep = watcher.run(get_settings(), None, NOW, broken, None, lambda text: True)
    assert "en sommeil" in asleep["notes"][0]


def test_identifiants_telegram_dans_le_secret_unique(monkeypatch):
    import config

    clear_keys(monkeypatch)
    for name in ("API", "API_KEYS", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "GITHUB_ACTIONS"):
        monkeypatch.delenv(name, raising=False)
    token = "7123456789:" + "AbC-dEf_123" * 3 + "xy"
    monkeypatch.setenv("API", f"Clé OpenRouter\nsk-or-v1-{'a1' * 20}\nBot Telegram\n{token}\nchat id : 987654321\n")
    assert config.load_combined_keys() == ["OPENROUTER_API_KEY", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"]
    settings = get_settings()
    assert settings.telegram_bot_token == token and settings.telegram_chat_id == "987654321"
    # Un nombre qui n'est pas annoncé comme identifiant de conversation n'est pas pris.
    monkeypatch.delenv("TELEGRAM_CHAT_ID")
    monkeypatch.setenv("API", f"{token}\nmon numéro 0612345678\n")
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN")
    assert "TELEGRAM_CHAT_ID" not in config.load_combined_keys()


def test_vieil_article_qui_remonte_et_evenement_deja_signale(world, monkeypatch):
    first = world["run"]()
    # Un article d'hier que le flux n'avait pas encore montré : ce n'est pas une nouvelle, aucun appel.
    old = NewsItem(title="AAA : article d'hier", source="Journal", published="2026-12-22 08:00", category="actif", link="")
    world["titles"]["AAA"] = [old] + world["titles"]["AAA"]
    second = world["run"](first)
    assert world["asked"] == [] and watcher.title_key(old.title) in second["seen"]["AAA"]
    assert len(second["seen"]["AAA"]) == len(set(second["seen"]["AAA"]))  # pas de doublons dans la mémoire

    world["titles"]["AAA"] = [item("AAA abaisse sa prévision")] + world["titles"]["AAA"]
    world["answers"] = [{"niveau": "à surveiller", "resume": "Prévision abaissée.", "titres": [1]}]
    third = world["run"](second)
    assert len(third["signals"]) == 1 and third["signals"][0]["notified"] is False and world["sent"] == []  # « à surveiller » : page seulement
    # Un nouveau titre sur le même sujet : le modèle reçoit le rappel, et un signalement sur les mêmes titres est écarté.
    world["titles"]["AAA"] = [item("AAA : réactions à la prévision abaissée")] + world["titles"]["AAA"]
    world["answers"] = [{"niveau": "rien de notable", "resume": "Répétition.", "titres": []}]
    fourth = world["run"](third)
    assert "<deja_signale>\n- Prévision abaissée." in world["asked"][-1] and len(fourth["signals"]) == 1
    monkeypatch.setenv("WATCH_NOTIFY_LEVEL", "tout")
    world["titles"]["BBB"] = [item("BBB annonce une acquisition")] + world["titles"]["BBB"]
    world["answers"] = [{"niveau": "à surveiller", "resume": "Acquisition annoncée.", "titres": [1]}]
    fifth = world["run"](fourth)
    assert fifth["signals"][0]["notified"] is True and len(world["sent"]) == 1


def test_relecture_de_la_memoire_publiee(monkeypatch):
    import importlib

    import requests

    real = importlib.reload(watcher)  # la fixture générale neutralise la relecture : on teste ici la vraie
    monkeypatch.setattr(real.time, "sleep", lambda seconds: None)
    answers, calls = [], []

    class Reply:
        def __init__(self, status, body): self.status_code, self._body = status, body
        def json(self):
            if isinstance(self._body, Exception): raise self._body
            return self._body

    def fake_get(url, params=None, timeout=None, headers=None):
        calls.append((url, params))
        answer = answers.pop(0)
        if isinstance(answer, Exception): raise answer
        return answer

    monkeypatch.setattr(real.requests, "get", fake_get)
    assert real.load_previous(None) == (None, "adresse de la page inconnue") and calls == []
    answers[:] = [Reply(404, None)]
    assert real.load_previous("https://x/watch.json")[1].endswith("(première passe)") and len(calls) == 1  # un 404 n'est pas retenté
    # Une panne passagère est retentée, sans passer par le cache : l'état finit par être relu.
    answers[:] = [requests.ConnectionError("coupure"), Reply(503, None), Reply(200, {"seen": {"AAA": ["k"]}, "generated_at": "2026-12-23T10:00:00Z"})]
    state, detail = real.load_previous("https://x/watch.json")
    assert state["seen"] == {"AAA": ["k"]} and detail == "relue" and all("ts" in params for _, params in calls)
    answers[:] = [Reply(200, ValueError("pas du json")), Reply(200, {"autre": 1}), Reply(500, None)]
    assert real.load_previous("https://x/watch.json") == (None, "réponse HTTP 500")
    answers[:] = [Reply(200, {"seen": {}})]
    assert real.published("https://x/watch.json") == {"seen": {}}
