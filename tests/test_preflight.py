"""Contrôle avant paiement, réutilisation des étapes payées, incidents, repli général sur OpenRouter."""

from __future__ import annotations

import json

import pytest
from pydantic import BaseModel

import database
import preflight
import usage_log
from agents import llm_client
from config import get_settings
from preflight import check as real_check  # la version réelle, avant neutralisation par la fixture
from tests.test_openrouter import FakeResponse, answer, clear_keys, sent  # noqa: F401


class Avis(BaseModel):
    resume: str
    note: int


CATALOGUE = {"google/gemini-3.8-flash", "openai/gpt-6.3-astra", "anthropic/claude-opus-5.6", "anthropic/claude-sonnet-5.6"}


@pytest.fixture
def world(monkeypatch):
    """Clés fictives et réponses réglables des services interrogés par le contrôle."""
    clear_keys(monkeypatch)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    state = {"anthropic": None, "account": {"balance": 5.0}, "catalogue": CATALOGUE}
    monkeypatch.setattr(preflight, "anthropic_problem", lambda settings: state["anthropic"])
    monkeypatch.setattr(usage_log, "openrouter_account", lambda key, timeout=20: state["account"])
    monkeypatch.setattr(preflight, "openrouter_catalogue", lambda timeout=20: state["catalogue"])
    return state


def test_tout_va_bien_avec_les_deux_cles(world, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    report = real_check(1)
    assert report["ok"] and report["blocking"] == []
    assert report["served_by"] == {"news": ("google/gemini-3.8-flash", "openrouter"),
                                   "risk": ("openai/gpt-6.3-astra", "openrouter"), "cio": ("claude-opus-5-6", "anthropic")}
    assert "besoin estimé : 0,76 $" in report["notes"][0].replace(".", ",")  # actualités + avocat du diable + marge


def test_cle_anthropic_inutilisable_bascule_sur_openrouter(world, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-refusee")
    world["anthropic"] = "clé refusée par Anthropic"
    report = real_check(1)
    assert report["ok"] and report["served_by"]["cio"] == ("claude-opus-5-6", "openrouter")
    assert "passent par OpenRouter" in report["notes"][0] and get_settings().provider_for("cio") == "openrouter"
    monkeypatch.delenv("LLM_PROVIDER")
    # Sans clé OpenRouter pour prendre le relais : arrêt avant toute dépense.
    monkeypatch.delenv("OPENROUTER_API_KEY")
    report = real_check(1)
    assert not report["ok"] and "aucune clé OpenRouter pour prendre le relais" in report["blocking"][0]


def test_solde_insuffisant_modele_absent_cle_refusee(world, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    world["account"] = {"balance": 0.60}
    report = real_check(2)  # deux actifs, tout par OpenRouter : 2 × 0,41 + 0,50 de marge
    assert not report["ok"] and "Solde OpenRouter insuffisant : 0.60 $ pour environ 1.32 $" in report["blocking"][0]
    world["account"] = {"balance": 5.0}
    world["catalogue"] = CATALOGUE - {"openai/gpt-6.3-astra"}
    assert "absent(s) du catalogue OpenRouter : openai/gpt-6.3-astra" in real_check(1)["blocking"][0]
    world["catalogue"], world["account"] = None, None  # catalogue et solde illisibles : on n'empêche pas l'analyse
    report = real_check(1)
    assert report["ok"] and "illisible" in report["notes"][0]
    world["account"] = {"error": "clé OpenRouter refusée"}
    assert real_check(1)["blocking"] == ["Clé OpenRouter refusée."]


def test_controle_bloque_avant_toute_depense(monkeypatch, capsys):
    import main

    monkeypatch.setattr(preflight, "check", lambda n, settings=None: {
        "ok": False, "notes": [], "blocking": ["Solde OpenRouter insuffisant."], "served_by": {}})
    called = []
    monkeypatch.setattr(main, "run_analysis", lambda ticker, **kwargs: called.append(ticker))
    args = main.argparse.Namespace(force=False, no_save=False, telegram=False)
    assert main.analyse_tickers(["AAA", "BBB"], args) == ([], 2) and called == []
    assert "Analyse non lancée — Solde OpenRouter insuffisant." in capsys.readouterr().out
    assert "Analyse non lancée" in database.recent_incidents()[0]["message"]


def test_incidents_et_reserve_d_etapes(tmp_path):
    db = tmp_path / "x.db"
    database.record_incident("MC.PA", "Analyse impossible — erreur API 400", db)
    database.record_incident("cio", "repli", db)
    assert [i["subject"] for i in database.recent_incidents(db_path=db)] == ["cio", "MC.PA"]
    assert database.cache_get("mc.pa", "2026-12-22", "news", db) is None
    database.cache_put("MC.PA", "2026-12-22", "news", "m", '{"a": 1}', db)
    assert database.cache_get("mc.pa", "2026-12-22", "news", db) == '{"a": 1}'
    assert database.cache_get("MC.PA", "2026-12-23", "news", db) is None  # autre séance : pas de réutilisation


def test_etapes_payees_reutilisees_apres_un_echec(monkeypatch):
    """La décision échoue une première fois ; à la relance, ni les actualités ni l'avocat du diable ne sont repayés."""
    import orchestrator
    from agents import cio_agent, news_agent, quant_agent, risk_agent
    from tests.conftest import make_ohlcv

    quant, data = quant_agent.analyze("AAA", make_ohlcv(), "test", get_settings())
    monkeypatch.setattr(quant_agent, "run", lambda ticker, settings=None: (quant, data))
    monkeypatch.setattr(orchestrator, "load_fundamentals", lambda ticker: None)
    calls = {"news": 0, "risk": 0, "cio": 0}
    news = news_agent.NewsReport(disponible=True, asset_name="Société A", asset_class="action", n_titres=1, sources_en_echec=[],
                                 titres=[], analyse=news_agent.NewsAnalysis(
                                     sentiment="neutre", score_sentiment=0, resume="r", lecture_macro="m", catalyseurs=[],
                                     risques_macro=[], couverture="faible", limites="l"))
    risk_fields = {name: ([] if "list" in str(field.annotation) else "modéré" if name == "niveau_risque" else "x")
                   for name, field in risk_agent.RiskAnalysis.model_fields.items()}

    def fake_news(ticker, settings=None):
        calls["news"] += 1
        return news

    def fake_risk(q, n, settings=None, fundamentals=None):
        calls["risk"] += 1
        return risk_agent.RiskAnalysis.model_validate(risk_fields)

    def failing_cio(*args, **kwargs):
        calls["cio"] += 1
        raise llm_client.LLMError("agent cio : erreur API 400")

    monkeypatch.setattr(news_agent, "run", fake_news)
    monkeypatch.setattr(risk_agent, "run", fake_risk)
    monkeypatch.setattr(cio_agent, "decide", failing_cio)
    for _ in range(2):
        with pytest.raises(llm_client.LLMError):
            orchestrator.run_analysis("AAA")
    assert calls == {"news": 1, "risk": 1, "cio": 2}


def test_toute_panne_anthropic_declenche_le_repli(monkeypatch, sent):  # noqa: F811
    import anthropic

    calls, queue = sent
    clear_keys(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    httpx = anthropic._exceptions.httpx2
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    seen = []

    def client_raising(status, error_class):
        class Messages:
            @staticmethod
            def parse(**kwargs):
                seen.append("betas" in kwargs)
                raise error_class("Your credit balance is too low", response=httpx.Response(status, request=request), body=None)
        return type("Client", (), {"messages": Messages, "beta": type("Beta", (), {"messages": Messages})})

    for status, error_class in ((400, anthropic.BadRequestError), (404, anthropic.NotFoundError),
                                (429, anthropic.RateLimitError), (500, anthropic.InternalServerError)):
        seen.clear()
        monkeypatch.setattr(llm_client, "_client", lambda key, s=status, e=error_class: client_raising(s, e))
        queue.append(FakeResponse(answer(json.dumps({"resume": "ok", "note": status}))))
        assert llm_client.call_structured("cio", "s", "u", Avis).note == status
        # Une requête refusée (400) est d'abord réessayée sans l'option de repli côté serveur.
        assert seen == ([True, False] if status == 400 else [True])
    incident = database.recent_incidents()[0]
    assert incident["subject"] == "cio" and "API Anthropic en échec" in incident["message"] and "sk-" not in incident["message"]
