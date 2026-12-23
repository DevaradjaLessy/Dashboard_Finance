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


# Tarifs par jeton (lu, écrit), comme dans le catalogue public.
CATALOGUE = {"google/gemini-3.8-flash": (0.83e-6, 4.12e-6), "openai/gpt-6.3-astra": (8e-6, 40e-6),
             "anthropic/claude-opus-5.6": (4e-6, 20e-6), "anthropic/claude-sonnet-5.6": (2e-6, 10e-6)}


@pytest.fixture
def world(monkeypatch):
    """Clés fictives et réponses réglables des services interrogés par le contrôle."""
    clear_keys(monkeypatch)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setattr(preflight, "_anthropic_cache", {})
    state = {"anthropic": None, "account": {"balance": 5.0}, "catalogue": CATALOGUE}
    monkeypatch.setattr(preflight, "anthropic_problem", lambda settings: state["anthropic"])
    monkeypatch.setattr(usage_log, "openrouter_account", lambda key, timeout=20: state["account"])
    monkeypatch.setattr(preflight, "openrouter_catalogue", lambda timeout=20: state["catalogue"])
    return state


def test_les_deux_comptes_fonctionnent(world, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    report = real_check(1)
    assert report["ok"] and report["blocking"] == []
    # Claude sur les crédits Anthropic ; Gemini et GPT restent chez OpenRouter.
    assert report["served_by"] == {"news": ("google/gemini-3.8-flash", "openrouter"),
                                   "risk": ("openai/gpt-6.3-astra", "openrouter"), "cio": ("claude-opus-5-6", "anthropic")}
    assert "Compte Anthropic opérationnel" in report["notes"][0]
    # Moment le plus exigeant chez OpenRouter : l'avocat du diable. 0,01 $ déjà dépensé + 3,5 × 0,288 $.
    assert "besoin estimé : 1,02 $" in report["notes"][1].replace(".", ",")
    assert preflight.required_balance(report["served_by"], CATALOGUE, 1) == pytest.approx(0.01 + 3.5 * (6000 * 8e-6 + 6000 * 40e-6))
    assert real_check(1)["served_by"] == report["served_by"]  # le choix tient pour l'actif suivant


def test_openrouter_vide_tout_revient_a_claude_sur_les_credits_anthropic(world, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    world["account"] = {"balance": 0.20}
    report = real_check(1)
    assert report["ok"] and report["served_by"] == {"news": ("claude-sonnet-5-6", "anthropic"),
                                                    "risk": ("claude-opus-5-6", "anthropic"), "cio": ("claude-opus-5-6", "anthropic")}
    assert "Solde OpenRouter insuffisant (0.20 $) pour google/gemini-3.8-flash, openai/gpt-6.3-astra" in report["notes"][1]


def test_compte_anthropic_sans_credit_ou_cle_refusee(world, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    world["anthropic"] = preflight.NO_CREDIT
    report = real_check(1)
    assert report["ok"] and report["served_by"]["cio"] == ("claude-opus-5-6", "openrouter")
    assert report["notes"][0].startswith("Compte Anthropic sans crédit") and "inutilisable" not in report["notes"][0]
    assert get_settings().provider_for("cio") == "openrouter"
    world["anthropic"] = "clé refusée par Anthropic"
    assert "Clé Anthropic inutilisable (clé refusée par Anthropic)" in real_check(1)["notes"][0]
    # Sans clé OpenRouter pour prendre le relais : arrêt avant toute dépense.
    monkeypatch.delenv("OPENROUTER_API_KEY")
    report = real_check(1)
    assert not report["ok"] and "aucune clé OpenRouter pour prendre le relais" in report["blocking"][0]


def test_choix_explicite_de_l_utilisateur_respecte(world, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")  # demandé par l'utilisateur : l'API Anthropic n'est pas interrogée
    monkeypatch.setattr(preflight, "anthropic_problem", lambda settings: pytest.fail("ne doit pas être appelé"))
    assert real_check(1)["served_by"]["cio"] == ("claude-opus-5-6", "openrouter")


def test_controle_reel_du_compte_anthropic(monkeypatch):
    """Clé valide mais compte sans crédit : c'est la requête d'un jeton qui le révèle."""
    import anthropic

    clear_keys(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setattr(preflight, "_anthropic_cache", {})
    httpx = anthropic._exceptions.httpx2
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    state = {"credit": False, "calls": 0}

    class Client:
        class models:
            @staticmethod
            def list(limit):
                return []

        class messages:
            @staticmethod
            def create(**kwargs):
                state["calls"] += 1
                assert kwargs["model"] == "claude-haiku-5-5" and kwargs["max_tokens"] == 1
                if not state["credit"]:
                    raise anthropic.BadRequestError("Your credit balance is too low to access the Anthropic API.",
                                                    response=httpx.Response(400, request=request), body=None)
                return type("Reply", (), {"usage": type("Usage", (), {"input_tokens": 8, "output_tokens": 1})})

    monkeypatch.setattr(llm_client, "_client", lambda key: Client)
    assert preflight.anthropic_problem(get_settings()) == preflight.NO_CREDIT
    assert preflight.anthropic_problem(get_settings()) == preflight.NO_CREDIT and state["calls"] == 1  # résultat gardé
    monkeypatch.setattr(preflight, "_anthropic_cache", {})
    state["credit"] = True
    assert preflight.anthropic_problem(get_settings()) is None
    assert usage_log.summary()["recent"][0]["role"] == "contrôle"


def test_solde_insuffisant_modele_absent_cle_refusee(world, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    world["account"] = {"balance": 0.60}
    report = real_check(2)  # deux actifs : 0,41 $ pour le premier, puis 1,02 $ exigés au moment le plus cher du second
    assert not report["ok"] and "Solde OpenRouter insuffisant : 0.60 $ pour environ 1.43 $" in report["blocking"][0]
    world["account"] = {"balance": 1.40}  # le solde réel du 2026-12-23 : un actif passe, deux non
    assert real_check(1)["ok"] and not real_check(2)["ok"]
    world["account"] = {"balance": 5.0}
    world["catalogue"] = {k: v for k, v in CATALOGUE.items() if k != "openai/gpt-6.3-astra"}
    assert "absent(s) du catalogue OpenRouter : openai/gpt-6.3-astra" in real_check(1)["blocking"][0]
    world["catalogue"], world["account"] = None, None  # catalogue et solde illisibles : on n'empêche pas l'analyse
    report = real_check(1)
    assert report["ok"] and "illisible" in report["notes"][0]
    world["account"] = {"balance": 0.80}  # tarifs illisibles : dépense attendue + marge fixe (0,41 + 0,50)
    assert "pour environ 0.91 $" in real_check(1)["blocking"][0]
    world["account"] = {"error": "clé OpenRouter refusée"}
    assert real_check(1)["blocking"] == ["Clé OpenRouter refusée."]


def test_controle_refait_avant_chaque_actif(monkeypatch, capsys):
    """Le solde baisse au fil des analyses : le deuxième actif est arrêté avant d'être payé à moitié."""
    import main

    answers = iter([{"ok": True, "notes": ["Solde OpenRouter : 1.40 $ (besoin estimé : 1.32 $)."], "blocking": [], "served_by": {}},
                    {"ok": False, "notes": [], "blocking": ["Solde OpenRouter insuffisant."], "served_by": {}}])
    monkeypatch.setattr(preflight, "check", lambda n, settings=None: next(answers))
    called = []

    def fake_run(ticker, **kwargs):
        called.append(ticker)
        raise main.LLMError("arrêt du test")

    monkeypatch.setattr(main, "run_analysis", fake_run)
    args = main.argparse.Namespace(force=False, no_save=False, telegram=False)
    results, failures = main.analyse_tickers(["AAA", "BBB"], args)
    assert called == ["AAA"] and failures == 2  # AAA a échoué dans ce test, BBB n'a pas été lancé
    assert "Analyse non lancée pour BBB — Solde OpenRouter insuffisant." in capsys.readouterr().out
    assert database.recent_incidents()[0]["subject"] == "BBB"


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
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    httpx = anthropic._exceptions.httpx2
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    seen = []

    def client_raising(status, error_class, message="erreur du service"):
        class Messages:
            @staticmethod
            def parse(**kwargs):
                seen.append("betas" in kwargs)
                raise error_class(message, response=httpx.Response(status, request=request), body=None)
        return type("Client", (), {"messages": Messages, "beta": type("Beta", (), {"messages": Messages})})

    cases = ((400, anthropic.BadRequestError, "Your credit balance is too low", [True]),  # sans crédit : inutile d'insister
             (400, anthropic.BadRequestError, "output_config: effort is not supported", [True, False, False]),
             (404, anthropic.NotFoundError, "modèle inconnu", [True]), (429, anthropic.RateLimitError, "quota", [True]),
             (500, anthropic.InternalServerError, "panne", [True]))
    for status, error_class, message, expected in cases:
        seen.clear()
        monkeypatch.setenv("LLM_PROVIDER", "anthropic")  # chaque panne bascule le reste de l'exécution sur OpenRouter
        monkeypatch.setattr(llm_client, "_client", lambda key, s=status, e=error_class, m=message: client_raising(s, e, m))
        queue.append(FakeResponse(answer(json.dumps({"resume": "ok", "note": status}))))
        assert llm_client.call_structured("cio", "s", "u", Avis).note == status
        # Une requête refusée (400) est réessayée avec moins d'options avant le repli, sauf si le compte est sans crédit.
        assert seen == expected
    incident = database.recent_incidents()[0]
    assert incident["subject"] == "cio" and "API Anthropic en échec" in incident["message"] and "sk-" not in incident["message"]


# --------------------------------------------------------------------------- #
# Orchestrateur de budget
# --------------------------------------------------------------------------- #
def _wallet(**overrides):
    import budget

    base = dict(anthropic_left=50.0, openrouter_left=5.0, anthropic_spent=50.0, claude_via="anthropic", reserve_usd=1.8, days_left=10)
    return budget.Wallets(**{**base, **overrides})


def test_budget_niveaux_et_couts():
    import budget

    costs = {level: budget.level_cost(level, other_family=True)["total"] for level in budget.LEVELS}
    assert costs["rapide"] < costs["standard"] < costs["approfondie"] and costs["rapide"] < 0.10 and costs["approfondie"] < 1.0
    deep = budget.level_cost("approfondie", other_family=True)
    assert deep["models"]["risk"] == budget.OTHER_FAMILY and deep["openrouter"] > 0 and deep["anthropic"] > 0
    # Sans contradicteur d'une autre famille, tout est servi par Claude.
    assert budget.level_cost("approfondie", other_family=False)["models"]["risk"] == budget.SAME_FAMILY_RISK
    # Dès que le journal contient assez d'appels réels, la mesure remplace l'estimation.
    measured = {("cio", "claude-opus-5-6"): [0.30, 0.32, 0.31]}
    assert budget.role_cost("cio", "claude-opus-5-6", "high", measured) == pytest.approx(0.31)
    assert budget.role_cost("cio", "claude-opus-5-6", "high", {("cio", "claude-opus-5-6"): [0.30]}) < 0.30  # trop peu de mesures
    assert budget.role_cost("cio", "modele-inconnu", "high") >= budget.role_cost("cio", "claude-opus-5-6", "high")  # inconnu : jamais sous-estimé


def test_budget_decision_manuelle_automatique_et_degradation():
    import budget

    plan = budget.decide("auto", manual=True, wallet=_wallet())
    assert plan["level"] == "standard" and not plan["degraded"] and plan["models"]["cio"] == "claude-opus-5-6"
    deep = budget.decide("approfondie", manual=True, wallet=_wallet())
    assert deep["level"] == "approfondie" and deep["other_family"] and deep["models"]["risk"] == budget.OTHER_FAMILY
    # Solde OpenRouter trop bas pour le contradicteur externe : niveau gardé, contradicteur remplacé, et c'est dit.
    thin = budget.decide("approfondie", manual=True, wallet=_wallet(openrouter_left=0.2))
    assert thin["level"] == "approfondie" and thin["models"]["risk"] == budget.SAME_FAMILY_RISK and "OpenRouter" in thin["reason"]
    # Crédits presque épuisés : la demande est servie au niveau qui reste finançable, et la raison est écrite.
    low = budget.decide("approfondie", manual=True, wallet=_wallet(anthropic_left=0.10, openrouter_left=None))
    assert low["level"] == "rapide" and low["degraded"] and "impossible" in low["reason"]
    assert budget.decide("standard", manual=True, wallet=_wallet(anthropic_left=0.001, openrouter_left=None))["level"] is None
    # Automatique : la réserve n'est jamais entamée, et le surplus est étalé sur les jours restants.
    assert budget.decide("standard", manual=False, wallet=_wallet(anthropic_left=1.5, reserve_usd=1.8))["level"] is None
    assert budget.decide("standard", manual=True, wallet=_wallet(anthropic_left=1.5, reserve_usd=1.8))["level"] == "standard"
    spread = budget.decide("standard", manual=False, wallet=_wallet(anthropic_left=3.0, reserve_usd=1.8, days_left=10))
    assert spread["level"] == "rapide"  # 1,20 $ de surplus sur 10 jours : 0,12 $ par jour, pas de quoi payer un standard
    # Plafond mensuel fixé par l'utilisateur : il prime.
    capped = budget.decide("standard", manual=True, wallet=_wallet(monthly_cap_left=0.01))
    assert capped["level"] is None and "plafond mensuel" in capped["reason"]
    # Seulement OpenRouter : les modèles Claude y passent aussi, avec sa règle de solde.
    only_or = budget.decide("standard", manual=True, wallet=_wallet(anthropic_left=None, claude_via="openrouter", openrouter_left=5.0))
    assert only_or["level"] == "standard"
    assert budget.decide("standard", manual=True, wallet=_wallet(anthropic_left=None, claude_via="openrouter", openrouter_left=0.3))["level"] in ("rapide", None)
    assert budget.lowest("approfondie", "rapide", "auto") == "rapide" and budget.lowest("auto") == "auto"


def test_budget_demande_libre_bornee_par_le_code(monkeypatch):
    import budget
    from agents.llm_client import LLMError

    def ask(role, system, user, schema, settings):
        assert role == "veille" and "<demande>" in user
        return schema(actifs=["nvda", "MC.PA", "rm -rf /", "<script>", "AAPL", "MSFT"], niveau="approfondie",
                      question="Faut-il **acheter** <b>NVIDIA</b> maintenant ?", raison="Décision d'achat.")

    read = budget.interpret("jveux savoir si jachete nvidia la", ask=ask)
    assert read["actifs"] == ["NVDA", "MC.PA", "AAPL"]  # format contrôlé, trois au plus
    assert read["question"] == "Faut-il acheter b NVIDIA /b maintenant ?" and read["niveau"] == "approfondie" and read["interpreted"]
    # Panne du petit modèle : la demande est gardée telle quelle, au niveau standard.
    kept = budget.interpret("Que penser de LVMH ?", ask=lambda *a: (_ for _ in ()).throw(LLMError("panne")))
    assert kept == {"actifs": [], "niveau": "standard", "question": "Que penser de LVMH ?", "raison": "demande gardée telle quelle", "interpreted": False}
    assert budget.interpret("   ")["question"] == ""
    assert len(budget.clean_question("x" * 1000)) == budget.MAX_QUESTION


def test_budget_nombre_d_analyses_possibles():
    import budget

    assert budget._count(1.0, 0.18, False) == 5 and budget._count(1.03, 0.20, True) == 2  # OpenRouter : les derniers dollars ne servent pas
    assert budget._count(0.3, 0.20, True) == 0 and budget._count(5.0, 0.0, False) == 0
