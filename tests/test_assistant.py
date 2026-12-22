"""Tests de l'assistant : boucle d'outils avec un modèle simulé, et outils sur données locales (aucun réseau)."""

from __future__ import annotations

import json

import anthropic
import httpx2
import pytest
from anthropic import DefaultHttpxClient

import assistant
import portfolio as pf
from agents import llm_client
from agents.llm_client import LLMError
from config import get_settings


def fake_api(monkeypatch, responses: list[dict]) -> list[dict]:
    """Remplace l'API par un serveur simulé qui rejoue `responses` ; renvoie les requêtes reçues."""
    seen: list[dict] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        seen.append(body)
        reply = responses[min(len(seen), len(responses)) - 1]
        return httpx2.Response(200, json={
            "id": f"msg_{len(seen)}", "type": "message", "role": "assistant", "model": body["model"],
            "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 10}, **reply,
        })

    client = anthropic.Anthropic(
        api_key="cle-de-test", http_client=DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    )
    monkeypatch.setattr(assistant, "_client", lambda key: client)
    return seen


TOOL_CALL = {
    "stop_reason": "tool_use",
    "content": [{"type": "tool_use", "id": "toolu_1", "name": "projeter_epargne",
                 "input": {"versement_initial": 1000, "versement_mensuel": 0, "annees": 10, "rendement_annuel_pct": 7}}],
}
FINAL = {"stop_reason": "end_turn", "content": [{"type": "text", "text": "À 7 % par an (hypothèse), 1 000 deviennent 1 967."}]}


def test_boucle_d_outils(monkeypatch):
    seen = fake_api(monkeypatch, [TOOL_CALL, FINAL])
    result = assistant.ask("Combien valent 1 000 dans dix ans à 7 % ?", settings=get_settings())
    assert result == {"answer": "À 7 % par an (hypothèse), 1 000 deviennent 1 967.", "tools": ["projeter_epargne"]}
    assert len(seen) == 2

    first, second = seen
    assert first["model"] == get_settings().model_for("assistant")
    assert {t["name"] for t in first["tools"]} == {t.name for t in assistant.TOOLS}
    assert "ne connais aucun cours" in first["system"] and first["output_config"]["effort"] == "medium"
    # Le résultat de l'outil, calculé localement, est renvoyé au modèle.
    tool_result = second["messages"][-1]["content"][0]
    assert tool_result["type"] == "tool_result" and tool_result["tool_use_id"] == "toolu_1"
    payload = json.loads(tool_result["content"] if isinstance(tool_result["content"], str) else tool_result["content"][0]["text"])
    assert payload["annees"][-1]["capital"] == pytest.approx(1000 * 1.07**10, abs=0.01)
    assert "hypothèse" in payload["source"]


def test_rappel_de_la_conversation(monkeypatch):
    seen = fake_api(monkeypatch, [FINAL])
    history = [(f"question {i}", f"réponse {i}") for i in range(5)]
    assistant.ask("Et sur vingt ans ?", history, get_settings())
    content = seen[0]["messages"][0]["content"]
    assert len(seen[0]["messages"]) == 1  # un seul message : aucun historique de modèle à rejouer
    assert "question 4" in content and "question 2" in content and "question 1" not in content
    assert content.rstrip().endswith("Nouvelle question : Et sur vingt ans ?")


def test_arrets_anormaux(monkeypatch):
    fake_api(monkeypatch, [{"stop_reason": "refusal", "content": []}])
    with pytest.raises(LLMError, match="décliné"):
        assistant.ask("question", settings=get_settings())
    fake_api(monkeypatch, [{"stop_reason": "max_tokens", "content": [{"type": "text", "text": "Début de réponse"}]}])
    assert "coupée" in assistant.ask("question", settings=get_settings())["answer"]
    fake_api(monkeypatch, [{"stop_reason": "end_turn", "content": []}])
    with pytest.raises(LLMError, match="vide"):
        assistant.ask("question", settings=get_settings())


def test_sans_identifiants(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    llm_client._client.cache_clear()
    try:
        with pytest.raises(LLMError):
            assistant.ask("question", settings=get_settings())
    finally:
        llm_client._client.cache_clear()


def test_outils_sur_donnees_locales(monkeypatch, tmp_path):
    monkeypatch.setenv("PORTFOLIO_DB_PATH", str(tmp_path / "p.db"))
    assert "vide" in json.loads(assistant.consulter_portefeuille.call({}))["portefeuille"]
    assert "vide" in json.loads(assistant.simuler_choc_de_marche.call({"baisse_pct": 20}))["portefeuille"]

    from tests.test_portfolio import DATES, market, random_walk, tx

    a = random_walk(1)
    m = market(AAA=a, DDD=random_walk(2), **{"IWDA.AS": a})
    journal = [tx(0, "AAA", "ACHAT", 10, a[0]), tx(0, "DDD", "ACHAT", 10, 100)]
    monkeypatch.setattr(pf, "load", lambda settings=None, db_path=None: (journal, m, {}))

    summary = json.loads(assistant.consulter_portefeuille.call({}))
    assert {p["ticker"] for p in summary["synthese"]["positions"]} == {"AAA", "DDD"}
    assert summary["risque"]["available"] and "source" in summary

    shock = json.loads(assistant.simuler_choc_de_marche.call({"baisse_pct": 20}))
    # Une seule définition de la sensibilité au marché : celle de la page « Risque ».
    report = __import__("portfolio_risk").assess(pf.summarize(journal, m, {}), m, get_settings())
    assert shock["beta_du_portefeuille"] == report.beta
    assert shock["perte_estimee_pct"] == pytest.approx(report.beta * -20, abs=0.06)
    assert shock["perte_estimee"] == pytest.approx(shock["valeur_du_portefeuille"] * shock["perte_estimee_pct"] / 100, abs=0.5)
    assert shock["perte_estimee"] < 0 and "limite" in shock and shock["autres_scenarios"]


def test_outil_en_panne_renvoie_une_erreur_lisible(monkeypatch):
    import simulator

    monkeypatch.setattr(simulator, "project", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("panne")))
    payload = json.loads(assistant.projeter_epargne.call(
        {"versement_initial": 1, "versement_mensuel": 0, "annees": 1, "rendement_annuel_pct": 1}))
    assert "indisponible" in payload["erreur"]
