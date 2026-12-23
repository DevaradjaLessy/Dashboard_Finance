"""Client OpenRouter : forme des requêtes, lecture des réponses, erreurs, choix du fournisseur."""

from __future__ import annotations

import json

import pytest
from pydantic import BaseModel

import assistant
from agents import llm_client, openrouter_client as orc
from config import get_settings


class Avis(BaseModel):
    resume: str
    note: int


class FakeResponse:
    def __init__(self, body: dict, status: int = 200):
        self._body, self.status_code, self.reason = body, status, "erreur"

    def json(self) -> dict:
        return self._body


def answer(content=None, finish="stop", **message) -> dict:
    return {"model": "anthropic/claude-sonnet-5.6", "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            "choices": [{"finish_reason": finish, "message": {"role": "assistant", "content": content, **message}}]}


@pytest.fixture
def sent(monkeypatch):
    """Remplace l'appel réseau : chaque requête reçoit la réponse suivante de la file."""
    calls: list[dict] = []
    queue: list[FakeResponse] = []

    def post(url, json=None, headers=None, timeout=None):
        calls.append({"url": url, "payload": __import__("copy").deepcopy(json), "headers": headers})
        return queue.pop(0)

    monkeypatch.setattr(orc.requests, "post", post)
    return calls, queue


def test_identifiants_de_modeles():
    assert orc.model_id("claude-opus-5-6") == "anthropic/claude-opus-5.6"
    assert orc.model_id("claude-sonnet-5-6") == "anthropic/claude-sonnet-5.6"
    assert orc.model_id("claude-opus-5") == "anthropic/claude-opus-5"
    assert orc.model_id("anthropic/claude-haiku-5.5") == "anthropic/claude-haiku-5.5"
    assert orc.model_id("openai/gpt-6") == "openai/gpt-6"


def test_reponse_structuree(sent):
    calls, queue = sent
    queue.append(FakeResponse(answer(json.dumps({"resume": "ok", "note": 7}))))
    result = orc.structured("claude-sonnet-5-6", "medium", "sk-test", "règles", "données", Avis, "agent news")
    assert result == Avis(resume="ok", note=7)
    payload, headers = calls[0]["payload"], calls[0]["headers"]
    assert calls[0]["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert headers["Authorization"] == "Bearer sk-test"
    assert payload["model"] == "anthropic/claude-sonnet-5.6"
    assert [m["role"] for m in payload["messages"]] == ["system", "user"]
    fmt = payload["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    assert set(fmt["json_schema"]["schema"]["properties"]) == {"resume", "note"}
    assert payload["reasoning"] == {"effort": "medium", "exclude": True}
    assert payload["provider"] == {"require_parameters": True}


def test_seconde_tentative_puis_echec_si_schema_non_respecte(sent):
    calls, queue = sent
    queue += [FakeResponse(answer('{"resume": "sans note"}')), FakeResponse(answer(json.dumps({"resume": "ok", "note": 1})))]
    assert orc.structured("claude-opus-5-6", "high", "k", "s", "u", Avis, "agent cio").note == 1
    assert len(calls) == 2
    queue += [FakeResponse(answer("pas du json")), FakeResponse(answer("toujours pas"))]
    with pytest.raises(orc.OpenRouterError, match="pas de réponse exploitable"):
        orc.structured("claude-opus-5-6", "high", "k", "s", "u", Avis, "agent cio")


@pytest.mark.parametrize("status, body, expected", [
    (401, {"error": {"message": "No cookie auth credentials found", "code": 401}}, "clé OpenRouter refusée"),
    (404, {"error": {"message": "No endpoints found", "code": 404}}, "modèle inconnu"),
    (429, {"error": {"message": "Rate limited", "code": 429}}, "quota atteint"),
    (200, {"error": {"message": "Provider returned error", "code": 502}}, "erreur OpenRouter 502"),
])
def test_erreurs_lisibles(sent, status, body, expected):
    _, queue = sent
    queue.append(FakeResponse(body, status))
    with pytest.raises(orc.OpenRouterError, match=expected):
        orc.structured("claude-opus-5-6", "high", "k", "s", "u", Avis, "agent risk")


def test_solde_insuffisant_plafond_abaisse_par_paliers(sent):
    calls, queue = sent
    refused = lambda: FakeResponse({"error": {"message": "This request's maximum cost exceeds your available credits.", "code": 402}}, 402)  # noqa: E731
    queue += [refused(), refused(), FakeResponse(answer(json.dumps({"resume": "ok", "note": 2})))]
    assert orc.structured("openai/gpt-6.3-astra", "high", "k", "s", "u", Avis, "agent risk").note == 2
    assert [c["payload"]["max_tokens"] for c in calls] == [32000, 12000, 8000]
    calls.clear()
    queue += [refused() for _ in range(4)]  # même le dernier palier ne passe pas : erreur claire, sans essai de plus
    with pytest.raises(orc.BudgetError, match="crédit OpenRouter insuffisant pour openai/gpt-6.3-astra"):
        orc.structured("openai/gpt-6.3-astra", "high", "k", "s", "u", Avis, "agent risk")
    assert [c["payload"]["max_tokens"] for c in calls] == [32000, 12000, 8000, 6000]


def test_cle_absente_reponse_coupee_et_refus(sent):
    _, queue = sent
    with pytest.raises(orc.OpenRouterError, match="aucune clé OpenRouter"):
        orc.structured("claude-opus-5-6", "high", None, "s", "u", Avis, "agent risk")
    queue.append(FakeResponse(answer("", finish="length")))
    with pytest.raises(orc.OpenRouterError, match="réponse coupée"):
        orc.structured("claude-opus-5-6", "high", "k", "s", "u", Avis, "agent risk")
    queue.append(FakeResponse(answer("", finish="content_filter")))
    with pytest.raises(orc.OpenRouterError, match="décliné"):
        orc.structured("claude-opus-5-6", "high", "k", "s", "u", Avis, "agent risk")


class Tool:
    """Outil minimal, à l'image de ceux du SDK (`name`, `description`, `input_schema`, `call`)."""
    name, description = "doubler", "Double un nombre."
    input_schema = {"type": "object", "properties": {"x": {"type": "number"}}, "required": ["x"]}

    def call(self, args: dict) -> str:
        return json.dumps({"resultat": args["x"] * 2})


def test_boucle_d_outils(sent):
    calls, queue = sent
    request = {"id": "call_1", "type": "function", "function": {"name": "doubler", "arguments": '{"x": 21}'}}
    unknown = {"id": "call_2", "type": "function", "function": {"name": "inconnu", "arguments": "{}"}}
    thinking = [{"type": "reasoning.encrypted", "data": "abc"}]
    queue += [FakeResponse(answer(None, finish="tool_calls", tool_calls=[request, unknown], reasoning_details=thinking)),
              FakeResponse(answer("Le double est 42."))]
    result = orc.tool_loop("claude-opus-5-6", "medium", "k", "règles", "double 21", [Tool()], max_iterations=4)
    assert result == {"answer": "Le double est 42.", "tools": ["doubler", "inconnu"], "stop": "stop"}
    first, second = calls[0]["payload"], calls[1]["payload"]
    assert first["tools"][0] == {"type": "function", "function": {"name": "doubler", "description": "Double un nombre.",
                                                                 "parameters": Tool.input_schema}}
    replayed = second["messages"][2]
    assert replayed["tool_calls"] == [request, unknown] and replayed["reasoning_details"] == thinking  # renvoyé intact
    assert second["messages"][3] == {"role": "tool", "tool_call_id": "call_1", "content": '{"resultat": 42}'}
    assert "outil inconnu" in second["messages"][4]["content"]


def test_boucle_interrompue_au_maximum(sent):
    _, queue = sent
    call = {"id": "c", "type": "function", "function": {"name": "doubler", "arguments": '{"x": 1}'}}
    queue += [FakeResponse(answer(None, finish="tool_calls", tool_calls=[call])) for _ in range(2)]
    assert orc.tool_loop("claude-opus-5-6", "low", "k", "s", "u", [Tool()], max_iterations=2)["stop"] == "max_iterations"


def clear_keys(monkeypatch):
    for name in ("MODEL_NEWS", "MODEL_RISK", "MODEL_CIO", "MODEL_ASSISTANT","ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "LLM_PROVIDER", "ANTHROPIC_API_KEY_CIO", "OPENROUTER_API_KEY_CIO",
                 "ANTHROPIC_API_KEY_ASSISTANT", "OPENROUTER_API_KEY_ASSISTANT"):
        monkeypatch.delenv(name, raising=False)


def test_choix_du_fournisseur_et_du_modele(monkeypatch):
    clear_keys(monkeypatch)
    lineup = lambda: {r: (get_settings().model_for(r), get_settings().provider_for(r)) for r in ("news", "risk", "cio")}  # noqa: E731
    # Aucune clé : tout Claude, par l'API Anthropic (qui signalera l'absence d'identifiants).
    assert lineup() == {"news": ("claude-sonnet-5-6", "anthropic"), "risk": ("claude-opus-5-6", "anthropic"),
                        "cio": ("claude-opus-5-6", "anthropic")}
    assert not get_settings().has_llm_key()
    # Clé OpenRouter seule : trois éditeurs, tous servis par OpenRouter.
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    assert lineup() == {"news": ("google/gemini-3.8-flash", "openrouter"), "risk": ("openai/gpt-6.3-astra", "openrouter"),
                        "cio": ("claude-opus-5-6", "openrouter")}
    assert get_settings().has_llm_key("cio") and get_settings().has_llm_key("news")
    # Les deux clés : tout reste chez OpenRouter (une seule facture), sauf demande explicite.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    assert lineup()["cio"] == ("claude-opus-5-6", "openrouter") and lineup()["risk"] == ("openai/gpt-6.3-astra", "openrouter")
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    assert lineup()["cio"][1] == "anthropic" and lineup()["risk"][1] == "openrouter"  # un modèle d'un autre éditeur ne change pas
    # Clé Anthropic seule : tout Claude. Un modèle d'un autre éditeur exigerait la clé OpenRouter.
    monkeypatch.delenv("OPENROUTER_API_KEY"); monkeypatch.delenv("LLM_PROVIDER")
    assert lineup()["news"] == ("claude-sonnet-5-6", "anthropic") and get_settings().has_llm_key("news")
    monkeypatch.setenv("MODEL_RISK", "openai/gpt-6.3-astra")
    assert lineup()["risk"][1] == "openrouter" and not get_settings().has_llm_key("risk")


def test_agents_et_assistant_passent_par_openrouter(monkeypatch, sent):
    calls, queue = sent
    clear_keys(monkeypatch)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    queue.append(FakeResponse(answer(json.dumps({"resume": "ok", "note": 3}))))
    assert llm_client.call_structured("cio", "s", "u", Avis).note == 3
    assert calls[0]["payload"]["model"] == "anthropic/claude-opus-5.6" and calls[0]["payload"]["reasoning"]["effort"] == "high"
    queue.append(FakeResponse(answer(json.dumps({"resume": "ok", "note": 4}))))
    assert llm_client.call_structured("risk", "s", "u", Avis).note == 4
    assert calls[-1]["payload"]["model"] == "openai/gpt-6.3-astra"

    queue.append(FakeResponse({"error": {"message": "x", "code": 401}}, 401))
    with pytest.raises(llm_client.LLMError, match="clé OpenRouter refusée"):
        llm_client.call_structured("news", "s", "u", Avis)

    queue.append(FakeResponse(answer("Voici la réponse.")))
    reply = assistant.ask("Bonjour ?")
    assert reply == {"answer": "Voici la réponse.", "tools": []}
    assert {t["function"]["name"] for t in calls[-1]["payload"]["tools"]} >= {"analyser_actif", "consulter_portefeuille"}


def test_cle_anthropic_refusee_repli_sur_openrouter(monkeypatch, sent):
    """Si l'API Anthropic refuse la clé, le même modèle Claude est servi par OpenRouter."""
    import anthropic

    calls, queue = sent
    clear_keys(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-refusee")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    httpx = anthropic._exceptions.httpx2
    refusal = anthropic.AuthenticationError(
        "invalid x-api-key", response=httpx.Response(401, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")), body=None)

    class Refusing:
        class messages:
            @staticmethod
            def parse(**kwargs):
                raise refusal
        beta = type("Beta", (), {"messages": messages})

    monkeypatch.setattr(llm_client, "_client", lambda key: Refusing)
    queue.append(FakeResponse(answer(json.dumps({"resume": "ok", "note": 5}))))
    assert get_settings().provider_for("cio") == "anthropic"
    assert llm_client.call_structured("cio", "s", "u", Avis).note == 5
    assert calls[-1]["payload"]["model"] == "anthropic/claude-opus-5.6"
    # Après une panne, le reste de l'exécution passe directement par OpenRouter.
    assert get_settings().provider_for("cio") == "openrouter"
    # Sans clé OpenRouter, l'erreur reste claire.
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(llm_client.LLMError, match="clé API refusée"):
        llm_client.call_structured("cio", "s", "u", Avis)
