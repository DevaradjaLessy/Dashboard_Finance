"""Appels aux modèles Claude par l'intermédiaire d'OpenRouter.

OpenRouter revend l'accès aux modèles de nombreux éditeurs derrière une seule clé et
une interface compatible OpenAI (`/api/v1/chat/completions`). Ce module offre les deux
mêmes services que le client Anthropic direct :

- `structured` : une réponse validée contre un schéma Pydantic (agents actualités,
  risque, décision) ;
- `tool_loop`  : une conversation où le modèle appelle des fonctions locales
  (assistant).

Écarts assumés par rapport à l'API Anthropic directe : pas de repli automatique entre
modèles, et un respect du schéma qui dépend du fournisseur retenu par OpenRouter — d'où
la validation Pydantic systématique et une seconde tentative en cas d'écart.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Callable, TypeVar

import anthropic
import pydantic
import requests
from pydantic import BaseModel

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

API_URL = "https://openrouter.ai/api/v1/chat/completions"
TIMEOUT_SECONDS = 600
# La réflexion du modèle est prélevée sur ce budget (jusqu'à 80 % en effort « high ») :
# il doit rester assez de place pour la réponse elle-même.
MAX_TOKENS = 32000
# OpenRouter refuse une requête dont le coût MAXIMAL (plafond de réponse compris) dépasse une
# fraction du solde : constaté le 2026-12-23, il faut un solde de trois à quatre fois ce coût.
# Un refus ne coûte rien : on redescend donc le plafond par paliers. En dessous du dernier,
# la réponse d'un agent (3 000 à 4 500 jetons, réflexion comprise) risquerait d'être coupée.
REDUCED_CEILINGS = (12000, 8000, 6000)
REDUCED_MAX_TOKENS = REDUCED_CEILINGS[0]
TITLE = "Copilote d'investissement"


class OpenRouterError(RuntimeError):
    """Échec d'un appel, avec un message lisible par l'utilisateur."""


class BudgetError(OpenRouterError):
    """Le coût maximal de la requête dépasse le crédit restant du compte."""


def model_id(model: str) -> str:
    """Identifiant du modèle chez OpenRouter.

    « claude-opus-5-6 » devient « anthropic/claude-opus-5.6 ». Un identifiant qui
    contient déjà un éditeur (« anthropic/… », « openai/… ») est gardé tel quel.
    """
    if "/" in model:
        return model
    match = re.fullmatch(r"(claude-[a-z]+)-(\d+)(?:-(\d{1,2}))?", model)
    if not match:
        return f"anthropic/{model}"
    name, major, minor = match.groups()
    return f"anthropic/{name}-{major}" + (f".{minor}" if minor else "")


def _post(payload: dict, api_key: str | None, who: str, role: str = "") -> dict:
    """Envoie la requête et renvoie le premier choix de la réponse."""
    if not api_key:
        raise OpenRouterError(
            f"{who} : aucune clé OpenRouter. Renseignez OPENROUTER_API_KEY (fichier .env en local, "
            "secret du dépôt sur GitHub)."
        )
    try:
        response = requests.post(
            API_URL, json=payload, timeout=TIMEOUT_SECONDS,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "X-Title": TITLE},
        )
    except requests.RequestException as exc:
        raise OpenRouterError(f"{who} : connexion à OpenRouter impossible ({type(exc).__name__}).") from exc
    try:
        body = response.json()
    except ValueError:
        body = {}
    # Une erreur peut arriver avec un statut 200 quand elle survient en cours de réponse.
    error = body.get("error") if isinstance(body, dict) else None
    if response.status_code >= 400 or error:
        code = (error or {}).get("code") or response.status_code
        detail = str((error or {}).get("message") or response.reason or "erreur inconnue")[:300]
        model = payload.get("model")
        messages = {
            401: f"{who} : clé OpenRouter refusée. Vérifiez OPENROUTER_API_KEY.",
            403: f"{who} : accès refusé au modèle {model} ({detail}).",
            404: f"{who} : modèle inconnu chez OpenRouter « {model} » ({detail}).",
            429: f"{who} : quota atteint, réessayez plus tard.",
        }
        if code == 402:
            raise BudgetError(
                f"{who} : crédit OpenRouter insuffisant pour {model} (le coût maximal de la requête dépasse le "
                "solde). Rechargez le compte sur openrouter.ai, ou choisissez un modèle moins cher pour ce rôle."
            )
        raise OpenRouterError(messages.get(code, f"{who} : erreur OpenRouter {code} — {detail}"))
    choices = body.get("choices") or []
    if not choices:
        raise OpenRouterError(f"{who} : réponse vide d'OpenRouter.")
    usage = body.get("usage") or {}
    cost = f", coût {usage['cost']:.4f} $" if isinstance(usage.get("cost"), (int, float)) else ""
    log.info("%s (%s) : %s jetons en entrée, %s en sortie%s", who, body.get("model"),
             usage.get("prompt_tokens"), usage.get("completion_tokens"), cost)
    import usage_log

    usage_log.record("openrouter", str(body.get("model") or payload.get("model")), role or who,
                     usage.get("prompt_tokens"), usage.get("completion_tokens"),
                     usage["cost"] if isinstance(usage.get("cost"), (int, float)) else None)
    return choices[0]


def _post_within_budget(payload: dict, api_key: str | None, who: str, role: str = "") -> dict:
    """Comme `_post`, en abaissant le plafond de réponse par paliers tant que le solde ne le couvre pas."""
    ceilings = [payload.get("max_tokens", MAX_TOKENS)] + [c for c in REDUCED_CEILINGS if c < payload.get("max_tokens", MAX_TOKENS)]
    for position, ceiling in enumerate(ceilings):
        payload["max_tokens"] = ceiling
        try:
            return _post(payload, api_key, who, role)
        except BudgetError:
            if position == len(ceilings) - 1:
                raise
            log.warning("%s : solde OpenRouter trop bas pour un plafond de %d jetons, nouvel essai à %d",
                        who, ceiling, ceilings[position + 1])
    raise AssertionError("inatteignable")


def structured(model: str, effort: str, api_key: str | None, system: str, user: str, schema: type[T], who: str,
               role: str = "") -> T:
    """Réponse du modèle validée contre `schema`.

    Raises:
        OpenRouterError: clé absente ou refusée, quota, refus du modèle, réponse inexploitable.
    """
    payload = {
        "model": model_id(model),
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "response_format": {
            "type": "json_schema",
            # Même conversion du schéma que pour l'API Anthropic : contraintes non prises en charge retirées.
            "json_schema": {"name": schema.__name__, "strict": True, "schema": anthropic.transform_schema(schema)},
        },
        "reasoning": {"effort": effort, "exclude": True},
        # N'utiliser que des fournisseurs qui respectent le schéma demandé.
        "provider": {"require_parameters": True},
    }
    problem = "réponse vide"
    for attempt in (1, 2):  # seconde tentative si la sortie ne respecte pas le schéma
        choice = _post_within_budget(payload, api_key, who, role)
        reason = choice.get("finish_reason")
        content = (choice.get("message") or {}).get("content")
        if reason == "content_filter" or (choice.get("message") or {}).get("refusal"):
            raise OpenRouterError(f"{who} : le modèle a décliné la demande.")
        if reason == "length":
            raise OpenRouterError(f"{who} : réponse coupée (limite de longueur atteinte).")
        try:
            return schema.model_validate_json(content or "")
        except pydantic.ValidationError as exc:
            problem = f"sortie non conforme au schéma ({exc.error_count()} écart(s))"
            log.warning("%s, tentative %d : %s", who, attempt, problem)
    raise OpenRouterError(f"{who} : pas de réponse exploitable ({problem}).")


def tool_loop(model: str, effort: str, api_key: str | None, system: str, user: str, tools: list,
              max_iterations: int, who: str = "assistant", role: str = "assistant") -> dict:
    """Conversation où le modèle peut appeler des fonctions locales.

    Args:
        tools: outils du SDK Anthropic (`@beta_tool`) : ils fournissent nom, description,
            schéma d'entrée et la fonction à exécuter.

    Returns:
        {"answer": texte final, "tools": noms des outils appelés, "stop": raison d'arrêt}.
    """
    registry: dict[str, Callable] = {tool.name: tool.call for tool in tools}
    payload = {
        "model": model_id(model),
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "tools": [
            {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.input_schema}}
            for t in tools
        ],
        "reasoning": {"effort": effort},
    }
    used: list[str] = []
    for _ in range(max_iterations):
        choice = _post_within_budget(payload, api_key, who, role)
        message = choice.get("message") or {}
        calls = message.get("tool_calls") or []
        if not calls:
            return {"answer": (message.get("content") or "").strip(), "tools": used, "stop": choice.get("finish_reason")}
        # Le message du modèle est renvoyé tel quel : ses blocs de réflexion doivent rester
        # intacts pour qu'il reprenne son raisonnement après le résultat des outils.
        payload["messages"].append(message)
        for call in calls:
            function = call.get("function") or {}
            name = function.get("name", "")
            used.append(name)
            try:
                arguments = json.loads(function.get("arguments") or "{}")
                result = registry[name](arguments)
            except KeyError:
                result = json.dumps({"erreur": f"outil inconnu : {name}"}, ensure_ascii=False)
            except Exception as exc:  # argument illisible ou outil en échec : le modèle en est informé
                result = json.dumps({"erreur": f"{type(exc).__name__} : {exc}"[:300]}, ensure_ascii=False)
            payload["messages"].append({"role": "tool", "tool_call_id": call.get("id"), "content": str(result)})
    return {"answer": "", "tools": used, "stop": "max_iterations"}
