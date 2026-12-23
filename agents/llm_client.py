"""Appel commun aux modèles Claude pour les trois agents LLM.

Deux services possibles, choisis par `Settings.provider_for` : l'API Anthropic
directe, ou OpenRouter (agents/openrouter_client.py) quand seule une clé OpenRouter
est fournie.

Un seul point d'entrée, `call_structured` : il envoie une consigne et récupère une
réponse VALIDÉE contre un schéma Pydantic (sorties structurées). Les agents ne
manipulent donc jamais de texte libre à analyser à la main.

Chaque rôle (news, risk, cio) a son modèle, son niveau d'effort et, en option,
sa propre clé API : voir config.py.
"""

from __future__ import annotations

import logging
import os
import re
from functools import lru_cache
from typing import TypeVar

import anthropic
import pydantic
from pydantic import BaseModel

from config import Settings, get_settings

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

MAX_TOKENS = 16000

# Repli automatique côté serveur : si le modèle demandé décline une requête pour
# une raison de politique d'usage, l'API la rejoue sur un modèle de repli dans le
# même appel. Uniquement sur les modèles qui le prennent en charge.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
FALLBACK_CAPABLE = {
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-opus-5-6",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-6",
    "claude-sonnet-5-5",
}


class LLMError(RuntimeError):
    """Échec d'un appel LLM, avec un message lisible par l'utilisateur."""


@lru_cache(maxsize=8)
def _client(api_key: str | None) -> anthropic.Anthropic:
    """Un client par clé. Sans clé explicite, le SDK lit ANTHROPIC_API_KEY ou le
    profil créé par `ant auth login`."""
    return anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()


def _use_fallbacks(settings: Settings, model: str) -> bool:
    mode = settings.llm_fallbacks.lower()
    if mode == "off":
        return False
    return mode == "on" or model in FALLBACK_CAPABLE


def call_structured(
    role: str,
    system: str,
    user: str,
    schema: type[T],
    settings: Settings | None = None,
) -> T:
    """Envoie une consigne au modèle du rôle et renvoie un objet `schema` validé.

    Args:
        role: "news", "risk" ou "cio" (choisit modèle, effort et clé).
        system: rôle et règles de l'agent.
        user: données à analyser.
        schema: modèle Pydantic décrivant la réponse attendue.

    Raises:
        LLMError: identifiants absents, quota, refus du modèle, réponse inexploitable.
    """
    settings = settings or get_settings()
    model = settings.model_for(role)
    if settings.provider_for(role) == "openrouter":
        from agents import openrouter_client

        try:
            return openrouter_client.structured(
                model, settings.effort_for(role), settings.openrouter_key_for(role), system, user, schema,
                who=f"agent {role}", role=role,
            )
        except openrouter_client.OpenRouterError as exc:
            raise LLMError(str(exc)) from exc
    request = {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "system": system,
        "messages": [{"role": "user", "content": user}],
        "output_format": schema,
        "output_config": {"effort": settings.effort_for(role)},
    }

    def served_by_openrouter(reason: str, exc: Exception) -> T:
        """L'API Anthropic a échoué : sert le même modèle par OpenRouter si une clé existe, sinon explique."""
        import database

        if not settings.openrouter_key_for(role):
            raise LLMError(reason) from exc
        from agents import openrouter_client

        detail = re.sub(r"sk-[A-Za-z0-9_-]+", "[clé]", f"{type(exc).__name__} : {exc}")[:300]
        log.warning("agent %s : API Anthropic en échec (%s), repli sur OpenRouter", role, detail)
        database.record_incident(role, f"API Anthropic en échec, modèle servi par OpenRouter à la place — {detail}", settings.db_path)
        # Inutile de réessayer l'API Anthropic à chaque agent de cette exécution. Le repli est marqué comme
        # automatique : il ne passe pas pour un choix de l'utilisateur, et le prochain contrôle retestera.
        os.environ["LLM_PROVIDER"], os.environ["LLM_PROVIDER_AUTO"] = "openrouter", "1"
        try:
            return openrouter_client.structured(
                model, settings.effort_for(role), settings.openrouter_key_for(role), system, user, schema,
                who=f"agent {role}", role=role,
            )
        except openrouter_client.OpenRouterError as fallback_error:
            raise LLMError(f"{reason} Repli sur OpenRouter impossible : {fallback_error}") from fallback_error

    use_beta = _use_fallbacks(settings, model)
    last_problem = "réponse vide"
    for attempt in (1, 2):  # une seconde tentative si la sortie ne respecte pas le schéma
        try:
            client = _client(settings.api_key_for(role))
            try:
                if use_beta:
                    response = client.beta.messages.parse(betas=[FALLBACK_BETA], fallbacks="default", **request)
                else:
                    response = client.messages.parse(**request)
            except anthropic.BadRequestError as first_refusal:
                if "credit balance" in str(first_refusal).lower() or (not use_beta and "output_config" not in request):
                    raise
                # Une option peut être refusée pour ce compte ou ce modèle : on réessaie sans le repli
                # côté serveur, puis sans le réglage d'effort.
                log.warning("agent %s : requête refusée, nouvel essai avec moins d'options", role)
                use_beta = False
                try:
                    response = client.messages.parse(**request)
                except anthropic.BadRequestError:
                    request.pop("output_config", None)
                    response = client.messages.parse(**request)
        except (pydantic.ValidationError, ValueError) as exc:
            # JSON tronqué ou invalide : le SDK le signale à la lecture de la réponse, sans rendre le
            # décompte des jetons. L'appel a pourtant été facturé : il est inscrit au journal avec une
            # estimation prudente (entrée d'après la longueur du texte, sortie au plafond), pour que la
            # dépense ne passe jamais inaperçue.
            last_problem = f"sortie non conforme au schéma ({type(exc).__name__})"
            log.warning("agent %s, tentative %d : %s", role, attempt, last_problem)
            import usage_log

            usage_log.record("anthropic", model, role, (len(system) + len(user)) // 3, MAX_TOKENS)
            continue
        except anthropic.AuthenticationError as exc:
            return served_by_openrouter(
                f"agent {role} : clé API refusée. Vérifiez ANTHROPIC_API_KEY (ou ANTHROPIC_API_KEY_{role.upper()}).", exc)
        except anthropic.PermissionDeniedError as exc:
            return served_by_openrouter(f"agent {role} : cette clé n'a pas accès au modèle {model}.", exc)
        except anthropic.NotFoundError as exc:
            return served_by_openrouter(f"agent {role} : modèle inconnu « {model} ».", exc)
        except anthropic.RateLimitError as exc:
            return served_by_openrouter(f"agent {role} : quota atteint, réessayez plus tard.", exc)
        except anthropic.APIStatusError as exc:
            return served_by_openrouter(f"agent {role} : erreur API {exc.status_code} — {exc.message}", exc)
        except anthropic.APIConnectionError as exc:
            return served_by_openrouter(f"agent {role} : connexion à l'API impossible.", exc)
        except anthropic.AnthropicError as exc:
            return served_by_openrouter(f"agent {role} : {exc}", exc)
        except TypeError as exc:
            # Le SDK signale ainsi l'absence totale d'identifiants.
            if "authentication" not in str(exc).lower():
                raise
            return served_by_openrouter(
                f"agent {role} : aucune clé de modèle. Renseignez ANTHROPIC_API_KEY ou "
                "OPENROUTER_API_KEY (fichier .env en local, secret du dépôt sur GitHub).", exc)

        import usage_log

        usage_log.record("anthropic", response.model or model, role, response.usage.input_tokens, response.usage.output_tokens)
        if response.stop_reason == "end_turn" and response.parsed_output is not None:
            usage = response.usage
            log.info(
                "agent %s (%s) : %s jetons en entrée, %s en sortie",
                role, response.model, usage.input_tokens, usage.output_tokens,
            )
            return response.parsed_output

        last_problem = f"arrêt « {response.stop_reason} »"
        if response.stop_reason == "refusal":
            raise LLMError(f"agent {role} : le modèle a décliné la demande.")
        if response.stop_reason == "max_tokens":
            raise LLMError(f"agent {role} : réponse coupée (limite de longueur atteinte).")
        log.warning("agent %s, tentative %d : %s", role, attempt, last_problem)

    raise LLMError(f"agent {role} : pas de réponse exploitable ({last_problem}).")
