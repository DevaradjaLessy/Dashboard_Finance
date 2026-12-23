"""Contrôle avant paiement : vérifie, sans rien dépenser, qu'une analyse avancée peut aller au bout.

Une analyse enchaîne trois modèles payants. Si le dernier échoue, les deux premiers ont été
payés pour rien. Avant de commencer, ce module vérifie donc ce qui peut l'être gratuitement :

- la clé Anthropic est-elle acceptée (liste des modèles, appel gratuit) ? Sinon, et si une clé
  OpenRouter existe, tout Claude passe par OpenRouter pour cette exécution ;
- la clé OpenRouter est-elle acceptée, les modèles demandés existent-ils dans son catalogue,
  le solde couvre-t-il le coût estimé ?

Ce contrôle ne garantit pas tout (un compte Anthropic sans crédit n'est détectable qu'à l'appel) ;
le repli automatique et la réutilisation des étapes déjà payées couvrent le reste.
"""

from __future__ import annotations

import logging
import os

import requests

import usage_log
from config import Settings, get_settings

log = logging.getLogger(__name__)

ROLES = ("news", "risk", "cio")
# Coût mesuré d'un appel par rôle, en dollars, quand il passe par OpenRouter (2026-12-23).
ROLE_COST_USD = {"news": 0.01, "risk": 0.25, "cio": 0.15}
# OpenRouter refuse une requête dont le coût MAXIMAL dépasse le solde : marge pour le plafond réduit.
RESERVE_USD = 0.50


def anthropic_problem(settings: Settings) -> str | None:
    """None si la clé Anthropic est acceptée, sinon la raison (appel gratuit à la liste des modèles)."""
    import anthropic

    from agents.llm_client import _client

    try:
        _client(settings.api_key_for("cio")).models.list(limit=1)
        return None
    except anthropic.AuthenticationError:
        return "clé refusée par Anthropic (invalide, révoquée ou d'un autre type qu'une clé d'API)"
    except anthropic.PermissionDeniedError as exc:
        return f"accès refusé par Anthropic ({str(exc)[:120]})"
    except Exception as exc:  # réseau, clé absente, service indisponible…
        return f"API Anthropic injoignable ({type(exc).__name__})"


def openrouter_catalogue(timeout: int = 20) -> set[str] | None:
    """Identifiants des modèles proposés par OpenRouter (liste publique), ou None si elle est illisible."""
    try:
        response = requests.get("https://openrouter.ai/api/v1/models", timeout=timeout)
        return {m["id"] for m in response.json().get("data", [])} if response.status_code == 200 else None
    except (requests.RequestException, ValueError):
        return None


def check(n_assets: int, settings: Settings | None = None) -> dict:
    """Décide si l'analyse peut partir.

    Returns:
        {"ok": bool, "notes": [phrases à afficher], "blocking": [raisons d'arrêt],
         "served_by": {rôle: (modèle, service)}}. Quand la clé Anthropic est inutilisable et
        qu'une clé OpenRouter existe, LLM_PROVIDER est réglé sur "openrouter" pour cette exécution.
    """
    from agents.openrouter_client import model_id

    settings = settings or get_settings()
    notes: list[str] = []
    blocking: list[str] = []
    openrouter_key = settings.openrouter_key_for("cio")

    if any(settings.provider_for(role) == "anthropic" for role in ROLES):
        problem = anthropic_problem(settings)
        if problem and openrouter_key:
            os.environ["LLM_PROVIDER"] = "openrouter"
            notes.append(f"Clé Anthropic inutilisable ({problem}) : les modèles Claude passent par OpenRouter pour cette exécution.")
        elif problem:
            blocking.append(f"Clé Anthropic inutilisable ({problem}) et aucune clé OpenRouter pour prendre le relais.")

    served = {role: (settings.model_for(role), settings.provider_for(role)) for role in ROLES}
    via_openrouter = [role for role in ROLES if served[role][1] == "openrouter"]
    if via_openrouter and not blocking:
        if not openrouter_key:
            blocking.append("Aucune clé OpenRouter, alors que des modèles sont servis par OpenRouter : "
                            + ", ".join(served[r][0] for r in via_openrouter) + ".")
        else:
            account = usage_log.openrouter_account(openrouter_key)
            if account and account.get("error"):
                blocking.append("Clé OpenRouter refusée.")
            elif account and isinstance(account.get("balance"), (int, float)):
                needed = n_assets * sum(ROLE_COST_USD[r] for r in via_openrouter) + RESERVE_USD
                if account["balance"] < needed:
                    blocking.append(
                        f"Solde OpenRouter insuffisant : {account['balance']:.2f} $ pour environ {needed:.2f} $ nécessaires "
                        f"({n_assets} actif(s), marge comprise). Rechargez le compte ou analysez moins d'actifs."
                    )
                else:
                    notes.append(f"Solde OpenRouter : {account['balance']:.2f} $ (besoin estimé : {needed:.2f} $).")
            else:
                notes.append("Solde OpenRouter illisible : l'analyse part sans cette vérification.")
            catalogue = openrouter_catalogue()
            if catalogue is not None:
                missing = [served[r][0] for r in via_openrouter if model_id(served[r][0]) not in catalogue]
                if missing:
                    blocking.append("Modèle(s) absent(s) du catalogue OpenRouter : " + ", ".join(missing) + ".")
    return {"ok": not blocking, "notes": notes, "blocking": blocking, "served_by": served}
