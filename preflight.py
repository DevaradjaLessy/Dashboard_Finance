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
# OpenRouter refuse une requête dont le coût MAXIMAL dépasse une fraction du solde. Constaté le
# 2026-12-23 : refus avec un solde de 2,9 fois ce coût, accord avec 4,4 fois. On exige 3,5 fois le
# coût maximal de la requête la plus chère, à son plafond de réponse le plus bas.
BALANCE_MULTIPLE = 3.5
RESERVE_USD = 0.50  # marge utilisée quand les tarifs du catalogue sont illisibles
INPUT_TOKENS = {"news": 5000, "risk": 6000, "cio": 16000}  # taille prudente de la requête de chaque agent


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


def openrouter_catalogue(timeout: int = 20) -> dict[str, tuple[float, float]] | None:
    """Catalogue public d'OpenRouter : identifiant -> (prix d'un jeton lu, prix d'un jeton écrit), en dollars.
    None si la liste est illisible."""
    try:
        response = requests.get("https://openrouter.ai/api/v1/models", timeout=timeout)
        if response.status_code != 200:
            return None
        return {m["id"]: (float(m.get("pricing", {}).get("prompt") or 0), float(m.get("pricing", {}).get("completion") or 0))
                for m in response.json().get("data", [])}
    except (requests.RequestException, ValueError, TypeError):
        return None


def required_balance(served: dict[str, tuple[str, str]], catalogue: dict[str, tuple[float, float]] | None,
                     n_assets: int) -> float:
    """Solde nécessaire pour que chaque requête soit acceptée au moment où elle part.

    Les agents s'enchaînent (actualités, avocat du diable, décision). Pour chacun, le solde
    restant doit valoir BALANCE_MULTIPLE fois le coût maximal de sa requête, à son plafond de
    réponse le plus bas. Le besoin est le plus exigeant de ces moments, pour le dernier actif.
    """
    from agents.openrouter_client import REDUCED_CEILINGS, model_id

    roles = [r for r in ROLES if served[r][1] == "openrouter"]
    per_asset = sum(ROLE_COST_USD[r] for r in roles)
    if not catalogue or any(model_id(served[r][0]) not in catalogue for r in roles):
        return n_assets * per_asset + RESERVE_USD
    need, spent = 0.0, (n_assets - 1) * per_asset
    for role in roles:
        price_in, price_out = catalogue[model_id(served[role][0])]
        worst = INPUT_TOKENS[role] * price_in + REDUCED_CEILINGS[-1] * price_out
        need = max(need, spent + BALANCE_MULTIPLE * worst)
        spent += ROLE_COST_USD[role]
    return need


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
            catalogue = openrouter_catalogue()
            models = [served[r][0] for r in via_openrouter]
            if catalogue is not None:
                missing = [m for m in models if model_id(m) not in catalogue]
                if missing:
                    blocking.append("Modèle(s) absent(s) du catalogue OpenRouter : " + ", ".join(missing) + ".")
            account = usage_log.openrouter_account(openrouter_key)
            if account and account.get("error"):
                blocking.append("Clé OpenRouter refusée.")
            elif account and isinstance(account.get("balance"), (int, float)) and not blocking:
                needed = required_balance(served, catalogue, n_assets)
                if account["balance"] < needed:
                    blocking.append(
                        f"Solde OpenRouter insuffisant : {account['balance']:.2f} $ pour environ {needed:.2f} $ nécessaires "
                        f"({n_assets} actif(s) ; OpenRouter exige une marge de plusieurs fois le coût d'une requête). "
                        "Rechargez le compte, ou choisissez un modèle moins cher pour l'avocat du diable (MODEL_RISK)."
                    )
                else:
                    notes.append(f"Solde OpenRouter : {account['balance']:.2f} $ (besoin estimé : {needed:.2f} $).")
            elif not blocking:
                notes.append("Solde OpenRouter illisible : l'analyse part sans cette vérification.")
    return {"ok": not blocking, "notes": notes, "blocking": blocking, "served_by": served}
