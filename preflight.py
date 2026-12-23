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
PROBE_MODEL = "claude-haiku-5-5"  # modèle le moins cher, pour la requête d'un jeton qui vérifie le crédit
INPUT_TOKENS = {"news": 5000, "risk": 6000, "cio": 16000}  # taille prudente de la requête de chaque agent


_anthropic_cache: dict[str, str | None] = {}  # résultat du contrôle Anthropic, par clé, pour l'exécution en cours
NO_CREDIT = "compte Anthropic sans crédit"


def anthropic_problem(settings: Settings) -> str | None:
    """None si le compte Anthropic peut réellement servir une requête, sinon la raison.

    Deux vérifications : la liste des modèles (gratuite, valide la clé), puis une requête
    d'un seul jeton au modèle le moins cher (quelques millièmes de centime), seule façon de
    savoir si le compte a du crédit. Le résultat est gardé pour l'exécution en cours.
    """
    import anthropic

    from agents.llm_client import _client

    key = settings.api_key_for("cio") or os.environ.get("ANTHROPIC_API_KEY", "")
    if key in _anthropic_cache:
        return _anthropic_cache[key]
    try:
        client = _client(settings.api_key_for("cio"))
        client.models.list(limit=1)
        probe = client.messages.create(model=PROBE_MODEL, max_tokens=1, messages=[{"role": "user", "content": "ok"}])
        usage_log.record("anthropic", PROBE_MODEL, "contrôle", probe.usage.input_tokens, probe.usage.output_tokens,
                         db_path=settings.db_path)
        problem = None
    except anthropic.AuthenticationError:
        problem = "clé refusée par Anthropic (invalide, révoquée ou d'un autre type qu'une clé d'API)"
    except anthropic.BadRequestError as exc:
        problem = NO_CREDIT if "credit balance" in str(exc).lower() else f"requête refusée par Anthropic ({str(exc)[:120]})"
    except anthropic.PermissionDeniedError as exc:
        problem = f"accès refusé par Anthropic ({str(exc)[:120]})"
    except Exception as exc:  # réseau, clé absente, service indisponible…
        problem = f"API Anthropic injoignable ({type(exc).__name__})"
    _anthropic_cache[key] = problem
    return problem


def prefer_anthropic(settings: Settings | None = None) -> bool:
    """Règle le service des modèles Claude pour l'exécution en cours et dit si c'est l'API Anthropic.

    L'API Anthropic est retenue quand le compte répond et a du crédit (crédits d'abonnement, par
    exemple) ; sinon OpenRouter si une clé existe. Un choix explicite (LLM_PROVIDER) est respecté.
    """
    settings = settings or get_settings()
    forced = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if forced in ("anthropic", "openrouter") and os.environ.get("LLM_PROVIDER_AUTO") != "1":
        return forced == "anthropic"
    ready = settings.anthropic_key_available("cio") and anthropic_problem(settings) is None
    if ready or settings.openrouter_key_for("cio"):
        os.environ["LLM_PROVIDER"], os.environ["LLM_PROVIDER_AUTO"] = ("anthropic" if ready else "openrouter"), "1"
    return bool(ready)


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
    """Décide si l'analyse peut partir, et par quel service chaque modèle sera servi.

    Sauf choix explicite de l'utilisateur (LLM_PROVIDER), le service des modèles Claude est
    choisi d'après ce qui fonctionne réellement : l'API Anthropic si le compte répond et a du
    crédit (crédits inclus dans un abonnement, par exemple), sinon OpenRouter. Si le solde
    OpenRouter ne couvre pas les modèles d'autres éditeurs et que le compte Anthropic
    fonctionne, ces rôles sont confiés à Claude pour cette exécution.

    Returns:
        {"ok": bool, "notes": [phrases à afficher], "blocking": [raisons d'arrêt],
         "served_by": {rôle: (modèle, service)}}. Les choix sont appliqués par des variables
        d'environnement valables pour l'exécution en cours.
    """
    from agents.openrouter_client import model_id
    from config import DEFAULT_MODELS

    settings = settings or get_settings()
    notes: list[str] = []
    blocking: list[str] = []
    openrouter_key = settings.openrouter_key_for("cio")
    chosen_by_user = os.environ.get("LLM_PROVIDER", "").strip().lower() in ("anthropic", "openrouter") \
        and os.environ.get("LLM_PROVIDER_AUTO") != "1"
    user_wants_openrouter = chosen_by_user and os.environ["LLM_PROVIDER"].strip().lower() == "openrouter"

    anthropic_ready = False
    if settings.anthropic_key_available("cio") and not user_wants_openrouter:
        problem = anthropic_problem(settings)
        anthropic_ready = problem is None
        if anthropic_ready:
            os.environ["LLM_PROVIDER"], os.environ["LLM_PROVIDER_AUTO"] = "anthropic", "1"
            notes.append("Compte Anthropic opérationnel : les modèles Claude utilisent vos crédits Anthropic.")
        elif openrouter_key:
            os.environ["LLM_PROVIDER"], os.environ["LLM_PROVIDER_AUTO"] = "openrouter", "1"
            notes.append("Compte Anthropic sans crédit : les modèles Claude passent par OpenRouter pour cette exécution."
                         if problem == NO_CREDIT else
                         f"Clé Anthropic inutilisable ({problem}) : les modèles Claude passent par OpenRouter pour cette exécution.")
        else:
            blocking.append(f"Compte Anthropic inutilisable ({problem}) et aucune clé OpenRouter pour prendre le relais.")

    def lineup() -> tuple[dict, list[str]]:
        served = {role: (settings.model_for(role), settings.provider_for(role)) for role in ROLES}
        return served, [role for role in ROLES if served[role][1] == "openrouter"]

    served, via_openrouter = lineup()
    if via_openrouter and not blocking:
        if not openrouter_key:
            blocking.append("Aucune clé OpenRouter, alors que des modèles sont servis par OpenRouter : "
                            + ", ".join(served[r][0] for r in via_openrouter) + ".")
        else:
            catalogue = openrouter_catalogue()
            account = usage_log.openrouter_account(openrouter_key)
            balance = account.get("balance") if account and not account.get("error") else None
            if account and account.get("error"):
                blocking.append("Clé OpenRouter refusée.")
            if isinstance(balance, (int, float)) and balance < required_balance(served, catalogue, n_assets) and anthropic_ready:
                # Le compte Anthropic fonctionne : les rôles confiés à d'autres éditeurs reviennent à Claude.
                moved = [role for role in via_openrouter if "/" in served[role][0]]
                for role in moved:
                    os.environ[f"MODEL_{role.upper()}"] = DEFAULT_MODELS[role]
                if moved:
                    notes.append(f"Solde OpenRouter insuffisant ({balance:.2f} $) pour " + ", ".join(served[r][0] for r in moved)
                                 + " : ces rôles sont confiés à Claude, sur vos crédits Anthropic, pour cette exécution.")
                    served, via_openrouter = lineup()
            if via_openrouter and not blocking:
                if catalogue is not None:
                    missing = [served[r][0] for r in via_openrouter if model_id(served[r][0]) not in catalogue]
                    if missing:
                        blocking.append("Modèle(s) absent(s) du catalogue OpenRouter : " + ", ".join(missing) + ".")
                if isinstance(balance, (int, float)) and not blocking:
                    needed = required_balance(served, catalogue, n_assets)
                    if balance < needed:
                        blocking.append(
                            f"Solde OpenRouter insuffisant : {balance:.2f} $ pour environ {needed:.2f} $ nécessaires "
                            f"({n_assets} actif(s) ; OpenRouter exige une marge de plusieurs fois le coût d'une requête). "
                            "Rechargez le compte, ou activez les crédits d'API de votre abonnement Claude."
                        )
                    else:
                        notes.append(f"Solde OpenRouter : {balance:.2f} $ (besoin estimé : {needed:.2f} $).")
                elif not blocking:
                    notes.append("Solde OpenRouter illisible : l'analyse part sans cette vérification.")
    return {"ok": not blocking, "notes": notes, "blocking": blocking, "served_by": served}
