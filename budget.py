"""Orchestrateur de budget : quel niveau d'analyse servir, avec quels modèles, sans épuiser les crédits.

Principe : l'arithmétique est du code, pas un modèle. Les montants disponibles, la réserve gardée pour les
demandes de l'utilisateur, le coût estimé de chaque niveau et la décision de servir, de dégrader ou de
refuser sont calculés ici, de façon déterministe et vérifiable. Un petit modèle n'intervient que pour
comprendre une demande rédigée en texte libre (`interpret`) ; ce qu'il propose est validé puis borné par
ce module : il ne peut ni dépenser plus que ce que le code autorise, ni choisir le fournisseur.

Trois niveaux, du moins cher au plus complet :

- « rapide »      : premier avis. Modèles les moins chers, raisonnement court.
- « standard »    : l'analyse de référence. Contradicteur et décision par les modèles Claude.
- « approfondie » : le contradicteur vient d'une autre famille de modèles (autres angles morts) quand le
                    solde OpenRouter le permet, la lecture des actualités est confiée à un modèle plus
                    fort et le raisonnement est poussé.

Deux portefeuilles : les crédits de l'API Anthropic (allocation mensuelle, moins ce que le journal des
dépenses a compté ce mois-ci) et le solde OpenRouter (lu en direct). Une réserve, exprimée en nombre
d'analyses standard, n'est entamée que par une demande manuelle : la veille des actualités et les analyses
automatiques ne puisent que dans ce qui dépasse la réserve, étalé sur les jours restants du mois.
"""

from __future__ import annotations

import calendar
import logging
import os
import re
import statistics
from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel

import usage_log
from config import Settings, get_settings

log = logging.getLogger(__name__)

LEVELS = ("rapide", "standard", "approfondie")
ROLES = ("news", "risk", "cio")
OTHER_FAMILY = "openai/gpt-6.3-astra"  # contradicteur du niveau approfondi, servi par OpenRouter

# Modèle et effort de raisonnement de chaque rôle, par niveau.
LINEUPS: dict[str, dict[str, dict[str, str]]] = {
    "rapide": {"models": {"news": "claude-haiku-5-5", "risk": "claude-haiku-5-5", "cio": "claude-sonnet-5-6"},
               "efforts": {"news": "low", "risk": "low", "cio": "medium"}},
    "standard": {"models": {"news": "claude-haiku-5-5", "risk": "claude-sonnet-5-6", "cio": "claude-opus-5-6"},
                 "efforts": {"news": "medium", "risk": "medium", "cio": "high"}},
    "approfondie": {"models": {"news": "claude-sonnet-5-6", "risk": OTHER_FAMILY, "cio": "claude-opus-5-6"},
                    "efforts": {"news": "medium", "risk": "high", "cio": "high"}},
}
SAME_FAMILY_RISK = "claude-opus-5-6"  # contradicteur du niveau approfondi quand OpenRouter ne peut pas servir

# Tarifs par million de jetons (entrée, sortie) des modèles hors Claude, relevés au catalogue OpenRouter le
# 2026-12-23 ; celui d'Astra est déduit des appels facturés. Les modèles Claude sont dans usage_log.PRICES.
EXTRA_PRICES = {"openai/gpt-6.3-astra": (10.0, 40.0), "google/gemini-3.8-flash": (0.83, 4.12)}
# Taille habituelle d'un appel, en jetons : entrée par rôle, sortie par rôle et par effort (raisonnement compris).
INPUT_TOKENS = {"news": 5_000, "risk": 7_500, "cio": 11_000}
OUTPUT_TOKENS = {"news": {"low": 1_200, "medium": 1_500, "high": 2_500},
                 "risk": {"low": 1_500, "medium": 3_000, "high": 5_000},
                 "cio": {"low": 3_000, "medium": 3_500, "high": 4_500}}
MIN_SAMPLES = 3  # appels réels nécessaires pour préférer la mesure à l'estimation
OPENROUTER_MULTIPLE = 3.5  # OpenRouter refuse une requête dont le coût maximal dépasse une fraction du solde


def _price(model: str) -> tuple[float, float]:
    known = usage_log.PRICES.get(model) or EXTRA_PRICES.get(model)
    if known:
        return known
    return max(list(usage_log.PRICES.values()) + list(EXTRA_PRICES.values()), key=lambda price: price[1])  # inconnu : le plus cher


def role_cost(role: str, model: str, effort: str, measured: dict | None = None) -> float:
    """Coût estimé d'un appel, en dollars : la médiane des appels réels s'il y en a assez, sinon le calcul."""
    samples = (measured or {}).get((role, model), [])
    if len(samples) >= MIN_SAMPLES:
        return float(statistics.median(samples))
    price_in, price_out = _price(model)
    tokens_out = OUTPUT_TOKENS[role].get(effort, OUTPUT_TOKENS[role]["high"])
    return (INPUT_TOKENS[role] * price_in + tokens_out * price_out) / 1_000_000


def measured_costs(db_path=None, days: int = 60, now: datetime | None = None) -> dict[tuple[str, str], list[float]]:
    """Coûts réels des appels récents, par (rôle, modèle), tirés du journal des dépenses."""
    since = ((now or datetime.now(timezone.utc)) - timedelta(days=days)).isoformat(timespec="seconds")
    out: dict[tuple[str, str], list[float]] = {}
    try:
        with usage_log._connect(db_path) as conn:
            rows = conn.execute("SELECT role, model, cost_usd FROM llm_usage WHERE created_at >= ? AND cost_usd > 0", (since,)).fetchall()
    except Exception as exc:
        log.info("coûts mesurés illisibles (%s)", type(exc).__name__)
        return out
    for row in rows:
        model = re.sub(r"^anthropic/claude-([a-z]+)-(\d+)\.(\d+)$", r"claude-\1-\2-\3", row["model"])  # même modèle, quel que soit le service
        out.setdefault((row["role"], model), []).append(float(row["cost_usd"]))
    return out


def lineup(level: str, other_family: bool) -> dict[str, dict[str, str]]:
    """Modèles et efforts du niveau. `other_family` : le contradicteur d'une autre famille peut-il être servi ?"""
    chosen = {"models": dict(LINEUPS[level]["models"]), "efforts": dict(LINEUPS[level]["efforts"])}
    if chosen["models"]["risk"] == OTHER_FAMILY and not other_family:
        chosen["models"]["risk"] = SAME_FAMILY_RISK
    return chosen


def level_cost(level: str, other_family: bool, measured: dict | None = None) -> dict:
    """Coût estimé d'une analyse à ce niveau : total, et part payée par chaque portefeuille."""
    chosen = lineup(level, other_family)
    by_role = {role: role_cost(role, chosen["models"][role], chosen["efforts"][role], measured) for role in ROLES}
    openrouter = sum(cost for role, cost in by_role.items() if "/" in chosen["models"][role])
    return {"total": round(sum(by_role.values()), 4), "openrouter": round(openrouter, 4),
            "anthropic": round(sum(by_role.values()) - openrouter, 4), "by_role": by_role, **chosen}


class Wallets(BaseModel):
    """Ce qui reste à dépenser, en dollars. None : portefeuille absent ou illisible."""

    anthropic_left: float | None
    openrouter_left: float | None
    anthropic_spent: float
    claude_via: Literal["anthropic", "openrouter", "aucun"]  # service qui sert les modèles Claude
    reserve_usd: float
    days_left: int
    monthly_cap_left: float | None = None  # plafond mensuel global (MONTHLY_BUDGET_EUR), s'il est réglé

    @property
    def claude_left(self) -> float | None:
        return self.anthropic_left if self.claude_via == "anthropic" else self.openrouter_left if self.claude_via == "openrouter" else None


def wallets(settings: Settings | None = None, account: dict | None = None, watch_usd: float = 0.0,
            anthropic_ready: bool | None = None, measured: dict | None = None, now: datetime | None = None) -> Wallets:
    """État des deux portefeuilles et de la réserve.

    Args:
        account: réponse de `usage_log.openrouter_account` (solde lu en direct), si elle est connue.
        watch_usd: dépense de la veille des actualités ce mois-ci (elle n'est pas dans le journal du dépôt).
        anthropic_ready: l'API Anthropic répond-elle et a-t-elle du crédit ? None : déduit des clés présentes.
    """
    settings = settings or get_settings()
    now = now or datetime.now(timezone.utc)
    status = usage_log.spend_status(settings.db_path, settings, None, account, now=now, extra_usd=watch_usd)
    spent = float(status["by_provider"].get("anthropic", 0.0)) + float(watch_usd or 0.0)
    has_anthropic = settings.anthropic_key_available("cio") if anthropic_ready is None else anthropic_ready
    balance = (account or {}).get("balance")
    openrouter_left = float(balance) if isinstance(balance, (int, float)) else None
    anthropic_left = max(settings.anthropic_monthly_credits_usd - spent, 0.0) if has_anthropic else None
    via = "anthropic" if anthropic_left is not None else "openrouter" if openrouter_left is not None else "aucun"
    standard = level_cost("standard", False, measured)["total"]
    days_left = calendar.monthrange(now.year, now.month)[1] - now.day + 1
    cap_left = None
    if settings.monthly_budget_eur > 0:
        rate = usage_log.eur_per_usd() or 1.0  # sans taux, un euro est compté comme un dollar (prudent à ce jour)
        cap_left = max(settings.monthly_budget_eur / rate - float(status["usd"]), 0.0)
    return Wallets(anthropic_left=anthropic_left, openrouter_left=openrouter_left, anthropic_spent=round(spent, 4), claude_via=via,
                   reserve_usd=round(settings.reserve_analyses * standard, 4), days_left=days_left, monthly_cap_left=cap_left)


def _fits(level: str, wallet: Wallets, measured: dict | None, spendable_claude: float | None) -> tuple[bool, dict, str]:
    """Ce niveau peut-il être servi ? Renvoie (oui/non, coûts retenus, raison du refus).

    Le contradicteur d'une autre famille est essayé d'abord ; si le solde ne le permet pas, le même
    niveau est essayé avec un contradicteur Claude avant d'être refusé.
    """
    other_family = False
    if LINEUPS[level]["models"]["risk"] == OTHER_FAMILY and wallet.openrouter_left is not None:
        needed = role_cost("risk", OTHER_FAMILY, LINEUPS[level]["efforts"]["risk"], measured) * OPENROUTER_MULTIPLE
        other_family = wallet.openrouter_left >= needed
    why, cost = "", {}
    for family in dict.fromkeys([other_family, False]):
        cost = level_cost(level, family, measured)
        cost["other_family"] = family
        if wallet.claude_via == "aucun" or spendable_claude is None:
            return False, cost, "aucune clé de modèle utilisable"
        claude_cost = cost["anthropic"] if wallet.claude_via == "anthropic" else cost["total"]
        if wallet.claude_via == "openrouter":
            claude_cost *= OPENROUTER_MULTIPLE  # même règle de solde pour tout ce qui passe par OpenRouter
        if spendable_claude < claude_cost:
            why = why or f"il faudrait {claude_cost:.2f} $ et il reste {max(spendable_claude, 0):.2f} $ utilisables".replace(".", ",")
            continue
        if wallet.monthly_cap_left is not None and wallet.monthly_cap_left < cost["total"]:
            why = why or "le plafond mensuel que vous avez fixé (MONTHLY_BUDGET_EUR) serait dépassé"
            continue
        return True, cost, ""
    return False, cost, why


def decide(requested: str = "auto", manual: bool = True, wallet: Wallets | None = None, measured: dict | None = None) -> dict:
    """Niveau servi pour une analyse, et pourquoi.

    Args:
        requested: « rapide », « standard », « approfondie », ou « auto » (le standard, sinon ce qui est possible).
        manual: demande de l'utilisateur (peut entamer la réserve) ou analyse automatique (ne le peut pas).

    Returns:
        {"level" (None si rien n'est possible), "requested", "reason", "cost", "models", "efforts",
        "other_family", "degraded"}.
    """
    wallet = wallet or wallets(measured=measured)
    wanted = requested if requested in LEVELS else "standard"
    left = wallet.claude_left
    if manual or left is None:
        spendable = left
    else:  # automatique : seulement ce qui dépasse la réserve, étalé sur les jours restants du mois
        spendable = max(left - wallet.reserve_usd, 0.0) / max(wallet.days_left, 1)
    refusals = []
    for level in reversed(LEVELS[: LEVELS.index(wanted) + 1]):  # du niveau demandé vers le moins cher
        ok, cost, why = _fits(level, wallet, measured, spendable)
        if not ok:
            refusals.append(f"{level} : {why}")
            continue
        reason = "niveau demandé" if requested in LEVELS else "niveau retenu par défaut"
        if level != wanted:
            reason = f"niveau « {wanted} » impossible ({refusals[0].split(' : ', 1)[1]}) : servi au niveau « {level} »"
        elif LINEUPS[level]["models"]["risk"] == OTHER_FAMILY and not cost["other_family"]:
            reason += " ; le solde OpenRouter ne permet pas le contradicteur d'une autre famille, remplacé par Claude Opus"
        return {"level": level, "requested": requested, "reason": reason, "cost": cost["total"], "models": cost["models"],
                "efforts": cost["efforts"], "other_family": cost["other_family"], "degraded": level != wanted}
    scope = "" if manual else " (analyse automatique : la réserve gardée pour vos demandes n'est pas entamée)"
    return {"level": None, "requested": requested, "reason": "aucun niveau n'est finançable" + scope + " — " + " ; ".join(refusals),
            "cost": 0.0, "models": {}, "efforts": {}, "other_family": False, "degraded": True}


def second_opinion(wallet: Wallets, measured: dict | None = None, manual: bool = False) -> dict:
    """Second contradicteur d'une analyse qui conclut à agir : quel modèle, à quel coût, et est-ce finançable ?

    Le contradicteur d'une autre famille (OpenRouter) est préféré : il n'a pas les mêmes angles morts que
    les modèles Claude qui ont rédigé l'analyse. Si le solde OpenRouter ne le permet pas, Claude Opus le remplace.
    La décision est ensuite reprise par le modèle de décision du niveau approfondi.

    Returns:
        {"ok", "reason", "model", "effort", "cio", "cio_effort", "other_family", "cost"}.
    """
    effort = LINEUPS["approfondie"]["efforts"]["risk"]
    cio, cio_effort = LINEUPS["approfondie"]["models"]["cio"], LINEUPS["approfondie"]["efforts"]["cio"]
    other = role_cost("risk", OTHER_FAMILY, effort, measured)
    other_family = wallet.openrouter_left is not None and wallet.openrouter_left >= other * OPENROUTER_MULTIPLE
    model = OTHER_FAMILY if other_family else SAME_FAMILY_RISK
    risk_cost, cio_cost = role_cost("risk", model, effort, measured), role_cost("cio", cio, cio_effort, measured)
    plan = {"ok": False, "reason": "", "model": model, "effort": effort, "cio": cio, "cio_effort": cio_effort,
            "other_family": other_family, "cost": round(risk_cost + cio_cost, 4)}
    left = wallet.claude_left
    if wallet.claude_via == "aucun" or left is None:
        return {**plan, "reason": "aucune clé de modèle utilisable"}
    spendable = left if manual else max(left - wallet.reserve_usd, 0.0) / max(wallet.days_left, 1)
    claude_cost = cio_cost + (0.0 if other_family else risk_cost)
    if wallet.claude_via == "openrouter":
        claude_cost = (risk_cost + cio_cost) * OPENROUTER_MULTIPLE
    if spendable < claude_cost:
        return {**plan, "reason": f"il faudrait {claude_cost:.2f} $ et il reste {max(spendable, 0):.2f} $ utilisables".replace(".", ",")}
    if wallet.monthly_cap_left is not None and wallet.monthly_cap_left < plan["cost"]:
        return {**plan, "reason": "le plafond mensuel que vous avez fixé (MONTHLY_BUDGET_EUR) serait dépassé"}
    return {**plan, "ok": True}


def apply(plan: dict) -> None:
    """Règle les modèles et les efforts de l'exécution en cours selon le niveau retenu."""
    for role in ROLES:
        os.environ[f"MODEL_{role.upper()}"] = plan["models"][role]
        os.environ[f"EFFORT_{role.upper()}"] = plan["efforts"][role]


def _count(left: float, cost: float, openrouter: bool) -> int:
    """Nombre d'appels finançables. OpenRouter exige un solde de plusieurs fois le coût de chaque requête :
    les derniers dollars du solde ne sont donc pas utilisables."""
    if cost <= 0:
        return 0
    return max(int(left / cost - (OPENROUTER_MULTIPLE - 1)), 0) if openrouter else int(left // cost)


def snapshot(settings: Settings | None = None, account: dict | None = None, watch_usd: float = 0.0,
             anthropic_ready: bool | None = None, now: datetime | None = None) -> dict:
    """Tableau de bord du budget, pour la page : restes, réserve, et ce que chaque niveau permet."""
    settings = settings or get_settings()
    measured = measured_costs(settings.db_path, now=now)
    wallet = wallets(settings, account, watch_usd, anthropic_ready, measured, now)
    levels = []
    for level in LEVELS:
        ok, cost, why = _fits(level, wallet, measured, wallet.claude_left)
        claude_cost = cost["anthropic"] if wallet.claude_via == "anthropic" else cost["total"]
        possible = 0
        if ok and claude_cost > 0 and wallet.claude_left is not None:
            possible = _count(wallet.claude_left, claude_cost, wallet.claude_via == "openrouter")
        if ok and cost["other_family"] and cost["openrouter"] > 0 and wallet.claude_via == "anthropic":
            # Le contradicteur externe est payé sur l'autre portefeuille : c'est lui qui limite.
            possible = min(possible, _count(wallet.openrouter_left or 0.0, cost["openrouter"], True))
        levels.append({"level": level, "cost_usd": cost["total"], "available": ok, "why": why, "possible": possible,
                       "models": cost["models"], "other_family": cost["other_family"]})
    auto = decide("standard", manual=False, wallet=wallet, measured=measured)
    return {"anthropic_left": wallet.anthropic_left, "anthropic_spent": wallet.anthropic_spent,
            "anthropic_monthly": settings.anthropic_monthly_credits_usd if wallet.anthropic_left is not None else None,
            "openrouter_left": wallet.openrouter_left, "claude_via": wallet.claude_via, "reserve_usd": wallet.reserve_usd,
            "reserve_analyses": settings.reserve_analyses, "days_left": wallet.days_left, "levels": levels,
            "automatic": {"allowed": auto["level"] is not None, "level": auto["level"], "reason": auto["reason"]}}


# --------------------------------------------------------------------------- #
# Demande en texte libre : un petit modèle la comprend, le code la borne
# --------------------------------------------------------------------------- #
class Demande(BaseModel):
    """Lecture d'une demande rédigée librement."""

    actifs: list[str]  # symboles boursiers cités ou clairement désignés (format Yahoo : NVDA, MC.PA, BTC-USD)
    niveau: Literal["rapide", "standard", "approfondie"]
    question: str  # la demande reformulée en une question précise, sans rien y ajouter
    raison: str  # pourquoi ce niveau, en une phrase


INTERPRET_PROMPT = """Tu prépares une demande pour un outil personnel d'analyse d'investissement. On te donne \
la demande d'un particulier, rédigée librement. Tu n'y réponds pas : tu la mets en forme.

- `actifs` : les symboles boursiers au format Yahoo Finance des actifs à analyser (NVDA, MC.PA pour LVMH à \
Paris, BTC-USD pour le bitcoin, CW8.PA…). Trois au plus. Liste vide si aucun actif précis n'est désigné : \
n'en devine pas.
- `niveau` : « rapide » pour un simple point de situation ; « standard » dans le cas général ; « approfondie » \
seulement si une décision d'achat ou de vente d'un montant important est en jeu, ou si la personne le demande.
- `question` : la demande reformulée en une question claire et complète (horizon, intention d'achat ou de \
vente, contrainte citée), en 300 caractères au plus. N'ajoute aucun fait, aucun chiffre, aucune hypothèse \
qui n'y figure pas.
- `raison` : une phrase qui justifie le niveau choisi.

Réponds en français."""

SYMBOL = re.compile(r"^[A-Z0-9][A-Z0-9.\-=^/]{0,14}$")
MAX_ASSETS = 3
MAX_QUESTION = 300


def clean_question(text: str | None) -> str:
    """Question de l'utilisateur, sur une ligne, sans balise ni marque de mise en forme."""
    text = re.sub(r"[<>`*_#|]", " ", text or "")
    return re.sub(r"\s+", " ", text).strip()[:MAX_QUESTION]


def interpret(text: str, settings: Settings | None = None, ask=None) -> dict:
    """Comprend une demande libre : actifs, niveau souhaité, question reformulée.

    Le modèle propose, ce module valide : symboles au bon format seulement (trois au plus), question
    bornée et nettoyée. En cas de panne, la demande est gardée telle quelle, au niveau standard.
    """
    from agents.llm_client import LLMError, call_structured

    settings = settings or get_settings()
    original = clean_question(text)
    fallback = {"actifs": [], "niveau": "standard", "question": original, "raison": "demande gardée telle quelle", "interpreted": False}
    if not original:
        return {**fallback, "question": ""}
    try:
        answer: Demande = (ask or call_structured)("veille", INTERPRET_PROMPT, f"<demande>\n{original}\n</demande>", Demande, settings)
    except (LLMError, Exception) as exc:  # noqa: BLE001 — une panne ici ne doit pas empêcher l'analyse
        log.warning("demande non reformulée (%s)", type(exc).__name__)
        return fallback
    assets = list(dict.fromkeys(a.strip().upper() for a in answer.actifs if SYMBOL.match(a.strip().upper())))[:MAX_ASSETS]
    return {"actifs": assets, "niveau": answer.niveau, "question": clean_question(answer.question) or original,
            "raison": clean_question(answer.raison), "interpreted": True}


def lowest(*levels: str) -> str:
    """Le moins cher des niveaux donnés (« auto » et les valeurs inconnues sont ignorés)."""
    known = [level for level in levels if level in LEVELS]
    return min(known, key=LEVELS.index) if known else "auto"
