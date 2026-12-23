"""Suivi de la consommation des clés de modèles.

Chaque appel à un modèle est enregistré : service, modèle, rôle, jetons, coût. Le coût
est exact pour OpenRouter (il le renvoie avec la réponse) et ESTIMÉ pour l'API Anthropic
(jetons × tarif public), qui ne donne ni coût ni solde à une clé ordinaire.

Le solde d'un compte se lit en direct chez OpenRouter. Chez Anthropic, il ne se consulte
que dans la console (ou avec une clé d'administration, que cet outil ne demande pas) : ce
module ne connaît donc que ce que CET OUTIL a consommé, pas vos autres usages de la clé.

Aucune clé n'est jamais écrite dans ce journal.
"""

from __future__ import annotations

import logging
import math
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

import requests

from config import get_settings

log = logging.getLogger(__name__)

# Tarifs publics en dollars par million de jetons (entrée, sortie), relevés le 2026-12-23.
# Servent uniquement à estimer le coût des appels directs à l'API Anthropic.
PRICES = {
    "claude-fable-5-2": (8.0, 40.0), "claude-opus-5-6": (4.0, 20.0), "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-6": (2.0, 10.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50),
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_usage (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT NOT NULL,
    provider      TEXT NOT NULL,      -- anthropic ou openrouter
    model         TEXT NOT NULL,
    role          TEXT NOT NULL,      -- news, risk, cio, assistant
    input_tokens  INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd      REAL,               -- NULL si le tarif du modèle est inconnu
    estimated     INTEGER NOT NULL    -- 1 : coût estimé d'après le tarif public
);
CREATE INDEX IF NOT EXISTS idx_llm_usage_date ON llm_usage (created_at);
CREATE TABLE IF NOT EXISTS spend_alerts (
    month      TEXT NOT NULL,      -- 2026-12
    level_eur  REAL NOT NULL,      -- palier franchi
    created_at TEXT NOT NULL,
    UNIQUE (month, level_eur)
);
"""
LOW_BALANCE_USD = 1.5  # en dessous, quelques analyses seulement restent possibles


@contextmanager
def _connect(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(db_path or get_settings().db_path))
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Coût estimé d'un appel direct à l'API Anthropic, ou None si le tarif est inconnu."""
    price = PRICES.get(model)
    if price is None:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000


def prudent_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Coût à retenir pour les plafonds : le tarif connu, sinon le plus cher des tarifs connus.

    Un modèle sans tarif enregistré ne doit jamais compter pour zéro : les plafonds et les alertes de
    dépense ne se déclencheraient plus.
    """
    known = estimate_cost(model, input_tokens, output_tokens)
    if known is not None:
        return known
    dearest = max(PRICES.values(), key=lambda price: price[1])
    log.warning("tarif inconnu pour %s : coût compté au tarif le plus élevé connu", model)
    return (input_tokens * dearest[0] + output_tokens * dearest[1]) / 1_000_000


def record(provider: str, model: str, role: str, input_tokens: int | None, output_tokens: int | None,
           cost_usd: float | None = None, db_path: Path | str | None = None) -> None:
    """Enregistre un appel. Ne lève jamais d'erreur : le suivi ne doit pas faire échouer une analyse."""
    try:
        tokens_in, tokens_out = int(input_tokens or 0), int(output_tokens or 0)
        estimated = cost_usd is None
        if estimated:
            cost_usd = prudent_cost(model, tokens_in, tokens_out)
        with _connect(db_path) as conn:
            conn.execute(
                "INSERT INTO llm_usage (created_at, provider, model, role, input_tokens, output_tokens, cost_usd, estimated) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"), provider, model, role, tokens_in, tokens_out,
                 cost_usd, int(estimated)),
            )
    except Exception as exc:
        log.warning("suivi de consommation : appel non enregistré (%s)", exc)


def summary(db_path: Path | str | None = None, now: datetime | None = None) -> dict:
    """Consommation enregistrée par cet outil.

    Returns:
        {"providers": {service: {"today", "days_7", "days_30", "total", "calls", "tokens_in", "tokens_out",
        "estimated", "last_call"}}, "models": [...], "daily": [...], "recent": [...]} — montants en dollars.
    """
    now = now or datetime.now(timezone.utc)
    with _connect(db_path) as conn:
        rows = [dict(r) for r in conn.execute("SELECT * FROM llm_usage ORDER BY created_at")]
    since = {"today": now.strftime("%Y-%m-%d"), "days_7": (now - timedelta(days=7)).isoformat(),
             "days_30": (now - timedelta(days=30)).isoformat()}
    providers: dict[str, dict] = {}
    for provider in ("openrouter", "anthropic"):
        mine = [r for r in rows if r["provider"] == provider]
        cost = lambda subset: round(sum(r["cost_usd"] or 0.0 for r in subset), 4)  # noqa: E731
        providers[provider] = {
            "today": cost([r for r in mine if r["created_at"][:10] == since["today"]]),
            "days_7": cost([r for r in mine if r["created_at"] >= since["days_7"]]),
            "days_30": cost([r for r in mine if r["created_at"] >= since["days_30"]]),
            "total": cost(mine), "calls": len(mine),
            "tokens_in": sum(r["input_tokens"] for r in mine), "tokens_out": sum(r["output_tokens"] for r in mine),
            "estimated": any(r["estimated"] for r in mine),
            "last_call": mine[-1]["created_at"] if mine else None,
        }
    models: dict[tuple, dict] = {}
    for r in rows:
        entry = models.setdefault((r["provider"], r["model"], r["role"]), {
            "provider": r["provider"], "model": r["model"], "role": r["role"], "calls": 0, "tokens_in": 0,
            "tokens_out": 0, "cost_usd": 0.0})
        entry["calls"] += 1
        entry["tokens_in"] += r["input_tokens"]
        entry["tokens_out"] += r["output_tokens"]
        entry["cost_usd"] = round(entry["cost_usd"] + (r["cost_usd"] or 0.0), 4)
    daily: dict[str, dict] = {}
    for r in rows:
        if r["created_at"] >= since["days_30"]:
            day = daily.setdefault(r["created_at"][:10], {"date": r["created_at"][:10], "openrouter": 0.0, "anthropic": 0.0})
            day[r["provider"]] = round(day.get(r["provider"], 0.0) + (r["cost_usd"] or 0.0), 4)
    return {"providers": providers, "models": sorted(models.values(), key=lambda m: -m["cost_usd"]),
            "daily": sorted(daily.values(), key=lambda d: d["date"]), "recent": rows[-12:][::-1]}


def openrouter_account(api_key: str | None, timeout: int = 20) -> dict | None:
    """Solde du compte OpenRouter et consommation de la clé, lus en direct. None si indisponible."""
    if not api_key:
        return None
    headers = {"Authorization": f"Bearer {api_key}"}
    out: dict = {}
    try:
        credits = requests.get("https://openrouter.ai/api/v1/credits", headers=headers, timeout=timeout)
        if credits.status_code == 200:
            data = credits.json().get("data", {})
            out["credits_total"] = data.get("total_credits")
            out["credits_used"] = data.get("total_usage")
            if out["credits_total"] is not None and out["credits_used"] is not None:
                out["balance"] = round(out["credits_total"] - out["credits_used"], 4)
        key = requests.get("https://openrouter.ai/api/v1/key", headers=headers, timeout=timeout)
        if key.status_code == 200:
            data = key.json().get("data", {})
            out["key_usage"] = data.get("usage")
            out["key_limit"] = data.get("limit")
            out["key_limit_remaining"] = data.get("limit_remaining")
        elif key.status_code == 401:
            return {"error": "clé OpenRouter refusée"}
    except (requests.RequestException, ValueError) as exc:
        log.warning("solde OpenRouter indisponible (%s)", type(exc).__name__)
        return None
    return out or None


# --------------------------------------------------------------------------- #
# Paliers de dépense, plafond mensuel, solde bas
# --------------------------------------------------------------------------- #
def eur_per_usd() -> float | None:
    """Valeur d'un dollar en euros au dernier cours connu, ou None si le cours est indisponible."""
    try:
        from data_provider import live_quote

        price = live_quote("EURUSD=X").get("price")  # dollars pour un euro
        return 1 / float(price) if price else None
    except Exception:
        return None


def spend_status(db_path: Path | str | None = None, settings=None, rate: float | None = None,
                 account: dict | None = None, now: datetime | None = None, extra_usd: float = 0.0) -> dict:
    """Dépense du mois en cours face aux paliers d'alerte et au plafond.

    Args:
        rate: euros pour un dollar. Sans taux, les montants restent en dollars et les seuils
            (exprimés en euros) leur sont comparés tels quels, ce qui est légèrement prudent.
        account: résultat de `openrouter_account`, pour signaler un solde bas.

    Returns:
        {"month", "usd", "amount", "currency", "by_provider", "step", "level", "next_level",
        "budget", "over_budget", "messages"} — `level` est le dernier palier franchi (0 si aucun).
    """
    settings = settings or get_settings()
    now = now or datetime.now(timezone.utc)
    month = now.strftime("%Y-%m")
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT provider, COALESCE(SUM(cost_usd), 0) AS cost FROM llm_usage WHERE substr(created_at, 1, 7) = ? GROUP BY provider",
            (month,),
        ).fetchall()
    by_provider = {r["provider"]: round(float(r["cost"]), 4) for r in rows}
    if extra_usd:  # dépense suivie hors de la base (veille des actualités)
        by_provider["veille"] = round(float(extra_usd), 4)
    usd = round(sum(by_provider.values()), 4)
    amount, currency = (round(usd * rate, 2), "EUR") if rate else (round(usd, 2), "USD")
    step = settings.spend_alert_step_eur
    level = math.floor(amount / step) * step if step > 0 else 0.0
    budget = settings.monthly_budget_eur
    over = bool(budget > 0 and amount >= budget)
    messages = []
    if level > 0:
        messages.append(f"Dépense de modèles ce mois-ci : {f'{amount:.2f}'.replace('.', ',')} {currency} — "
                        f"palier de {level:.0f} {currency} franchi.")
    if over:
        messages.append(f"Plafond mensuel de {budget:.0f} EUR atteint : les analyses rédigées automatiques sont suspendues "
                        "jusqu'au mois prochain (MONTHLY_BUDGET_EUR pour le modifier).")
    balance = (account or {}).get("balance")
    if isinstance(balance, (int, float)) and balance < LOW_BALANCE_USD:
        messages.append(f"Solde OpenRouter bas : {f'{balance:.2f}'.replace('.', ',')} $. "
                        "Rechargez le compte pour que les analyses continuent.")
    return {"month": month, "usd": usd, "amount": amount, "currency": currency, "by_provider": by_provider,
            "step": step, "level": level, "next_level": level + step, "budget": budget, "over_budget": over,
            "messages": messages}


def new_spend_alerts(status: dict, db_path: Path | str | None = None) -> list[str]:
    """Paliers franchis ce mois-ci et pas encore signalés. Chaque palier n'est renvoyé qu'une fois."""
    if status["level"] <= 0:
        return []
    with _connect(db_path) as conn:
        cursor = conn.execute(
            "INSERT OR IGNORE INTO spend_alerts (month, level_eur, created_at) VALUES (?, ?, ?)",
            (status["month"], status["level"], datetime.now(timezone.utc).isoformat(timespec="seconds")),
        )
        fresh = cursor.rowcount > 0
    return [status["messages"][0]] if fresh else []
