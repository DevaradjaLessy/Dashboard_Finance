"""Bilan des analyses : ce que chaque verdict aurait donné face à l'évolution réelle du marché.

Chaque analyse avancée est déjà enregistrée avec ses données d'entrée, puis jugée à 7 et 30 jours
(`database.evaluate_due`). Ce module en tire trois choses, par simple calcul sur la base :

1. Le résultat simulé de chaque analyse sur une mise fictive (1 000 par défaut, dans la devise de
   l'actif) : ce qu'aurait donné le fait de suivre le verdict, comparé à ce qu'aurait donné un simple
   achat ce jour-là. La différence dit si l'analyse a apporté quelque chose, ou coûté un manque à gagner.
2. Un état provisoire des analyses pas encore jugées, avec le cours du moment.
3. Un bilan par segment (verdict, niveau d'analyse, modèle de décision, type d'actif, tranche de
   confiance), pour repérer des biais récurrents.

Garde-fou : un écart sur peu de cas est du bruit, pas un biais. Un segment n'est qualifié qu'à partir de
MIN_SEGMENT analyses jugées, et aucun réglage de l'outil ne doit être tiré de ce bilan avant
MIN_FOR_RULES analyses jugées au total. Une erreur isolée n'apprend rien ; la corriger dérèglerait l'outil.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import database

STAKE = 1000.0  # mise fictive par analyse, dans la devise de l'actif
MIN_SEGMENT = 20  # analyses jugées nécessaires pour qualifier un segment
MIN_FOR_RULES = 100  # analyses jugées nécessaires avant de tirer une règle du bilan
HORIZONS = (7, 30)


def followed_return(verdict: str, return_pct: float, invalidation_hit: bool, entry: float, invalidation: float | None,
                    cost_pct: float = 0.0) -> float:
    """Résultat, en % de la mise, de quelqu'un qui aurait suivi le verdict.

    - INVESTIR : il achète ; si le niveau d'invalidation a été touché en route, il est sorti à ce niveau.
      Le coût d'un aller-retour est déduit.
    - VENDRE et ATTENDRE : il ne détient pas (ou plus) l'actif ; sa mise ne bouge pas.
    """
    if verdict != "INVESTIR":
        return 0.0
    if invalidation_hit and invalidation and entry:
        return round((invalidation / entry - 1) * 100 - cost_pct, 2)
    return round(return_pct - cost_pct, 2)


def _load(raw) -> dict:
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _bucket(confidence: int) -> str:
    return "confiance sous 50" if confidence < 50 else "confiance de 50 à 59" if confidence < 60 else "confiance de 60 et plus"


def _wilson(wins: int, n: int) -> tuple[float, float]:
    """Intervalle à 95 % d'un taux de réussite (méthode de Wilson), en %."""
    if n == 0:
        return 0.0, 100.0
    z, p = 1.96, wins / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(100 * max(centre - half, 0.0), 1), round(100 * min(centre + half, 1.0), 1)


def build(db_path: Path | str | None = None, prices: dict[str, float] | None = None, cost_pct: float = 0.0,
          stake: float = STAKE) -> dict:
    """Bilan complet.

    Args:
        prices: cours du moment par actif, pour l'état provisoire des analyses pas encore jugées.
        cost_pct: coût d'un aller-retour, en % du montant, déduit d'un achat suivi.

    Returns:
        {"stake", "analyses": [...], "totals": {...}, "segments": [...], "judged", "waiting",
        "min_segment", "min_for_rules"}.
    """
    prices = prices or {}
    with database.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT p.id, p.ticker, p.asset_name, p.verdict, p.confidence, p.entry_date, p.entry_price, p.invalidation_price,
                   p.models, p.news_json, p.decision_json,
                   e.horizon_days, e.due_date, e.exit_date, e.exit_price, e.return_pct, e.invalidation_hit, e.outcome
            FROM predictions p LEFT JOIN evaluations e ON e.prediction_id = p.id
            ORDER BY p.entry_date DESC, p.id DESC, e.horizon_days
            """
        ).fetchall()

    analyses: dict[int, dict] = {}
    for row in rows:
        item = analyses.get(row["id"])
        if item is None:
            request = _load(row["decision_json"]).get("request") or {}
            item = analyses[row["id"]] = {
                "ticker": row["ticker"], "name": row["asset_name"] or row["ticker"], "verdict": row["verdict"],
                "confidence": row["confidence"], "date": row["entry_date"], "entry_price": row["entry_price"],
                "level": (request.get("level") if isinstance(request, dict) else None) or "non précisé",
                "model": _load(row["models"]).get("cio") or "non précisé",
                "asset_class": _load(row["news_json"]).get("asset_class") or "non précisé",
                "horizons": {}, "now": None,
            }
            price = prices.get(row["ticker"])
            if price and row["entry_price"]:
                change = round((price / row["entry_price"] - 1) * 100, 2)
                item["now"] = {"price": price, "return_pct": change,
                               "followed_eur": round(stake * (change - cost_pct if row["verdict"] == "INVESTIR" else 0.0) / 100, 2),
                               "bought_eur": round(stake * (change - cost_pct) / 100, 2)}
        if row["horizon_days"] is None:
            continue
        judged = row["outcome"] is not None and row["return_pct"] is not None
        entry = {"due": row["due_date"], "judged": judged}
        if judged:
            followed = followed_return(row["verdict"], row["return_pct"], bool(row["invalidation_hit"]), row["entry_price"],
                                       row["invalidation_price"], cost_pct)
            entry.update({"outcome": row["outcome"], "return_pct": round(row["return_pct"], 2), "exit_price": row["exit_price"],
                          "invalidation_hit": bool(row["invalidation_hit"]),
                          "followed_eur": round(stake * followed / 100, 2), "bought_eur": round(stake * (row["return_pct"] - cost_pct) / 100, 2)})
        item["horizons"][str(row["horizon_days"])] = entry

    items = list(analyses.values())
    totals, segments = {}, []
    for horizon in HORIZONS:
        key = str(horizon)
        judged = [a for a in items if a["horizons"].get(key, {}).get("judged")]
        wins = sum(a["horizons"][key]["outcome"] == "GAGNANT" for a in judged)
        totals[key] = {"n": len(judged), "wins": wins,
                       "followed_eur": round(sum(a["horizons"][key]["followed_eur"] for a in judged), 2),
                       "bought_eur": round(sum(a["horizons"][key]["bought_eur"] for a in judged), 2)}
        for kind, pick in (("verdict", lambda a: a["verdict"]), ("niveau", lambda a: a["level"]), ("modèle de décision", lambda a: a["model"]),
                           ("type d'actif", lambda a: a["asset_class"]), ("confiance", lambda a: _bucket(a["confidence"]))):
            groups: dict[str, list[dict]] = {}
            for a in judged:
                groups.setdefault(pick(a), []).append(a)
            for name, members in sorted(groups.items()):
                n, won = len(members), sum(a["horizons"][key]["outcome"] == "GAGNANT" for a in members)
                low, high = _wilson(won, n)
                followed = sum(a["horizons"][key]["followed_eur"] for a in members)
                bought = sum(a["horizons"][key]["bought_eur"] for a in members)
                if n < MIN_SEGMENT:
                    reading = "trop tôt"
                elif followed < bought and high < 50:
                    reading = "à surveiller : souvent perdant, et moins bien qu'un simple achat"
                elif high < 50:
                    reading = "à surveiller : souvent perdant"
                elif low > 50:
                    reading = "réussite au-dessus d'une chance sur deux"
                else:
                    reading = "rien de net"
                segments.append({"horizon": horizon, "kind": kind, "name": name, "n": n, "wins": won,
                                 "win_pct": round(100 * won / n, 1), "low_pct": low, "high_pct": high,
                                 "avg_followed_eur": round(followed / n, 2), "avg_bought_eur": round(bought / n, 2), "reading": reading})
    judged_total = sum(1 for a in items if any(h.get("judged") for h in a["horizons"].values()))
    return {"stake": stake, "analyses": items[:60], "totals": totals, "segments": segments, "count": len(items),
            "judged": judged_total, "waiting": len(items) - judged_total, "min_segment": MIN_SEGMENT, "min_for_rules": MIN_FOR_RULES}
