"""Fiche de synthèse d'une analyse avancée, pour la page web.

Tout vient de ce que l'analyse a déjà enregistré dans la base (décision, avocat du diable, actualités,
comptes) : aucune donnée n'est recalculée et aucun modèle n'est rappelé. La fiche ne fait que ranger ces
éléments pour qu'ils se lisent d'un coup d'œil ; le rapport complet reste disponible à côté.
"""

from __future__ import annotations

import json
import re

MAX_ITEMS = 8  # au-delà, la liste se lit dans le rapport complet
_LABEL = re.compile(r"^([^:—.]{3,48}?)\s*(?::|—)\s+(.+)$", re.S)


def _text(value) -> str:
    """Texte brut : la page l'affiche tel quel, donc sans marques de mise en forme."""
    if not isinstance(value, str):
        return ""
    return re.sub(r"\s+", " ", value.replace("`", "").replace("**", "")).strip()


def _point(value) -> dict | None:
    """« Fondamentaux : le chiffre d'affaires… » devient un titre court et son explication."""
    text = _text(value)
    if not text:
        return None
    match = _LABEL.match(text)
    if match:
        return {"label": match.group(1).strip(), "text": match.group(2).strip()}
    return {"label": None, "text": text}


def _points(values) -> list[dict]:
    return [p for p in (_point(v) for v in (values or [])[:MAX_ITEMS]) if p]


def _load(raw) -> dict:
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _number(value) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value == value else None


def _accounts(fundamentals: dict) -> dict | None:
    if not fundamentals or not fundamentals.get("years"):
        return None
    metrics = [
        ("Croissance du chiffre d'affaires", fundamentals.get("revenue_growth_pct"), "±%", "sur le dernier exercice"),
        ("Marge nette", fundamentals.get("net_margin_pct"), "%", "part du chiffre d'affaires restant en bénéfice"),
        ("Rentabilité des fonds propres", fundamentals.get("roe_pct"), "%", "bénéfice rapporté aux fonds propres"),
        ("Cours / bénéfice (PER)", fundamentals.get("per"), "x",
         f"médiane historique {str(round(fundamentals['per_median_history'], 1)).replace('.', ',')}"
         if _number(fundamentals.get("per_median_history")) is not None else "années de bénéfice payées"),
        ("Dette nette / EBITDA", fundamentals.get("net_debt_to_ebitda"), "x", "négatif : plus de trésorerie que de dette"),
        ("Rendement du flux de trésorerie", fundamentals.get("fcf_yield_pct"), "%", "trésorerie dégagée rapportée à la valeur en bourse"),
    ]
    return {
        "fiscal_year": fundamentals.get("last_fiscal_year"),
        "reliable": bool(fundamentals.get("valuation_reliable", True)),
        "metrics": [{"label": label, "value": _number(value), "unit": unit, "hint": hint}
                    for label, value, unit, hint in metrics if _number(value) is not None],
        "signals": [{"tone": _text(s.get("tone")), "text": _text(s.get("text"))}
                    for s in (fundamentals.get("signals") or [])[:MAX_ITEMS] if isinstance(s, dict) and _text(s.get("text"))],
    }


def build(row: dict) -> dict | None:
    """Fiche de synthèse d'une ligne de la table des analyses, ou None si la décision est illisible."""
    stored = _load(row.get("decision_json"))
    decision, recommendation = stored.get("decision") or {}, stored.get("recommendation") or {}
    if not isinstance(decision, dict) or not decision:
        return None
    risk, news = _load(row.get("risk_json")), _load(row.get("news_json"))
    request = stored.get("request") if isinstance(stored.get("request"), dict) else {}
    reading = news.get("analyse") if isinstance(news.get("analyse"), dict) else {}
    return {
        "confidence_cap": _number(recommendation.get("confidence_cap")),
        "why": _text(decision.get("justification_incertitude")),
        "objection": _text(risk.get("argument_le_plus_fort")),
        "risk_level": _text(risk.get("niveau_risque")),
        "size": _text(recommendation.get("size_meaning")),
        "size_pct": _number(row.get("position_size_pct")),
        "size_reason": _text(decision.get("justification_taille")),
        "review": _text(decision.get("conditions_de_revision")),
        "entry_price": _number(row.get("entry_price")),
        "band_low": _number(recommendation.get("band_low")),
        "band_high": _number(recommendation.get("band_high")),
        "invalidation_price": _number(row.get("invalidation_price")),
        "invalidation_label": _text(recommendation.get("invalidation_label")),
        "bull": _points(decision.get("these_haussiere")),
        "bear": _points(decision.get("these_baissiere")),
        "scenarios": [{"kind": kind, "text": _text(decision.get(key))}
                      for kind, key in (("haussier", "scenario_haussier"), ("neutre", "scenario_neutre"), ("baissier", "scenario_baissier"))
                      if _text(decision.get(key))],
        "downside": [{"title": _text(s.get("titre")), "severity": _text(s.get("gravite")), "trigger": _text(s.get("declencheur"))}
                     for s in (risk.get("scenarios_baisse") or [])[:MAX_ITEMS] if isinstance(s, dict) and _text(s.get("titre"))],
        "limits": [_text(v) for v in (decision.get("limites") or [])[:MAX_ITEMS] if _text(v)],
        "news": {
            "available": bool(news.get("disponible")) and bool(reading),
            "sentiment": _text(reading.get("sentiment")),
            "score": _number(reading.get("score_sentiment")),
            "summary": _text(reading.get("resume")),
            "headlines": news.get("n_titres") if isinstance(news.get("n_titres"), int) else None,
            "catalysts": [{"title": _text(c.get("titre")), "impact": _text(c.get("impact")), "when": _text(c.get("echeance")),
                           "text": _text(c.get("description"))}
                          for c in (reading.get("catalyseurs") or [])[:MAX_ITEMS] if isinstance(c, dict) and _text(c.get("titre"))],
        },
        "accounts": _accounts(stored.get("fundamentals") if isinstance(stored.get("fundamentals"), dict) else {}),
        "models": _load(row.get("models")),
        "level": _text(request.get("level")), "level_reason": _text(request.get("reason")), "question": _text(request.get("question")),
    }
