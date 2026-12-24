"""Résumé de marché : un court texte écrit par un petit modèle à partir des chiffres du catalogue.

Un seul appel par reconstruction du catalogue (toutes les trois heures environ), pour tous les actifs à la
fois : quelques millièmes de dollar par jour. Le modèle ne reçoit que des chiffres calculés ici et n'a le
droit d'en citer aucun autre : après sa réponse, chaque nombre du texte est recherché dans les chiffres
fournis. S'il en manque un seul, le texte est écarté et remplacé par un résumé écrit par le code. Sans
clé de modèle, ou en cas de panne, c'est aussi ce résumé de secours qui s'affiche.

Le résumé décrit ce qui s'est passé (hausses, baisses, agitation). Il ne prévoit rien : la validation du
projet a montré qu'aucune méthode testée ne prédit le sens des cours.
"""

from __future__ import annotations

import logging
import re
import statistics
from datetime import datetime, timezone

from pydantic import BaseModel

from config import Settings, get_settings

log = logging.getLogger(__name__)

# Nombres qui désignent une durée ou une règle, pas une mesure : toujours permis dans le texte.
ALLOWED = {"1", "2", "3", "4", "5", "6", "10", "12", "50", "80", "200"}
MAX_CHARS = 700


class Resume(BaseModel):
    """Réponse attendue du modèle."""

    titre: str  # une ligne, sans chiffre
    resume: str  # trois à cinq phrases
    points: list[str]  # deux à quatre constats courts


SYSTEM_PROMPT = """Tu rédiges le « résumé du marché » d'un outil personnel de suivi d'investissements, pour un \
particulier qui n'est pas un professionnel de la finance. On te donne des chiffres calculés sur un catalogue \
d'actions, de fonds indiciels, d'indices, de cryptos et de matières premières.

Écris :
- `titre` : une ligne qui dit l'essentiel, sans chiffre.
- `resume` : trois à cinq phrases simples. Ce qui a monté ou baissé sur la séance et sur un mois, quelles \
catégories se distinguent, et où l'agitation est forte (part des actifs en régime « crise » ou « tendu »).
- `points` : deux à quatre constats courts, chacun appuyé sur un chiffre fourni.

Règles strictes :
- N'utilise QUE les chiffres du bloc `<chiffres>`, recopiés exactement comme ils sont écrits (même virgule, \
même arrondi). Aucun calcul, aucune addition, aucun autre nombre. Un texte qui cite un nombre absent du bloc \
est rejeté automatiquement.
- Aucune prévision, aucun conseil d'achat ou de vente, aucune explication des causes (tu ne connais pas \
l'actualité) : tu décris ce que montrent les chiffres. « Risque » signifie ici agitation mesurée, pas pronostic.
- Mots de tous les jours : « agitation » plutôt que « volatilité », « baisse » plutôt que « correction ».
- Nomme les actifs par leur nom, tel qu'il est écrit.

Réponds en français."""


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:+.1f} %".replace(".", ",").replace("-", "−")


def facts(listing: dict) -> dict:
    """Chiffres du résumé, calculés sur les lignes du catalogue."""
    rows = [r for r in listing.get("assets", []) if r.get("day_pct") is not None]
    details = listing.get("details") or {}

    def median(values: list[float]) -> float | None:
        values = [v for v in values if v is not None]
        return round(statistics.median(values), 1) if values else None

    categories = []
    for name in listing.get("categories", []):
        own = [r for r in rows if r.get("category") == name]
        if len(own) < 3:
            continue
        regimes = [r.get("regime") for r in own if r.get("regime")]
        categories.append({"name": name, "count": len(own), "day": median([r["day_pct"] for r in own]),
                           "month": median([r.get("month_pct") for r in own]), "year": median([r.get("year_pct") for r in own]),
                           "crisis_pct": round(100 * regimes.count("crise") / len(regimes)) if regimes else None})
    regimes = [r.get("regime") for r in rows if r.get("regime")]
    above = [d["trend"]["sma200_pct"] > 0 for d in details.values() if (d.get("trend") or {}).get("sma200_pct") is not None]
    ranked = sorted(rows, key=lambda r: r["day_pct"])
    return {
        "count": len(rows), "up_pct": round(100 * sum(r["day_pct"] > 0 for r in rows) / len(rows)) if rows else None,
        "day": median([r["day_pct"] for r in rows]), "month": median([r.get("month_pct") for r in rows]),
        "regimes": {name: round(100 * regimes.count(name) / len(regimes)) for name in ("calme", "tendu", "crise")} if regimes else {},
        "above_200_pct": round(100 * sum(above) / len(above)) if above else None,
        "categories": categories,
        "top": [{"name": r["name"], "day": r["day_pct"]} for r in reversed(ranked[-3:])],
        "bottom": [{"name": r["name"], "day": r["day_pct"]} for r in ranked[:3]],
    }


def facts_text(f: dict) -> str:
    """Les chiffres tels qu'ils sont donnés au modèle (et tels qu'il doit les recopier)."""
    lines = [f"Actifs suivis : {f['count']}. En hausse sur la séance : {f['up_pct']} % des actifs. "
             f"Variation médiane : {_pct(f['day'])} sur la séance, {_pct(f['month'])} sur un mois."]
    if f["regimes"]:
        lines.append(f"Agitation : {f['regimes']['calme']} % des actifs en régime calme, {f['regimes']['tendu']} % en régime tendu, "
                     f"{f['regimes']['crise']} % en régime de crise.")
    if f["above_200_pct"] is not None:
        lines.append(f"Tendance de fond : {f['above_200_pct']} % des actifs au-dessus de leur moyenne de 200 séances.")
    lines.append("Par catégorie (variation médiane) :")
    for c in f["categories"]:
        crisis = f", {c['crisis_pct']} % en régime de crise" if c["crisis_pct"] is not None else ""
        lines.append(f"- {c['name']} ({c['count']} actifs) : séance {_pct(c['day'])}, un mois {_pct(c['month'])}, un an {_pct(c['year'])}{crisis}.")
    lines.append("Plus fortes hausses de la séance : " + " ; ".join(f"{t['name']} {_pct(t['day'])}" for t in f["top"]) + ".")
    lines.append("Plus fortes baisses de la séance : " + " ; ".join(f"{t['name']} {_pct(t['day'])}" for t in f["bottom"]) + ".")
    return "\n".join(lines)


def _numbers(text: str) -> set[str]:
    """Nombres d'un texte, sous une forme comparable (signe typographique et espaces retirés)."""
    return {n.replace(".", ",") for n in re.findall(r"\d+(?:[.,]\d+)?", text.replace("\u202f", "").replace("\u00a0", ""))}


def unverified(text: str, source: str) -> list[str]:
    """Nombres du texte qui ne figurent pas dans les chiffres fournis."""
    return sorted(_numbers(text) - _numbers(source) - ALLOWED)


def fallback(f: dict) -> dict:
    """Résumé écrit par le code, sans modèle."""
    direction = "en hausse" if (f["day"] or 0) > 0 else "en baisse" if (f["day"] or 0) < 0 else "stable"
    sentences = [f"Sur les {f['count']} actifs suivis, {f['up_pct']} % ont monté sur la dernière séance ; la variation médiane est de {_pct(f['day'])}.",
                 f"Sur un mois, la variation médiane est de {_pct(f['month'])}."]
    if f["regimes"]:
        sentences.append(f"{f['regimes']['crise']} % des actifs sont en régime de crise et {f['regimes']['tendu']} % en régime tendu.")
    points = []
    ordered = sorted([c for c in f["categories"] if c["day"] is not None], key=lambda c: c["day"])
    if ordered:
        points.append(f"Catégorie la plus forte sur la séance : {ordered[-1]['name']} ({_pct(ordered[-1]['day'])}).")
        points.append(f"Catégorie la plus faible sur la séance : {ordered[0]['name']} ({_pct(ordered[0]['day'])}).")
    if f["top"]:
        points.append(f"Plus forte hausse : {f['top'][0]['name']} ({_pct(f['top'][0]['day'])}) ; plus forte baisse : {f['bottom'][0]['name']} ({_pct(f['bottom'][0]['day'])}).")
    return {"titre": f"Marché {direction} sur la séance", "resume": " ".join(sentences), "points": points}


def _plain(text: str, limit: int = MAX_CHARS) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[<>`*_#|]", " ", text or "")).strip()[:limit]


def build(listing: dict, settings: Settings | None = None, ask=None, now: datetime | None = None) -> dict:
    """Résumé du marché pour ce catalogue.

    Returns:
        {"titre", "resume", "points", "source" ("modèle" ou "calcul"), "model", "generated_at", "catalogue_at",
        "note" (pourquoi le résumé du modèle a été écarté, le cas échéant)}.
    """
    settings = settings or get_settings()
    f = facts(listing)
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
    base = {"generated_at": stamp, "catalogue_at": listing.get("generated_at"), "model": None, "note": ""}
    if not f["count"]:
        return {**base, "titre": "Catalogue vide", "resume": "Aucun cours n'a pu être lu pour l'instant.", "points": [], "source": "calcul"}
    written = {**base, **fallback(f), "source": "calcul"}
    if not settings.has_llm_key("veille"):
        return written
    source = facts_text(f)
    try:
        if ask is None:
            from agents.llm_client import call_structured as ask
        answer: Resume = ask("veille", SYSTEM_PROMPT, f"<chiffres>\n{source}\n</chiffres>", Resume, settings)
    except Exception as exc:  # panne de modèle ou toute autre : le résumé de secours s'affiche
        log.warning("résumé de marché : modèle indisponible (%s)", type(exc).__name__)
        return {**written, "note": "Le modèle n'a pas répondu : résumé écrit par le calcul."}
    text = {"titre": _plain(answer.titre, 120), "resume": _plain(answer.resume), "points": [_plain(p, 220) for p in answer.points[:4] if _plain(p)]}
    missing = unverified(" ".join([text["titre"], text["resume"], *text["points"]]), source)
    if missing or not text["resume"]:
        log.warning("résumé de marché écarté : nombres absents des chiffres fournis (%s)", ", ".join(missing[:6]))
        return {**written, "note": "Le texte du modèle citait un chiffre absent des données : il a été écarté au profit du calcul."}
    return {**base, **text, "source": "modèle", "model": settings.model_for("veille")}
