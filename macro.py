"""Conditions macroéconomiques, lues dans des chiffres officiels (FRED, banque de réserve fédérale de Saint-Louis).

ÉTAT : DÉSACTIVÉ, jamais exécuté contre le vrai service. Les automatisations ne transmettent aucune clé.
Les conditions d'utilisation de FRED (API Terms of Use et Legal Notices, lues en entier le 28 décembre 2026)
interdisent, sans accord écrit préalable de la banque :
- de stocker, mettre en cache ou archiver ses données, d'en fournir une copie stockée à un tiers, de les
  intégrer à une base ou à une compilation (interdiction « l » de l'API) : or ce module garde les chiffres
  six heures et les publie dans data.json, sur une page publique ;
- d'utiliser l'API « in connection with the development or training of any software program or system or
  machine learning, including large language models, generative artificial intelligence » (interdiction
  « k ») : or ce module transmet les chiffres à l'analyste des actualités et à l'assistant.
Elles imposent aussi une mention (« This product uses the FRED® API but is not endorsed or certified by the
Federal Reserve Bank of St. Louis. ») et la citation de la source. Le code est gardé parce que sa structure
(séries datées, règles de lecture, contrôle croisé, bloc de la page) resservira avec les sources d'origine
(BCE, Eurostat, Trésor et statistiques américaines), si leurs conditions le permettent.

Pourquoi : le contexte macro des analyses reposait sur des titres de presse. FRED publie gratuitement les
séries officielles (taux directeurs, taux longs, inflation, chômage, conditions financières).
Elles donnent des chiffres datés au lieu d'impressions, et une seconde source pour un repère que la page
tire de Yahoo (l'euro-dollar).

Garde-fous :
- facultatif : sans clé (secret FRED_API), rien ne change ;
- chaque série est lue séparément : une série en échec est simplement absente, les autres restent ;
- chaque chiffre porte sa date ; rien n'est interpolé ni complété ;
- les lectures en clair (« courbe des taux inversée », « inflation au-dessus de la cible ») sont des règles
  fixes écrites ici, pas un jugement de modèle ; elles décrivent une situation, elles ne prévoient rien ;
- la clé voyage dans l'adresse des requêtes : aucune adresse ni erreur brute n'est journalisée ;
- la page ne relit FRED que toutes les six heures : ces séries changent au plus une fois par jour.
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

log = logging.getLogger(__name__)

API_URL = "https://api.stlouisfed.org/fred/series/observations"
KEY_NAMES = ("FRED_API", "FRED_API_KEY")
KEY_PATTERN = re.compile(r"(?<![0-9a-z])[0-9a-z]{32}(?![0-9a-z])")   # clé FRED : 32 lettres minuscules et chiffres
REFRESH = timedelta(hours=6)
TIMEOUT = 25
LOOKBACK_DAYS = 420          # assez pour comparer à il y a un an
STALE_DAYS = {"jour": 10, "semaine": 21, "mois": 75}   # au-delà, le dernier chiffre est signalé comme ancien

# identifiant FRED, libellé, unité, rythme de publication, transformation éventuelle, repère Yahoo de comparaison.
# Uniquement des séries d'organismes publics (Fed, BCE, Eurostat, statistiques américaines) : la page est publique,
# et les séries de sociétés privées diffusées par FRED (prime de risque d'ICE, VIX du CBOE) ont des restrictions
# de rediffusion. Ne pas en ajouter sans avoir lu la notice de la série.
SERIES = [
    {"id": "DFF", "label": "Taux directeur américain (Fed)", "unit": "%", "pace": "jour"},
    {"id": "ECBDFR", "label": "Taux de dépôt de la BCE", "unit": "%", "pace": "jour"},
    {"id": "DGS10", "label": "Taux américain à 10 ans", "unit": "%", "pace": "jour"},
    {"id": "T10Y2Y", "label": "Courbe des taux américaine (10 ans moins 2 ans)", "unit": "pt", "pace": "jour"},
    {"id": "CPIAUCSL", "label": "Inflation américaine sur un an", "unit": "%", "pace": "mois", "units": "pc1"},
    {"id": "CP0000EZ19M086NEST", "label": "Inflation en zone euro sur un an", "unit": "%", "pace": "mois", "units": "pc1"},
    {"id": "UNRATE", "label": "Chômage américain", "unit": "%", "pace": "mois"},
    {"id": "NFCI", "label": "Conditions financières (indice de la Fed de Chicago)", "unit": "", "pace": "semaine"},
    {"id": "DEXUSEU", "label": "Euro en dollars", "unit": "", "pace": "jour", "check": "EURUSD=X"},
]
INFLATION_TARGET = 2.0
CHECK_TOLERANCE_PCT = 1.5   # écart toléré entre FRED et Yahoo pour une même date


def key() -> str:
    """Clé FRED, lue dans l'environnement (jamais dans le code). Masquée dans les journaux de GitHub."""
    for name in KEY_NAMES:
        found = KEY_PATTERN.search(os.environ.get(name, "").lower())
        if found:
            if os.environ.get("GITHUB_ACTIONS") == "true":
                print(f"::add-mask::{found.group(0)}", flush=True)
            return found.group(0)
    return ""


def _observations(series: dict, secret: str, now: datetime, get=None) -> list[tuple[str, float]]:
    """Observations d'une série, de la plus récente à la plus ancienne, valeurs manquantes écartées."""
    params = {"series_id": series["id"], "api_key": secret, "file_type": "json", "sort_order": "desc",
              "observation_start": (now - timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")}
    if series.get("units"):
        params["units"] = series["units"]
    response = (get or requests.get)(API_URL, params=params, timeout=TIMEOUT)
    if response.status_code != 200:
        raise RuntimeError(f"HTTP {response.status_code}")
    out = []
    for row in response.json().get("observations", []):
        try:
            out.append((str(row["date"]), float(row["value"])))
        except (KeyError, TypeError, ValueError):   # FRED écrit « . » quand la valeur manque
            continue
    return out


def _at_or_before(observations: list[tuple[str, float]], day: str) -> float | None:
    return next((value for date, value in observations if date <= day), None)


def read(now: datetime | None = None, get=None) -> dict:
    """Lit toutes les séries. Une série en échec est notée et laissée de côté.

    Returns:
        {"generated_at", "series": [{id, label, unit, pace, value, date, month_ago, year_ago, stale}], "failed": [ids]}
    """
    now = now or datetime.now(timezone.utc)
    secret = key()
    out = {"generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "series": [], "failed": []}
    if not secret:
        return out
    for series in SERIES:
        try:
            observations = _observations(series, secret, now, get)
        except Exception as exc:   # jamais l'erreur brute : elle peut contenir l'adresse, donc la clé
            log.warning("macro : série %s illisible (%s)", series["id"], type(exc).__name__)
            out["failed"].append(series["id"])
            continue
        if not observations:
            out["failed"].append(series["id"])
            continue
        date, value = observations[0]
        day = datetime.strptime(date, "%Y-%m-%d")
        out["series"].append({
            "id": series["id"], "label": series["label"], "unit": series["unit"], "pace": series["pace"],
            "value": round(value, 4), "date": date, "check": series.get("check"),
            "month_ago": _at_or_before(observations, (day - timedelta(days=30)).strftime("%Y-%m-%d")),
            "year_ago": _at_or_before(observations, (day - timedelta(days=365)).strftime("%Y-%m-%d")),
            "stale": (now.replace(tzinfo=None) - day).days > STALE_DAYS[series["pace"]],
        })
    return out


def readings(series: list[dict]) -> list[str]:
    """Lectures en clair, par des règles fixes. Elles décrivent la situation ; elles ne prévoient rien."""
    by = {s["id"]: s for s in series if not s.get("stale")}
    fr = lambda v, d=2: f"{v:.{d}f}".replace(".", ",")  # noqa: E731
    out = []
    curve = by.get("T10Y2Y")
    if curve:
        out.append(f"Courbe des taux inversée ({fr(curve['value'])} point) : les taux courts dépassent les taux longs, ce qui a souvent précédé un ralentissement."
                   if curve["value"] < 0 else f"Courbe des taux normale : les taux longs dépassent les taux courts de {fr(curve['value'])} point.")
    for sid, zone in (("CPIAUCSL", "aux États-Unis"), ("CP0000EZ19M086NEST", "en zone euro")):
        inflation = by.get(sid)
        if inflation:
            v = inflation["value"]
            where = ("nettement au-dessus de" if v > INFLATION_TARGET + 1 else "au-dessus de" if v > INFLATION_TARGET + 0.2
                     else "proche de" if v >= INFLATION_TARGET - 0.5 else "sous")
            out.append(f"Inflation {zone} : {fr(v, 1)} % sur un an, {where} la cible de {fr(INFLATION_TARGET, 0)} % des banques centrales.")
    conditions = by.get("NFCI")
    if conditions:
        out.append(f"Conditions financières américaines {'plus tendues' if conditions['value'] > 0 else 'plus souples'} que leur moyenne historique (indice à {fr(conditions['value'])} ; zéro = la moyenne).")
    fed, ecb = by.get("DFF"), by.get("ECBDFR")
    for rate, name in ((fed, "La Fed"), (ecb, "La BCE")):
        if rate and rate.get("year_ago") is not None and abs(rate["value"] - rate["year_ago"]) >= 0.2:
            move = rate["value"] - rate["year_ago"]
            out.append(f"{name} a {'relevé' if move > 0 else 'abaissé'} son taux de {fr(abs(move))} point en un an (de {fr(rate['year_ago'])} % à {fr(rate['value'])} %).")
    return out


def cross_check(series: list[dict], listing: dict | None) -> list[dict]:
    """Compare, à la même date, l'euro-dollar de FRED à celui du catalogue (Yahoo)."""
    details = (listing or {}).get("details") or {}
    out = []
    for item in series:
        sheet = details.get(item.get("check") or "")
        if not sheet:
            continue
        other = dict(zip(sheet.get("dates") or [], sheet.get("history") or [])).get(item["date"])
        if not isinstance(other, (int, float)) or not other:
            continue
        gap = abs(other / item["value"] - 1) * 100 if item["value"] else None
        if gap is None:
            continue
        out.append({"label": item["label"], "date": item["date"], "fred": item["value"], "yahoo": round(float(other), 4),
                    "gap_pct": round(gap, 2), "agree": gap <= CHECK_TOLERANCE_PCT})
    return out


def load_state(path: Path | str | None) -> dict | None:
    if not path:
        return None
    try:
        state = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return state if isinstance(state, dict) and isinstance(state.get("series"), list) and isinstance(state.get("generated_at"), str) else None


def refresh(previous: dict | None = None, now: datetime | None = None, get=None) -> dict:
    """État à jour : relit FRED si la dernière lecture a plus de six heures, sinon garde la précédente.
    Une lecture entièrement en échec ne remplace jamais une lecture précédente qui avait des chiffres."""
    now = now or datetime.now(timezone.utc)
    if previous:
        try:
            last = datetime.strptime(previous["generated_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            if now - last < REFRESH and previous.get("series"):
                return previous
        except ValueError:
            pass
    fresh = read(now, get)
    if not fresh["series"] and previous and previous.get("series"):
        return {**previous, "note": "Dernière lecture de FRED en échec : chiffres de la lecture précédente."}
    return fresh


def public_view(state: dict | None, listing: dict | None = None) -> dict | None:
    """Ce que la page affiche, ou None s'il n'y a aucun chiffre."""
    if not state or not state.get("series"):
        return None
    return {"generated_at": state["generated_at"], "series": [{k: v for k, v in s.items() if k != "check"} for s in state["series"]],
            "readings": readings(state["series"]), "checks": cross_check(state["series"], listing),
            "failed": state.get("failed") or [], "note": state.get("note") or "", "source": "FRED, banque de réserve fédérale de Saint-Louis"}


def facts_text(state: dict | None) -> str:
    """Les chiffres, tels qu'ils sont transmis à l'analyste des actualités (bloc <macro>)."""
    if not state or not state.get("series"):
        return ""
    lines = []
    for s in state["series"]:
        unit = (" " + s["unit"]) if s["unit"] else ""
        past = "".join(f", {label} : {value:g}{unit}" for label, value in (("un mois avant", s.get("month_ago")), ("un an avant", s.get("year_ago"))) if value is not None)
        lines.append(f"{s['label']} : {s['value']:g}{unit} au {s['date']}{past}{' (chiffre ancien)' if s.get('stale') else ''}")
    return "\n".join(lines + ["Lecture : " + r for r in readings(state["series"])])
