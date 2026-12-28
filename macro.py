"""Conditions macroéconomiques, lues à leur source officielle d'origine : BCE, Eurostat, Réserve fédérale.

Pourquoi : le contexte macro des analyses reposait sur des titres de presse. Ces organismes publient gratuitement
leurs chiffres, sans compte ni clé : ils donnent des chiffres datés au lieu d'impressions, et une seconde
source pour l'euro-dollar que la page tire de Yahoo.

Conditions d'utilisation, lues en entier le 28 décembre 2026 avant d'écrire ce module :
- BCE (www.ecb.europa.eu, « Disclaimer & copyright ») : usage libre ; citer la BCE comme source ; reproduire les
  chiffres exactement ; signaler toute modification.
- Eurostat (« Copyright notice and free re-use of data ») : réutilisation autorisée, commerciale ou non, à
  condition de citer la source ; signaler toute modification ; Eurostat ne répond pas de l'usage fait.
- Conseil des gouverneurs de la Réserve fédérale (www.federalreserve.gov, « Disclaimer ») : informations du
  domaine public, copiables et diffusables sans autorisation ; citer le Conseil comme source.
Aucune de ces trois conditions ne restreint la mise en cache ni l'usage avec un modèle.

Sources écartées, à ne pas rebrancher sans relire leurs conditions :
- FRED (Fed de Saint-Louis) : interdit la mise en cache, la fourniture d'une copie stockée à un tiers, et l'usage
  de son API « in connection with the development or training of any software program or system or machine
  learning, including large language models » ;
- Fed de Chicago (indice des conditions financières) : republication interdite sans accord écrit ;
- Bureau américain des statistiques du travail (inflation et chômage américains) : conditions non lues, le site
  refusant la lecture automatique depuis l'environnement de développement.

Garde-fous :
- facultatif : MACRO=0 arrête tout ; une panne laisse la page se publier sans ce bloc ;
- chaque source est lue séparément : une source en échec est simplement absente, les autres restent ;
- chaque chiffre porte sa date et sa source, et il est repris tel que publié ; le seul chiffre calculé par l'outil
  (l'écart entre deux taux américains) est signalé comme tel ;
- les lectures en clair (« courbe des taux inversée ») sont des règles fixes écrites ici, pas un jugement de
  modèle ni l'avis des organismes cités ; elles décrivent une situation, elles ne prévoient rien ;
- cinq requêtes toutes les six heures au plus, sous un nom de client explicite.
"""

from __future__ import annotations

import csv
import html
import io
import json
import logging
import re
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

log = logging.getLogger(__name__)

REFRESH = timedelta(hours=6)
TIMEOUT = 40
RETRY_WAIT = 3   # secondes avant le second et dernier essai d'une source
USER_AGENT = "tableau-de-bord-personnel/1.0 (lecture de series publiques, quelques requetes par jour)"
CHECK_TOLERANCE_PCT = 1.5   # écart toléré entre le cours de référence de la BCE et Yahoo pour une même date
INFLATION_TARGET = 2.0
STALE_DAYS = {"jour": 10, "semaine": 21, "mois": 110}   # au-delà, le dernier chiffre est signalé comme ancien

FED = "Conseil des gouverneurs de la Réserve fédérale"
BCE = "Banque centrale européenne"
EUROSTAT = "Eurostat"

FED_DOWNLOAD = "https://www.federalreserve.gov/datadownload/Output.aspx"
FED_PACKAGES = {  # jeux de données de la publication H.15 (taux d'intérêt)
    "weekly": "8e83f7f17c5cea4d190d85ae6737639f",     # taux effectif des fonds fédéraux, moyennes hebdomadaires
    "treasury": "bf17364827e38702b42a58cf8eaa3f78",   # rendements des emprunts d'État américains, quotidiens
}
ECB_RATES_URL = "https://www.ecb.europa.eu/stats/policy_and_exchange_rates/key_ecb_interest_rates/html/index.en.html"
ECB_FX_URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip"
EUROSTAT_URL = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/prc_hicp_minr"
EUROSTAT_PARAMS = {"format": "JSON", "lang": "EN", "geo": "EA", "unit": "RCH_A", "coicop18": "TOTAL", "lastTimePeriod": "14"}

MONTHS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre"]
SHORT = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."]
ENGLISH = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}


def _day_text(iso: str) -> str:
    d = datetime.strptime(iso, "%Y-%m-%d")
    return f"{d.day}{'er' if d.day == 1 else ''} {SHORT[d.month - 1]} {d.year}"


def _fetch(url: str, get=None, params: dict | None = None):
    response = (get or requests.get)(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT)
    if response.status_code != 200:
        raise RuntimeError(f"HTTP {response.status_code}")
    return response


def _at_or_before(observations: list[tuple[str, float]], day: str) -> float | None:
    """Valeur en vigueur à une date : la plus récente observation qui ne lui est pas postérieure."""
    return next((value for date, value in observations if date <= day), None)


def _series(sid: str, label: str, unit: str, pace: str, source: str, observations: list[tuple[str, float]], now: datetime,
            when: str, check: str | None = None, computed: bool = False) -> dict:
    """Une série prête à afficher, à partir d'observations rangées de la plus récente à la plus ancienne."""
    date, value = observations[0]
    day = datetime.strptime(date, "%Y-%m-%d")
    limit = STALE_DAYS.get(pace)
    return {"id": sid, "label": label, "unit": unit, "pace": pace, "source": source, "value": round(value, 4), "date": date, "when": when,
            "month_ago": _at_or_before(observations, (day - timedelta(days=30)).strftime("%Y-%m-%d")),
            "year_ago": _at_or_before(observations, (day - timedelta(days=365)).strftime("%Y-%m-%d")),
            "stale": bool(limit) and (now.replace(tzinfo=None) - day).days > limit, "check": check, "computed": computed}


# ------------------------------------------------------------------ Réserve fédérale (publication H.15)
def _fed_table(package: str, observations: int, get=None) -> tuple[dict[str, int], list[list[str]]]:
    """Fichier d'un jeu de données H.15 : colonnes repérées par leur identifiant officiel, puis lignes de données."""
    response = _fetch(FED_DOWNLOAD, get, {"rel": "H15", "series": FED_PACKAGES[package], "lastobs": str(observations), "from": "", "to": "",
                                          "filetype": "csv", "label": "include", "layout": "seriescolumn"})
    rows = list(csv.reader(io.StringIO(response.text)))
    ids = next(row for row in rows if row and row[0].strip().lower().startswith("unique identifier"))
    columns = {cell.strip().split("/")[-1]: index for index, cell in enumerate(ids) if index}
    return columns, [row for row in rows if row and re.fullmatch(r"\d{4}-\d{2}-\d{2}", row[0].strip())]


def _column(rows: list[list[str]], index: int) -> list[tuple[str, float]]:
    out = []
    for row in rows:
        try:
            out.append((row[0].strip(), float(row[index])))
        except (IndexError, ValueError):   # « ND » les jours fériés
            continue
    return sorted(out, reverse=True)


def _fed_funds(now: datetime, get=None) -> list[dict]:
    columns, rows = _fed_table("weekly", 60, get)
    observations = _column(rows, columns["RIFSPFF_N.WW"])
    return [_series("FED", "Taux directeur américain (taux effectif des fonds fédéraux)", "%", "semaine", FED, observations, now,
                    "moyenne de la semaine close le " + _day_text(observations[0][0]))]


def _fed_treasury(now: datetime, get=None) -> list[dict]:
    columns, rows = _fed_table("treasury", 290, get)
    ten, two = _column(rows, columns["RIFLGFCY10_N.B"]), dict(_column(rows, columns["RIFLGFCY02_N.B"]))
    curve = [(date, round(value - two[date], 4)) for date, value in ten if date in two]
    out = [_series("US10", "Taux américain à 10 ans", "%", "jour", FED, ten, now, "au " + _day_text(ten[0][0]))]
    if curve:
        out.append(_series("COURBE", "Courbe des taux américaine (10 ans moins 2 ans)", "pt", "jour", FED, curve, now,
                           "au " + _day_text(curve[0][0]) + " · calculé par l'outil", computed=True))
    return out


# ------------------------------------------------------------------ Banque centrale européenne
def _ecb_rate(now: datetime, get=None) -> list[dict]:
    """Taux de la facilité de dépôt : tableau des décisions publié sur le site de la BCE."""
    table = re.search(r"<table.*?</table>", _fetch(ECB_RATES_URL, get).text, re.S)
    observations, year = [], None
    for row in re.findall(r"<tr.*?</tr>", table.group(0) if table else "", re.S):
        cells = [re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", cell))).strip() for cell in re.findall(r"<t[hd].*?</t[hd]>", row, re.S)]
        if len(cells) < 3:
            continue
        if re.fullmatch(r"\d{4}", cells[0]):
            year = int(cells[0])
        day = re.fullmatch(r"(\d{1,2}) ([A-Za-z]{3})[a-z]*\.?", cells[1])
        try:
            if year and day:
                observations.append((f"{year:04d}-{ENGLISH[day.group(2).lower()]:02d}-{int(day.group(1)):02d}", float(cells[2].replace("−", "-"))))
        except (KeyError, ValueError):
            continue
    observations.sort(reverse=True)
    observations = [o for o in observations if o[0] <= now.strftime("%Y-%m-%d")] or observations   # une décision annoncée mais pas encore en vigueur
    current = observations[0]
    today = [(now.strftime("%Y-%m-%d"), current[1])] + observations   # le taux en vigueur aujourd'hui, comparé à celui d'il y a un an
    series = _series("BCE", "Taux de dépôt de la BCE", "%", "décision", BCE, today, now, "en vigueur depuis le " + _day_text(current[0]))
    series["date"] = current[0]
    return [series]


def _ecb_fx(now: datetime, get=None) -> list[dict]:
    """Cours de référence de l'euro en dollars : historique publié par la BCE."""
    with zipfile.ZipFile(io.BytesIO(_fetch(ECB_FX_URL, get).content)) as archive:
        text = archive.read(archive.namelist()[0]).decode("utf-8", "replace")
    observations = []
    for row in csv.DictReader(io.StringIO(text)):
        try:
            observations.append((row["Date"].strip(), float(row["USD"])))
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        if len(observations) > 400:
            break
    observations.sort(reverse=True)
    return [_series("EURUSD", "Euro en dollars (cours de référence de la BCE)", "", "jour", BCE, observations, now,
                    "au " + _day_text(observations[0][0]), check="EURUSD=X")]


# ------------------------------------------------------------------ Eurostat
def _eurostat_inflation(now: datetime, get=None) -> list[dict]:
    data = _fetch(EUROSTAT_URL, get, EUROSTAT_PARAMS).json()
    months = {index: month for month, index in data["dimension"]["time"]["category"]["index"].items()}
    observations = sorted(((months[int(i)] + "-01", float(v)) for i, v in data["value"].items() if v is not None), reverse=True)
    month = datetime.strptime(observations[0][0], "%Y-%m-%d")
    return [_series("INFL_EZ", "Inflation en zone euro sur un an", "%", "mois", EUROSTAT, observations, now, f"{MONTHS[month.month - 1]} {month.year}")]


READERS = [("Réserve fédérale, taux directeur", _fed_funds), ("BCE, taux de dépôt", _ecb_rate), ("Réserve fédérale, taux longs", _fed_treasury),
           ("Eurostat, inflation", _eurostat_inflation), ("BCE, euro-dollar", _ecb_fx)]


def read(now: datetime | None = None, get=None) -> dict:
    """Lit toutes les sources. Une source en échec est notée et laissée de côté.

    Returns:
        {"generated_at", "series": [{id, label, unit, pace, source, value, date, when, month_ago, year_ago, stale}], "failed": [noms]}
    """
    now = now or datetime.now(timezone.utc)
    out = {"generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "series": [], "failed": []}
    for name, reader in READERS:
        for attempt in (1, 2):   # ces sites répondent parfois de travers une fois : un second essai, pas plus
            try:
                out["series"].extend(reader(now, get))
                break
            except Exception as exc:
                log.warning("macro : %s illisible (%s), essai %d", name, type(exc).__name__, attempt)
                if attempt == 2:
                    out["failed"].append(name)
                else:
                    time.sleep(RETRY_WAIT)
    return out


def readings(series: list[dict]) -> list[str]:
    """Lectures en clair, par des règles fixes. Elles décrivent la situation ; elles ne prévoient rien."""
    by = {s["id"]: s for s in series if not s.get("stale")}
    fr = lambda v, d=2: f"{v:.{d}f}".replace(".", ",")  # noqa: E731
    out = []
    curve = by.get("COURBE")
    if curve:
        out.append(f"Courbe des taux américaine inversée ({fr(curve['value'])} point) : les taux à 2 ans dépassent les taux à 10 ans, ce qui a souvent précédé un ralentissement."
                   if curve["value"] < 0 else f"Courbe des taux américaine normale : le taux à 10 ans dépasse le taux à 2 ans de {fr(curve['value'])} point.")
    inflation = by.get("INFL_EZ")
    if inflation:
        v = inflation["value"]
        where = ("nettement au-dessus de" if v > INFLATION_TARGET + 1 else "au-dessus de" if v > INFLATION_TARGET + 0.2
                 else "proche de" if v >= INFLATION_TARGET - 0.5 else "sous")
        out.append(f"Inflation en zone euro : {fr(v, 1)} % sur un an, {where} la cible de {fr(INFLATION_TARGET, 0)} % de la BCE.")
    for sid, name in (("FED", "Le taux directeur américain"), ("BCE", "Le taux de dépôt de la BCE")):
        rate = by.get(sid)
        if rate and rate.get("year_ago") is not None and abs(rate["value"] - rate["year_ago"]) >= 0.2:
            move = rate["value"] - rate["year_ago"]
            out.append(f"{name} a {'augmenté' if move > 0 else 'baissé'} de {fr(abs(move))} point en un an (de {fr(rate['year_ago'])} % à {fr(rate['value'])} %).")
    return out


def cross_check(series: list[dict], listing: dict | None) -> list[dict]:
    """Compare, à la même date, l'euro-dollar de la BCE à celui du catalogue (Yahoo)."""
    details = (listing or {}).get("details") or {}
    out = []
    for item in series:
        sheet = details.get(item.get("check") or "")
        if not sheet:
            continue
        other = dict(zip(sheet.get("dates") or [], sheet.get("history") or [])).get(item["date"])
        if not isinstance(other, (int, float)) or not other or not item["value"]:
            continue
        gap = abs(other / item["value"] - 1) * 100
        out.append({"label": item["label"], "date": item["date"], "official": item["value"], "yahoo": round(float(other), 4),
                    "gap_pct": round(gap, 2), "agree": gap <= CHECK_TOLERANCE_PCT})
    return out


def load_state(path: Path | str | None) -> dict | None:
    if not path:
        return None
    try:
        state = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    ok = isinstance(state, dict) and isinstance(state.get("series"), list) and isinstance(state.get("generated_at"), str)
    return state if ok and all(isinstance(s, dict) and "source" in s and "when" in s for s in state["series"]) else None


def refresh(previous: dict | None = None, now: datetime | None = None, get=None) -> dict:
    """État à jour : relit les sources si la dernière lecture a plus de six heures, sinon garde la précédente.
    Une source en échec garde ses chiffres de la lecture précédente, et c'est dit."""
    now = now or datetime.now(timezone.utc)
    if previous:
        try:
            last = datetime.strptime(previous["generated_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            if now - last < REFRESH and previous.get("series"):
                return previous
        except ValueError:
            pass
    fresh = read(now, get)
    if previous and previous.get("series") and fresh["failed"]:
        have = {s["id"] for s in fresh["series"]}
        kept = [s for s in previous["series"] if s["id"] not in have]
        if kept:
            order = {s["id"]: i for i, s in enumerate(previous["series"])}
            fresh["series"] = sorted(fresh["series"] + kept, key=lambda s: order.get(s["id"], 99))
            fresh["note"] = "Source non lue cette fois-ci (" + ", ".join(fresh["failed"]) + ") : chiffres de la lecture précédente."
    return fresh


def public_view(state: dict | None, listing: dict | None = None) -> dict | None:
    """Ce que la page affiche, ou None s'il n'y a aucun chiffre."""
    if not state or not state.get("series"):
        return None
    sources = list(dict.fromkeys(s["source"] for s in state["series"]))
    return {"generated_at": state["generated_at"], "series": [{k: v for k, v in s.items() if k != "check"} for s in state["series"]],
            "readings": readings(state["series"]), "checks": cross_check(state["series"], listing),
            "failed": state.get("failed") or [], "note": state.get("note") or "", "sources": sources,
            "notice": "Sources : " + ", ".join(sources) + ". Chiffres repris tels que publiés ; la courbe des taux est calculée par l'outil. "
                      "Les lectures sont celles de l'outil : ces organismes ne les ont ni produites ni approuvées, et ne répondent pas de l'usage fait de leurs données."}


def facts_text(state: dict | None) -> str:
    """Les chiffres, tels qu'ils sont transmis à l'analyste des actualités (bloc <macro>)."""
    if not state or not state.get("series"):
        return ""
    lines = []
    for s in state["series"]:
        unit = (" " + s["unit"]) if s["unit"] else ""
        past = "".join(f", {label} : {value:g}{unit}" for label, value in (("un mois avant", s.get("month_ago")), ("un an avant", s.get("year_ago"))) if value is not None)
        lines.append(f"{s['label']} : {s['value']:g}{unit}, {s['when']} (source : {s['source']}){past}{' (chiffre ancien)' if s.get('stale') else ''}")
    return "\n".join(lines + ["Lecture de l'outil : " + r for r in readings(state["series"])])
