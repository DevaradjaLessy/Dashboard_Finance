"""Lecture d'articles en entier, par le service Firecrawl, sous un plafond mensuel strict.

Pourquoi : l'analyste « actualités » ne lisait que des titres de presse. Pour une analyse payante, lire le
texte de quelques articles sur l'actif lui donne des faits au lieu de titres seuls.

Garde-fous :
- facultatif : sans clé (secret FIRECRAWL_API), rien ne change, l'analyse se fait sur les titres ;
- plafond mensuel de crédits (une page lue = un crédit) : 600 par défaut, réglable, et jamais plus de
  1 000 quelle que soit la valeur demandée. Chaque lecture est comptée avant d'être tentée, réussie ou non,
  pour que le plafond ne puisse pas être dépassé ;
- trois articles au plus par analyse ;
- une panne, un refus ou une page vide fait simplement retomber sur les titres ;
- un site dont les dernières lectures ont toutes échoué n'est plus tenté pendant le mois ;
- formule gratuite du service (1 000 crédits par mois, deux requêtes à la fois, débit limité) : une seule
  requête à la fois, uniquement de la lecture de page (un crédit ; la recherche, qui en coûte deux, n'est
  jamais utilisée), et arrêt immédiat pour l'analyse en cours si le service répond « trop de requêtes » ou
  « crédits épuisés » ;
- le texte lu est un contenu externe : il est transmis comme une donnée, coupé à une longueur fixe, jamais
  publié en entier sur la page (seuls le titre, la source et le lien le sont).
"""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime, timezone
from urllib.parse import urlparse

import requests

import database
from config import Settings, get_settings

log = logging.getLogger(__name__)

API_URL = "https://api.firecrawl.dev/v2/scrape"
HARD_CAP = 1000          # plafond absolu, demandé par l'utilisateur : jamais plus, quel que soit le réglage
DEFAULT_CAP = 600
MAX_PER_ANALYSIS = 3
MAX_CHARS = 3500         # longueur gardée par article
MIN_CHARS = 400          # en deçà, la page n'est pas un article (mur de consentement, redirection, erreur)
FAILURES_TO_SKIP_HOST = 4
TIMEOUT = 45
KEY_NAMES = ("FIRECRAWL_API", "FIRECRAWL_API_KEY")
KEY_PATTERN = re.compile(r"fc-[A-Za-z0-9_-]{16,}")

SCHEMA = """
CREATE TABLE IF NOT EXISTS web_reads (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    host       TEXT NOT NULL,      -- site lu
    purpose    TEXT NOT NULL,      -- pour quoi (actif analysé)
    ok         INTEGER NOT NULL,   -- 1 : un texte exploitable a été obtenu
    chars      INTEGER NOT NULL,
    credits    INTEGER NOT NULL
);
"""


class ServiceLimit(Exception):
    """Le service demande d'arrêter : débit limité (429) ou crédits épuisés (402)."""


def key() -> str:
    """Clé du service, lue dans l'environnement (jamais dans le code). Masquée dans les journaux de GitHub."""
    for name in KEY_NAMES:
        found = KEY_PATTERN.search(os.environ.get(name, ""))
        if found:
            if os.environ.get("GITHUB_ACTIONS") == "true":
                print(f"::add-mask::{found.group(0)}", flush=True)
            return found.group(0)
    return ""


def cap() -> int:
    """Plafond mensuel de crédits : la valeur réglée, bornée à 1 000."""
    try:
        wanted = int(float(os.environ.get("FIRECRAWL_MONTHLY_CREDITS", "") or DEFAULT_CAP))
    except ValueError:
        wanted = DEFAULT_CAP
    return max(0, min(wanted, HARD_CAP))


def _month(now: datetime) -> str:
    return now.strftime("%Y-%m-01T00:00:00")


def used(now: datetime | None = None, db_path=None) -> int:
    """Crédits comptés depuis le début du mois."""
    now = now or datetime.now(timezone.utc)
    try:
        with database.connect(db_path) as conn:
            conn.executescript(SCHEMA)
            row = conn.execute("SELECT COALESCE(SUM(credits), 0) AS n FROM web_reads WHERE created_at >= ?", (_month(now),)).fetchone()
        return int(row["n"] or 0)
    except Exception as exc:
        log.warning("lecture : compteur illisible (%s) : aucune lecture ne sera faite", type(exc).__name__)
        return HARD_CAP  # compteur illisible : on se comporte comme si le plafond était atteint


def _record(host: str, purpose: str, ok: bool, chars: int, db_path=None, now: datetime | None = None) -> int | None:
    now = now or datetime.now(timezone.utc)
    with database.connect(db_path) as conn:
        conn.executescript(SCHEMA)
        cursor = conn.execute("INSERT INTO web_reads (created_at, host, purpose, ok, chars, credits) VALUES (?, ?, ?, ?, ?, 1)",
                              (now.strftime("%Y-%m-%dT%H:%M:%S"), host[:80], purpose[:40], int(ok), int(chars)))
        return cursor.lastrowid


def _failing_hosts(now: datetime, db_path=None) -> set[str]:
    """Médias dont les dernières lectures du mois ont toutes échoué : inutile d'y dépenser d'autres crédits.
    L'adresse de Google Actualités, sous laquelle les premières lectures ont été rangées, n'est jamais écartée."""
    try:
        with database.connect(db_path) as conn:
            conn.executescript(SCHEMA)
            rows = conn.execute("SELECT host, ok FROM web_reads WHERE created_at >= ? ORDER BY id DESC", (_month(now),)).fetchall()
    except Exception:
        return set()
    recent: dict[str, list[int]] = {}
    for row in rows:
        recent.setdefault(row["host"], []).append(row["ok"])
    return {host for host, results in recent.items()
            if host != "news.google.com" and len(results) >= FAILURES_TO_SKIP_HOST and not any(results[:FAILURES_TO_SKIP_HOST])}


def available(settings: Settings | None = None, now: datetime | None = None) -> bool:
    settings = settings or get_settings()
    return bool(key()) and used(now, settings.db_path) < cap()


def clean(markdown: str) -> str:
    """Texte d'article ramené à l'essentiel : sans images, sans adresses de liens, sans lignes de navigation."""
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", markdown or "")
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    lines = [line.strip() for line in text.splitlines()]
    kept = [line for line in lines if len(line) >= 40 or line.startswith("#")]   # les lignes courtes sont des menus et des boutons
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def read(url: str, purpose: str, settings: Settings | None = None, post=None, now: datetime | None = None, site: str | None = None) -> str | None:
    """Lit une page et renvoie son texte, ou None. Un crédit est compté avant la tentative.

    `site` : nom du média, quand l'adresse ne le dit pas. Les liens d'actualité passent par Google Actualités,
    qui renvoie vers le journal : sans ce nom, toutes les lectures seraient rangées sous « news.google.com »,
    et quelques échecs sur des journaux différents feraient écarter toute la lecture pour le mois."""
    settings = settings or get_settings()
    now = now or datetime.now(timezone.utc)
    secret = key()
    address = urlparse(url).netloc.lower()
    host = (site or "").strip() or address
    if not secret or not url.startswith(("http://", "https://")) or not address:
        return None
    if used(now, settings.db_path) >= cap():
        return None
    try:
        row_id = _record(host, purpose, False, 0, settings.db_path, now)   # compté d'abord : le plafond ne peut pas être dépassé
    except Exception as exc:
        log.warning("lecture : crédit non enregistré (%s) : lecture abandonnée", type(exc).__name__)
        return None
    try:
        response = (post or requests.post)(API_URL, headers={"Authorization": f"Bearer {secret}", "Content-Type": "application/json"},
                                           json={"url": url, "formats": ["markdown"], "onlyMainContent": True}, timeout=TIMEOUT)
        if response.status_code in (402, 429):
            raise ServiceLimit(f"HTTP {response.status_code}")
        if response.status_code != 200:
            log.warning("lecture : %s refusé par le service (HTTP %s)", host, response.status_code)
            return None
        body = response.json()
        data = body.get("data") if isinstance(body.get("data"), dict) else body
        text = clean(str((data or {}).get("markdown") or ""))
    except ServiceLimit:
        raise
    except Exception as exc:  # jamais l'exception brute : elle peut contenir l'en-tête d'autorisation
        log.warning("lecture : %s illisible (%s)", host, type(exc).__name__)
        return None
    if len(text) < MIN_CHARS:
        return None
    text = text[:MAX_CHARS]
    try:
        with database.connect(settings.db_path) as conn:
            conn.execute("UPDATE web_reads SET ok = 1, chars = ? WHERE id = ?", (len(text), row_id))
    except Exception:
        pass
    return text


def read_articles(items: list, purpose: str, settings: Settings | None = None, post=None, now: datetime | None = None,
                  limit: int = MAX_PER_ANALYSIS) -> list[dict]:
    """Lit jusqu'à `limit` articles parmi les titres qui concernent directement l'actif, les plus récents d'abord,
    un par média. Renvoie [{title, source, link, text}] ; liste vide si rien n'est lisible ou permis."""
    settings = settings or get_settings()
    now = now or datetime.now(timezone.utc)
    if not key() or used(now, settings.db_path) >= cap():
        return []
    skip = _failing_hosts(now, settings.db_path)
    direct = [it for it in items if getattr(it, "category", "") == "actif" and str(getattr(it, "link", "")).startswith("http")]
    direct.sort(key=lambda it: str(getattr(it, "published", "")), reverse=True)
    out, sources, attempts = [], set(), 0
    for item in direct:
        if len(out) >= limit or attempts >= limit + 2:   # au plus deux tentatives perdues par analyse
            break
        media = (getattr(item, "source", "") or "").strip() or urlparse(item.link).netloc.lower()
        if item.source in sources or media in skip:
            continue
        attempts += 1
        try:
            text = read(item.link, purpose, settings, post, now, site=media)
        except ServiceLimit as exc:
            log.warning("lecture : le service demande d'arrêter (%s) : analyse poursuivie avec ce qui a été lu", exc)
            break
        if text:
            sources.add(item.source)
            out.append({"title": item.title, "source": item.source, "link": item.link, "text": text})
    return out


def status(settings: Settings | None = None, now: datetime | None = None) -> dict:
    """Ce que la page affiche : crédits du mois, plafond, et les dernières lectures (site, réussite)."""
    settings = settings or get_settings()
    now = now or datetime.now(timezone.utc)
    try:
        with database.connect(settings.db_path) as conn:
            conn.executescript(SCHEMA)
            rows = conn.execute("SELECT created_at, host, purpose, ok, chars FROM web_reads ORDER BY id DESC LIMIT 12").fetchall()
            good = conn.execute("SELECT COALESCE(SUM(ok), 0) AS n FROM web_reads WHERE created_at >= ?", (_month(now),)).fetchone()["n"]
    except Exception:
        rows, good = [], 0
    return {"configured": bool(key()) or os.environ.get("FIRECRAWL_CONFIGURED", "").lower() == "true", "month_credits": used(now, settings.db_path) if rows else 0, "month_read": int(good or 0), "cap": cap(), "hard_cap": HARD_CAP,
            "recent": [{"at": r["created_at"] + "Z", "host": r["host"], "purpose": r["purpose"], "ok": bool(r["ok"]), "chars": r["chars"]} for r in rows]}
