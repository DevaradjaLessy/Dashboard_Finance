"""Page web publiée par GitHub Pages : `index.html` (gabarit) + `data.json` (données).

La page est un gabarit fixe qui recharge `data.json` toutes les cinq minutes : elle se
met à jour seule, sans rechargement manuel. Le fichier de données est régénéré par le
workflow « Page en direct » (toutes les trente minutes en semaine) avec les derniers
cours connus. Rien ici ne demande de clé : fiches, fourchettes et alertes sont du
calcul. Les analyses rédigées (agents Claude) sont lues dans la base et affichées si
elles existent.

Ce qui n'est jamais publié : le portefeuille (fichier `portfolio.db`, absent du dépôt).

    python site_builder.py --out _site
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path

import os

import alerts
import brief
import catalogue
import database
import watcher
import forecast_journal
import usage_log
import opportunity
from config import Settings, get_settings
from data_provider import fetch_ohlcv, get_metadata, live_quote
from html_report import markdown_to_html
from report import verdict_label

log = logging.getLogger(__name__)

TEMPLATE = Path(__file__).resolve().parent / "site" / "index.html"
REFRESH_MINUTES = 15  # cadence en semaine pendant les heures d'activité (boucle cadence.yml), affichée sur la page
REFRESH_MINUTES_QUIET = 120  # nuit et week-end : passages planifiés toutes les deux heures


def refresh_minutes(now: datetime) -> int:
    """Délai attendu entre deux mises à jour au moment `now` (mêmes heures que la boucle de cadence)."""
    return REFRESH_MINUTES if now.weekday() < 5 and 6 <= now.hour < 22 else REFRESH_MINUTES_QUIET
MARKETS = {  # bandeau de contexte : libellé -> symbole
    "S&P 500 (ETF)": "SPY", "CAC 40": "^FCHI", "Peur (VIX)": "^VIX",
    "Taux US à 10 ans": "^TNX", "Euro en dollars": "EURUSD=X", "Or": "GC=F", "Bitcoin": "BTC-USD",
}


def _clean(value):
    """Rend une structure sérialisable en JSON strict (pas de NaN ni d'infini)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    return value


def _history(ticker: str, points: int = 504) -> tuple[list[float], list[str]]:
    """Clôtures des deux dernières années et leurs dates, pour la courbe de la fiche."""
    try:
        frame, _ = fetch_ohlcv(ticker, years=2)
        close = frame["Close"].dropna().iloc[-points:]
        return [round(float(v), 6) for v in close], [stamp.strftime("%Y-%m-%d") for stamp in close.index]
    except Exception:
        return [], []


def _brief(row: dict) -> dict | None:
    try:
        return brief.build(row)
    except Exception as exc:  # une analyse ancienne ou incomplète garde son rapport, sans fiche de synthèse
        log.warning("fiche de synthèse impossible pour %s : %s", row.get("ticker"), exc)
        return None


def _analysis(row: dict, display_mode: str) -> dict:
    """Dernière analyse rédigée d'un actif, telle qu'enregistrée dans la base."""
    return {
        "date": row.get("entry_date"),
        "verdict": row.get("verdict"),
        "label": verdict_label(row["verdict"], display_mode) if row.get("verdict") else None,
        "confidence": row.get("confidence"),
        "invalidation": row.get("invalidation_price"),
        # Le rapport passe par le convertisseur maison, qui échappe tout le HTML.
        "report_html": markdown_to_html(row.get("report_md") or ""),
        # Les mêmes éléments, rangés pour une lecture rapide : repris de la base, sans rappeler de modèle.
        "brief": _brief(row),
    }


def _macro(listing: dict | None) -> dict | None:
    """Conditions macro officielles (macro.py). Facultatif : sans clé FRED ou en cas de panne, la page se publie
    comme avant, sans ce bloc. MACRO=0 l'arrête. L'état est gardé entre deux constructions : FRED n'est relu
    que toutes les six heures."""
    if os.environ.get("MACRO", "").strip() == "0":
        return None
    try:
        import macro

        state = os.environ.get("WATCH_STATE_PATH", "").strip()
        kept = Path(state).parent / "macro.json" if state else None
        current = macro.refresh(macro.load_state(kept))
        if kept is not None and current.get("series"):
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_text(json.dumps(_clean(current), ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
        return macro.public_view(current, listing)
    except Exception as exc:
        log.warning("conditions macro indisponibles : %s", type(exc).__name__)
        return None


def _radar(out: Path, settings: Settings, listing: dict | None) -> dict | None:
    """Radar du monde : une passe, puis publication de `radar.json`. Entièrement facultatif.

    Tout est contenu ici : une panne du radar (flux, modèle, état illisible, carte des liens abîmée) laisse
    la page se publier comme avant, sans l'onglet « Monde ». RADAR=0 l'arrête.
    """
    if os.environ.get("RADAR", "").strip() == "0":
        return None
    try:
        import preflight
        import radar

        state = os.environ.get("WATCH_STATE_PATH", "").strip()
        kept = Path(state).parent / "radar.json" if state else None
        preflight.prefer_anthropic(settings)
        current = radar.run(settings, radar.load_state(kept), listing, budget_usd=settings.radar_monthly_budget_usd)
        if kept is not None:
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_text(json.dumps(_clean(current), ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
        view = radar.public_view(current, listing, settings.watchlist)
        (out / "radar.json").write_text(json.dumps(_clean(view), ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
        return {"generated_at": view["generated_at"], "events": len(view["events"]),
                "watchlist": sum(1 for event in view["events"] if event["touches_watchlist"])}
    except Exception as exc:
        log.warning("radar du monde interrompu : %s", exc)
        return None


def _sentinel(settings: Settings, listing: dict | None, watch: dict | None) -> dict | None:
    """Sentinelle : dernières rondes, et relevé gratuit des actifs qui justifieraient une nouvelle ronde.

    Aucun modèle n'est appelé ici. Le relevé est déposé à côté de la mémoire du veilleur : la boucle de
    cadence le lit et lance une ronde (travail du soir, choix SENTINELLE) si un actif nouveau en ressort.
    Entièrement facultatif : une panne ici laisse la page se publier. SENTINELLE=arret l'arrête.
    """
    try:
        import sentinelle

        view = sentinelle.public_view(settings.db_path, settings)
        stopped = os.environ.get("SENTINELLE", "").strip().lower() == "arret"
        view["active"] = not stopped
        # Plafond du mois atteint : rien n'est mis en attente, pour ne pas lancer des rondes qui ne feraient rien.
        idle = stopped or view.get("capped") or not listing
        view["pending"] = [] if idle else sentinelle.pending(listing, settings.watchlist, watch, db_path=settings.db_path)
        state = os.environ.get("WATCH_STATE_PATH", "").strip()
        if state:
            kept = Path(state).parent / "sentinelle.json"
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_text(json.dumps({"at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "pending": view["pending"]},
                                       ensure_ascii=False), encoding="utf-8")
        return _clean(view)
    except Exception as exc:
        log.warning("relevé de la sentinelle interrompu : %s", exc)
        return None


def _vault(out: Path) -> dict:
    """Coffre de l'assistant : les clés de modèles chiffrées avec le code de l'utilisateur, dans `cles.json`.

    Facultatif et isolé. Sans secret CODE_ASSISTANT, rien n'est publié et l'assistant demande les clés comme
    avant. Un code trop faible n'est pas utilisé : la raison est affichée, rien n'est publié. Les clés en
    clair ne sont jamais écrites dans un fichier publié.
    """
    target = out / "cles.json"
    try:
        import coffre
        from config import _env

        code = os.environ.get("CODE_ASSISTANT", "")
        if not code.strip():
            target.unlink(missing_ok=True)
            return {"vault": False}
        problem = coffre.strength_problem(code)
        keys = {"anthropic": _env("ANTHROPIC_API_KEY"), "openrouter": _env("OPENROUTER_API_KEY")}
        if problem or not any(keys.values()):
            target.unlink(missing_ok=True)
            return {"vault": False, "problem": ("Code de l'assistant refusé : " + problem + ".") if problem
                    else "Code de l'assistant fourni, mais aucune clé de modèle n'est disponible pour cette publication."}
        sealed = coffre.seal(keys, code)
        target.write_text(json.dumps(sealed, separators=(",", ":")), encoding="utf-8")
        return {"vault": True, "services": sealed["services"]}
    except Exception as exc:
        log.warning("coffre de l'assistant non publié : %s", type(exc).__name__)
        target.unlink(missing_ok=True)
        return {"vault": False}


def _bilan(settings: Settings) -> dict | None:
    """Bilan des analyses face au marché réel, avec le cours du moment pour celles qui ne sont pas encore jugées."""
    try:
        import bilan

        tickers = [row["ticker"] for row in database.latest_per_ticker(settings.db_path)]
        prices = {}
        for ticker in dict.fromkeys(tickers):
            quote = live_quote(ticker)
            if quote and quote.get("price"):
                prices[ticker] = float(quote["price"])
        return bilan.build(settings.db_path, prices, settings.round_trip_cost_pct)
    except Exception as exc:
        log.warning("bilan des analyses illisible : %s", exc)
        return None


WORKFLOW_NAMES = {"cadence.yml": "Cadence de la page", "garde.yml": "Garde de la boucle", "site.yml": "Page en direct", "daily_analysis.yml": "Analyse quotidienne", "archive.yml": "Archive des données", "ci.yml": "Tests"}


def _workflows_state() -> dict | None:
    """État des automatisations relevé auprès de GitHub par l'exécution en cours (None hors GitHub)."""
    folder = os.environ.get("WORKFLOWS_STATE_DIR", "").strip()
    if not folder:
        return None
    runs, errors = [], []
    try:
        for line in (Path(folder) / "automatisations.txt").read_text(encoding="utf-8", errors="replace").splitlines():
            parts = [part.strip() for part in line.split("|")]
            if len(parts) == 6:
                runs.append({"workflow": WORKFLOW_NAMES.get(parts[0], parts[0][:40]), "number": parts[1][:8], "event": parts[2][:24],
                             "status": parts[3][:16], "conclusion": "" if parts[4] in ("null", "") else parts[4][:16], "at": parts[5][:20]})
    except OSError:
        pass
    try:
        text = (Path(folder) / "erreurs.txt").read_text(encoding="utf-8", errors="replace")
        errors = [__import__("re").sub(r"[<>`]", " ", line).strip()[:200] for line in text.splitlines() if line.strip()][:4]
    except OSError:
        pass
    return {"runs": runs[:28], "errors": errors}


def _cadence_log() -> list[dict]:
    """Dernier compte rendu de la boucle de cadence : heure, tour, étape et résultat de chaque ligne."""
    path = os.environ.get("CADENCE_LOG_PATH", "").strip()
    if not path:
        return []
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()[-6:]
    except OSError:
        return []
    out = []
    for line in lines:
        parts = [part.strip() for part in line.split("|", 3)]
        if len(parts) == 4:
            out.append({"at": parts[0][:20], "run": parts[1][:20], "step": parts[2][:20],
                        "result": __import__("re").sub(r"[<>`]", " ", parts[3])[:240]})
    return out


def _with_summary_cost(watch: dict | None) -> dict | None:
    """Ajoute au compteur affiché de la veille le coût du résumé de marché du mois (lu dans le catalogue conservé).

    Les deux sont des appels automatiques au petit modèle ; ils partagent la même ligne de dépense, pour
    qu'aucun appel ne reste hors du suivi. L'état du veilleur lui-même n'est pas modifié.
    """
    if watch is None:
        return None
    try:
        state = os.environ.get("WATCH_STATE_PATH", "").strip()
        if not state:
            return watch
        month, extras = datetime.now(timezone.utc).strftime("%Y-%m"), []
        extras.append((catalogue.kept(Path(state).parent / "catalogue.json") or {}).get("summary_usage"))
        try:  # radar du monde : son compteur est dans son propre état conservé
            extras.append((json.loads((Path(state).parent / "radar.json").read_text(encoding="utf-8")) or {}).get("usage"))
        except (OSError, ValueError):
            pass
        extras = [u for u in extras if isinstance(u, dict) and u.get("month") == month]
        if not extras:
            return watch
        merged = dict(watch)
        own = dict(watch.get("usage") or {})
        merged["usage"] = {**own, "calls": int(own.get("calls") or 0) + sum(int(u.get("calls") or 0) for u in extras),
                           "cost_usd": round(float(own.get("cost_usd") or 0.0) + sum(float(u.get("cost_usd") or 0.0) for u in extras), 5)}
        return merged
    except Exception:
        return watch


PROBE_VERSION = 2  # à augmenter pour refaire l'essai de la deuxième source sans attendre le prochain catalogue


def _catalogue_extras(listing: dict, settings: Settings) -> None:
    """Compléments calculés une seule fois par reconstruction du catalogue (toutes les heures environ) :
    le résumé de marché, écrit par un petit modèle et vérifié, et l'essai de la deuxième source de cours."""
    stamp = listing.get("generated_at")
    if (listing.get("summary") or {}).get("catalogue_at") != stamp:
        try:
            import market_brief
            import preflight

            preflight.prefer_anthropic(settings)
            started = datetime.now(timezone.utc)
            listing["summary"] = market_brief.build(listing, settings)
            if listing["summary"].get("source") == "modèle" or listing["summary"].get("note"):
                # Le coût de cet appel est compté : il entre dans le suivi des dépenses dès la publication suivante.
                month = started.strftime("%Y-%m")
                usage = listing.get("summary_usage") if (listing.get("summary_usage") or {}).get("month") == month else None
                usage = usage or {"month": month, "calls": 0, "cost_usd": 0.0}
                usage["calls"] += 1
                usage["cost_usd"] = round(usage["cost_usd"] + watcher._cost_since(started.isoformat(timespec="seconds"), settings), 5)
                listing["summary_usage"] = usage
        except Exception as exc:
            log.warning("résumé de marché non écrit : %s", exc)
    probed = listing.get("second_source") or {}
    # Essai arrêté par défaut : le 24 décembre 2026, Stooq répondait aux automates par une vérification de
    # navigateur au lieu des cours. STOOQ_PROBE=1 le relance, pour voir si la situation a changé.
    if os.environ.get("STOOQ_PROBE", "").strip() != "1":
        listing.pop("second_source", None)
    elif probed.get("catalogue_at") != stamp or probed.get("version") != PROBE_VERSION:
        try:
            import stooq

            details = listing.get("details") or {}
            reference = {ticker: (sheet["dates"][-1], sheet["history"][-1]) for ticker, sheet in details.items() if sheet.get("dates")}
            listing["second_source"] = {"catalogue_at": stamp, "version": PROBE_VERSION, "lines": stooq.probe(reference)}
        except Exception as exc:
            log.warning("essai de la deuxième source impossible : %s", exc)


MAX_RUNS = 60  # publications gardées dans le journal de régularité


def _record_run(generated_at: str) -> list[dict]:
    """Journal des dernières publications de la page : heure, numéro d'exécution et déclencheur.

    Les exécutions planifiées de GitHub peuvent être retardées ou sautées sans que rien ne le montre.
    Ce journal, conservé d'une exécution à l'autre, rend la régularité réelle visible : un trou dans
    les heures avec des numéros qui se suivent signifie que rien n'a démarré entre-temps ; des numéros
    manquants, que des exécutions ont échoué ou ont été annulées.
    """
    def number(name: str) -> int | None:
        value = os.environ.get(name, "").strip()
        return int(value) if value.isdigit() else None

    entry = {"at": generated_at, "workflow": os.environ.get("GITHUB_WORKFLOW", "").strip() or "local",
             "event": os.environ.get("GITHUB_EVENT_NAME", "").strip() or "local", "schedule": os.environ.get("RUN_SCHEDULE", "").strip(),
             "number": number("GITHUB_RUN_NUMBER"), "attempt": number("GITHUB_RUN_ATTEMPT"),
             # Lancement par la boucle de cadence (et non par une personne) : l'auteur est le robot de GitHub.
             "loop": os.environ.get("GITHUB_EVENT_NAME", "") == "workflow_dispatch" and os.environ.get("GITHUB_ACTOR", "").endswith("[bot]")}
    state = os.environ.get("WATCH_STATE_PATH", "").strip()
    path = Path(state).parent / "runs.json" if state else None
    history: list[dict] = []
    if path is not None:
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            history = [r for r in loaded if isinstance(r, dict) and isinstance(r.get("at"), str)] if isinstance(loaded, list) else []
        except (OSError, ValueError):
            history = []
    history = (history + [entry])[-MAX_RUNS:]
    if path is not None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(history, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        except OSError as exc:
            log.warning("journal des publications non conservé : %s", exc)
    return history


def _budget(settings: Settings, account: dict | None, watch_usd: float) -> dict | None:
    try:
        import budget

        return budget.snapshot(settings, account, watch_usd)
    except Exception as exc:
        log.warning("budget des analyses illisible : %s", exc)
        return None


def _api_usage(settings: Settings, watch: dict | None = None) -> dict | None:
    """Consommation des clés de modèles : montants seulement, jamais un identifiant de clé.

    La page étant publique, cette section se retire avec PUBLISH_API_USAGE=0.
    """
    if os.environ.get("PUBLISH_API_USAGE", "").strip() == "0":
        return None
    try:
        account = usage_log.openrouter_account(settings.openrouter_key_for("cio"))
        rate = usage_log.eur_per_usd()
        watch_usage = (watch or {}).get("usage", {})
        status = usage_log.spend_status(settings.db_path, settings, rate, account,
                                        extra_usd=float(watch_usage.get("cost_usd") or 0.0))
        summary = usage_log.summary(settings.db_path)
    except Exception as exc:
        log.warning("suivi des dépenses illisible : %s", exc)
        return None
    return {
        "status": status,
        # Présence des clés, jamais leur valeur. Une clé compte si elle est fournie sous son nom
        # ou trouvée dans le secret unique « API ».
        "keys": {"openrouter": bool(settings.openrouter_key_for("cio")),
                 "anthropic": settings.anthropic_key_available("cio") or os.environ.get("CLE_ANTHROPIC", "").lower() == "true"},
        "openrouter": {**summary["providers"]["openrouter"], "account": account},
        "anthropic": summary["providers"]["anthropic"],
        "models": summary["models"][:12],
        # Budget des analyses : restes, réserve, et ce que chaque niveau permet (montants, jamais d'identifiant).
        "budget": _budget(settings, account, float(watch_usage.get("cost_usd") or 0.0)),
        "watch": {"calls": watch_usage.get("calls", 0), "cost_usd": watch_usage.get("cost_usd", 0.0),
                  "budget_usd": settings.watch_monthly_budget_usd, "model": (watch or {}).get("model")},
        "eur_per_usd": rate,
    }


def build_data(settings: Settings | None = None, now: datetime | None = None, watch: dict | None = None) -> dict:
    """Assemble toutes les données affichées par la page."""
    settings = settings or get_settings()
    now = now or datetime.now(timezone.utc)

    markets = []
    for label, ticker in MARKETS.items():
        quote = live_quote(ticker)
        if quote:
            markets.append({"label": label, "ticker": ticker, **quote, "spark": _history(ticker, 30)[0]})

    cards, errors = opportunity.scan(settings.watchlist, capital=10_000.0, settings=settings)
    try:
        stored = {row["ticker"]: row for row in database.latest_per_ticker(settings.db_path)}
    except Exception as exc:  # base absente ou illisible : la page reste utile sans les analyses
        log.warning("analyses enregistrées illisibles : %s", exc)
        stored = {}

    # Actif coté depuis trop peu de temps pour être analysé : suivi simple (cours et variation), dit comme tel.
    simple = []
    for ticker in [t for t, message in errors.items() if message.startswith("historique trop court")]:
        quote = live_quote(ticker)
        if not quote:
            continue
        history, dates = _history(ticker)
        simple.append({
            "ticker": ticker, "name": get_metadata(ticker).get("name") or ticker, "currency": get_metadata(ticker).get("currency", ""),
            "price": quote["price"], "live": quote, "history": history, "history_dates": dates, "simple": True,
            "note": f"Suivi simple : {len(history)} séances de cotation seulement. Il en faut environ 320 (quinze mois) pour "
                    "calculer des fourchettes, un régime de volatilité et une analyse. Seuls le cours et sa variation sont affichés.",
        })
        del errors[ticker]

    assets = []
    for card in cards:
        item = card.model_dump(exclude={"scenarios", "checks"})
        item["checks"] = [c.model_dump() for c in card.checks]
        item["live"] = live_quote(card.ticker)
        item["history"], item["history_dates"] = _history(card.ticker)
        item["instrument_type"] = get_metadata(card.ticker).get("instrument_type", "")
        item["analysis"] = _analysis(stored[card.ticker], settings.display_mode) if card.ticker in stored else None
        assets.append(item)

    try:
        events = alerts.recent_events(limit=15, db_path=settings.db_path)
        performance = database.performance(settings.db_path)
    except Exception as exc:
        log.warning("alertes ou statistiques illisibles : %s", exc)
        events, performance = [], {"global": {}, "par_verdict": [], "en_attente": 0}

    calibration = []
    try:
        for line in forecast_journal.calibration(settings.db_path):
            if line["n"]:
                hint = f"{line['n']} prévisions jugées · attendu 80 % · {line['verdict']}"
            else:
                hint = f"{line['waiting']} prévision(s) en attente d'échéance"
            calibration.append({"horizon": line["horizon"], "coverage_pct": line["coverage_pct"], "verdict": line["verdict"],
                                "hint": hint, "model": line["model"]})
    except Exception as exc:
        log.warning("journal des prévisions illisible : %s", exc)
    order = list(__import__("forecasting").HORIZONS)
    calibration.sort(key=lambda c: order.index(c["horizon"]) if c["horizon"] in order else 99)

    roles = {"news": "Lecture des actualités", "risk": "Avocat du diable", "cio": "Décision"}
    # État de préparation : le même contrôle que celui fait avant une analyse (clés, comptes, solde).
    # Il dit quel service servirait chaque modèle si une analyse partait maintenant.
    services = {"anthropic": "votre compte Anthropic", "openrouter": "OpenRouter"}
    try:
        import preflight

        report = preflight.check(1, settings)
        served = report["served_by"] or {role: (settings.model_for(role), settings.provider_for(role)) for role in roles}
        readiness = {"ok": report["ok"], "notes": [note[:260] for note in report["notes"]],
                     "blocking": [reason[:320] for reason in report["blocking"]]}
    except Exception as exc:
        log.warning("état de préparation illisible : %s", exc)
        served = {role: (settings.model_for(role), settings.provider_for(role)) for role in roles}
        readiness = None
    lineup = [{"role": label, "model": served[role][0], "service": services.get(served[role][1], served[role][1])}
              for role, label in roles.items()]
    repository = os.environ.get("GITHUB_REPOSITORY", "").strip()
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com").rstrip("/")
    analyses = sorted(
        ({"ticker": t, "name": row.get("asset_name") or t, **_analysis(row, settings.display_mode)} for t, row in stored.items()),
        key=lambda a: a["date"] or "", reverse=True,
    )

    return _clean({
        "api": _api_usage(settings, watch),
        "watch": None if watch is None else {
            "checked_at": watch.get("generated_at"), "signals": watch.get("signals", [])[:12], "notes": watch.get("notes", [])[:4],
            "telegram": bool(settings.telegram_bot_token and settings.telegram_chat_id)},
        "analyses": analyses[:12],
        "incidents": database.recent_incidents(8, settings.db_path),
        "lineup": lineup,
        "readiness": readiness,
        "analysis_url": f"{server}/{repository}/actions/workflows/daily_analysis.yml" if repository else None,
        "analysis_cost": "0,40 $",
        "generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "refresh_minutes": refresh_minutes(now),
        "base_currency": settings.base_currency,
        # Règles de taille de l'outil, publiées pour que le simulateur « Investir » applique les mêmes partout.
        "rules": {"max_position_pct": settings.max_position_pct, "risk_per_trade_pct": settings.risk_per_trade_pct,
                  "round_trip_cost_pct": settings.round_trip_cost_pct},
        "display_mode": settings.display_mode,
        "markets": markets,
        "assets": assets + simple,
        "alerts": events,
        "performance": {
            "global": {str(k): v for k, v in performance["global"].items()},
            "en_attente": performance["en_attente"],
        },
        "calibration": calibration,
        "calibration_note": (
            "Fourchettes : part des prévisions passées dont le cours a fini dans la fourchette annoncée (80 % attendus). "
            "Analyses rédigées : jugées à 7 et 30 jours sur les cours réels. Ce sont des mesures, pas des promesses."
        ),
        "errors": errors,
    })


def _catalogue_url() -> str | None:
    """Adresse du catalogue déjà publié (pour le réutiliser tant qu'il est récent), si elle est connue."""
    explicit = os.environ.get("SITE_URL", "").strip().rstrip("/")
    if explicit:
        return f"{explicit}/catalogue.json"
    repository = os.environ.get("GITHUB_REPOSITORY", "").strip()
    if "/" not in repository:
        return None
    owner, name = repository.split("/", 1)
    return f"https://{owner.lower()}.github.io/{name}/catalogue.json"


def write_site(out_dir: Path | str, settings: Settings | None = None) -> Path:
    """Écrit le gabarit et les données dans `out_dir`. Renvoie le chemin de `data.json`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    settings = settings or get_settings()
    watch = None
    if os.environ.get("WATCH", "").strip() != "0":
        try:  # la veille est facultative : sa panne ne doit jamais empêcher la publication de la page
            import preflight

            base = _catalogue_url()
            state_path = os.environ.get("WATCH_STATE_PATH", "").strip() or None
            previous, memory = watcher.load_state(state_path, base.replace("catalogue.json", "watch.json") if base else None)
            if previous is None and "première passe" not in memory and "inconnue" not in memory:
                # Mémoire momentanément illisible : ne rien lire ni publier d'état vierge, qui effacerait
                # les signalements et le compteur de dépense. La passe suivante réessaiera.
                watch = {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "signals": [], "usage": {},
                         "notes": [f"Mémoire du veilleur momentanément illisible ({memory}) : passe sautée, rien n'a été lu ni dépensé."]}
            else:
                preflight.prefer_anthropic(settings)
                watch = watcher.run(settings, previous=previous)
                watch["memory"] = {"loaded": previous is not None, "detail": memory, "from": (previous or {}).get("generated_at")}
                text = json.dumps(_clean(watch), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                # L'état est mis à l'abri tout de suite : si la suite échoue (cours indisponibles, publication
                # refusée), ce qui vient d'être lu, payé et envoyé n'est ni relu ni renvoyé à la passe suivante.
                if state_path:
                    Path(state_path).parent.mkdir(parents=True, exist_ok=True)
                    Path(state_path).write_text(text, encoding="utf-8")
                (out / "watch.json").write_text(text, encoding="utf-8")
        except Exception as exc:
            log.warning("veille des actualités interrompue : %s", exc)
    data = build_data(settings, watch=_with_summary_cost(watch))
    (out / "index.html").write_text(TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8")
    fonts = TEMPLATE.parent / "fonts"  # police embarquée : même rendu sur tous les appareils, sans serveur tiers
    if fonts.is_dir():
        (out / "fonts").mkdir(exist_ok=True)
        for font in fonts.glob("*.woff2"):
            (out / "fonts" / font.name).write_bytes(font.read_bytes())
    # Assistant de discussion : son code, son apparence, et la bibliothèque officielle d'Anthropic qu'il charge.
    # Tout est servi par la page elle-même ; aucun fichier ne contient de clé.
    for name in ("chat.js", "chat.css", "investir.js"):
        source = TEMPLATE.parent / name
        if source.is_file():
            (out / name).write_bytes(source.read_bytes())
    vendor = TEMPLATE.parent / "vendor"
    if vendor.is_dir():
        (out / "vendor").mkdir(exist_ok=True)
        for script in vendor.glob("*.js"):
            (out / "vendor" / script.name).write_bytes(script.read_bytes())
    (out / ".nojekyll").write_text("", encoding="utf-8")  # GitHub Pages sert les fichiers tels quels
    listing = None
    try:  # le catalogue est facultatif : son absence ne doit jamais empêcher la publication de la page
        state = os.environ.get("WATCH_STATE_PATH", "").strip()
        kept = Path(state).parent / "catalogue.json" if state else None  # même dossier conservé que la mémoire du veilleur
        listing = catalogue.load_or_build(_catalogue_url(), state_path=kept, need_details=True)
        _catalogue_extras(listing, settings)
        public = {key: value for key, value in listing.items() if key != "details"}
        (out / "catalogue.json").write_text(
            json.dumps(_clean(public), ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
        # Une fiche détaillée par actif, chargée seulement quand on clique sur sa ligne.
        sheets = listing.get("details") or {}
        if sheets:
            (out / "assets").mkdir(exist_ok=True)
            names = {row["ticker"]: row for row in listing.get("assets", [])}
            for ticker, sheet in sheets.items():
                merged = {**{k: v for k, v in names.get(ticker, {}).items() if k != "spark"}, **sheet}
                (out / "assets" / f"{catalogue.safe_name(ticker)}.json").write_text(
                    json.dumps(_clean(merged), ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
        if kept is not None:
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_text(json.dumps(_clean(listing), ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
        data["market_summary"] = listing.get("summary")
        data["second_source"] = listing.get("second_source")
    except Exception as exc:
        log.warning("catalogue non publié : %s", exc)
    data["radar"] = _radar(out, settings, listing)
    data["sentinel"] = _sentinel(settings, listing, watch)
    data["assistant"] = _vault(out)
    data["macro"] = _macro(listing)
    try:  # compteur de la lecture d'articles : facultatif, sa panne ne doit pas empêcher la page
        import lecture

        data["web_reads"] = lecture.status(settings)
    except Exception as exc:
        log.warning("compteur de lecture d'articles indisponible : %s", type(exc).__name__)
    data["runs"] = _record_run(data["generated_at"])
    data["bilan"] = _bilan(settings)
    data["cadence"] = _cadence_log()
    data["workflows"] = _workflows_state()
    # Le journal de la boucle a-t-il été retrouvé ? (présence et taille seulement : pour distinguer une boucle
    # qui ne tourne pas d'un compte rendu qui se perd.)
    log_path = os.environ.get("CADENCE_LOG_PATH", "").strip()
    if log_path:
        found = Path(log_path)
        data["cadence_file"] = {"found": found.is_file(), "bytes": found.stat().st_size if found.is_file() else 0,
                                "folder": sorted(p.name for p in found.parent.iterdir())[:5] if found.parent.is_dir() else None}
    target = out / "data.json"
    target.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Génère la page web (gabarit + données).")
    parser.add_argument("--out", default="_site", help="dossier de sortie (défaut : _site)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    target = write_site(args.out)
    data = json.loads(target.read_text(encoding="utf-8"))
    print(f"Page écrite dans {Path(args.out).resolve()} : {len(data['assets'])} actif(s), "
          f"{len(data['markets'])} repère(s) de marché, {len(data['errors'])} erreur(s).")
    for ticker, error in data["errors"].items():
        print(f"  {ticker} : {error}")
    if not data["assets"]:
        raise SystemExit("aucun actif n'a pu être calculé : la page n'est pas publiée")


if __name__ == "__main__":
    main()
