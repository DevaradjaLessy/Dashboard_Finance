"""Ligne de commande.

Exemples :
    python main.py SPY                      # analyse complète d'un actif
    python main.py SPY BTC-USD --telegram   # plusieurs actifs + envoi Telegram
    python main.py SPY --quant-only         # statistiques seules (gratuit, sans LLM)
    python main.py --watchlist --html       # liste de suivi + page docs/index.html
    python main.py --evaluate               # contrôle des conseils arrivés à échéance
    python main.py --stats                  # taux de réussite réel du système
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import date, datetime, timezone

import database
import html_report
import telegram_notifier
from agents import quant_agent
from agents.llm_client import LLMError
from agents.quant_agent import QuantError
from config import get_settings
from data_provider import DataError
from orchestrator import AnalysisResult, load_stored, run_analysis
from report import fmt_pct, fmt_price

log = logging.getLogger("main")


def print_quant(ticker: str) -> None:
    """Affiche les statistiques sans appeler aucun LLM."""
    quant, _ = quant_agent.run(ticker)
    ind = quant.indicators
    print(f"\n=== {quant.ticker} — séance du {quant.as_of} — cours {fmt_price(quant.last_close)} ===")
    print(
        f"Tendance {ind.trend} | RSI {ind.rsi14} ({ind.rsi_zone}) | ATR {ind.atr_pct} % | "
        f"volatilité annualisée {ind.vol_annual_pct} %"
    )
    for h in quant.horizons:
        print(
            f"  {h.days:>2} j : hausse retenue {fmt_pct(h.prob_up_adjusted_pct, False)} | "
            f"configurations similaires {fmt_pct(h.prob_up_pct, False)} "
            f"[{fmt_pct(h.ci_low_pct, False)} – {fmt_pct(h.ci_high_pct, False)}] "
            f"(taux de base {fmt_pct(h.base_rate_up_pct, False)}, p = {h.p_value} sur {h.n_independent} fenêtres) | "
            f"moyenne {fmt_pct(h.mean_return_pct, digits=2)} | gain {fmt_pct(h.avg_gain_pct, digits=2)} | "
            f"perte {fmt_pct(h.avg_loss_pct, digits=2)} | n = {h.n}"
        )
    if quant.backtest is not None:
        print(f"Test glissant : {quant.backtest.conclusion}")
        for b in quant.backtest.horizons:
            print(
                f"  {b.days:>2} j : erreur méthode {b.brier_model} contre taux de base {b.brier_base} "
                f"(écart {fmt_pct(b.skill_pct)}) -> crédit accordé {fmt_pct(b.blend_weight * 100, False, 0)}"
            )
    else:
        print("Test glissant : historique trop court, méthode non validée sur cet actif.")
    print("Niveaux d'invalidation :")
    for level in quant.levels:
        print(
            f"  {level.key:<22} {fmt_price(level.price):>12}  à {fmt_pct(level.distance_pct, False, 2)} "
            f"-> taille pleine {fmt_pct(level.base_size_pct, False)} du capital"
        )
    print(f"Plafond de confiance : {quant.confidence_cap}/100 ({quant.confidence_cap_reason})")
    print("Limites :")
    for limit in quant.limits:
        print(f"  - {limit}")


def print_stats() -> None:
    perf = database.performance()
    print("\n=== Taux de réussite réel ===")
    if not perf["global"]:
        print("Aucune évaluation échue pour l'instant.")
    for horizon, stats in sorted(perf["global"].items()):
        print(
            f"  {horizon:>2} j : {fmt_pct(stats['taux_reussite_pct'], False)} "
            f"({stats['gagnantes']} gagnantes sur {stats['n']})"
        )
    for row in perf["par_verdict"]:
        print(
            f"    {row['verdict']:<9} {row['horizon_days']:>2} j : {fmt_pct(row['taux_reussite_pct'], False)} "
            f"sur {row['n_evaluees']} | rendement moyen {fmt_pct(row['rendement_moyen_pct'], digits=2)}"
        )
    print(f"Évaluations en attente : {perf['en_attente']}")


def run_alerts(send: bool) -> None:
    import alerts

    def deliver(found: list[str]) -> bool:
        return telegram_notifier.send_report("Alertes\n\n" + "\n".join(f"- {m}" for m in found))

    # Avec --telegram, une alerte n'est marquée comme émise que si l'envoi a réussi.
    messages, errors = alerts.check_all(deliver=deliver if send else None)
    for ticker, error in errors.items():
        log.warning("alertes : %s (%s)", ticker, error)
    if not messages:
        print("Aucune nouvelle alerte.")
        return
    print("\n=== Alertes ===")
    for message in messages:
        print(f"  - {message}")


def run_journal(tickers: list[str], send: bool = False) -> None:
    """Enregistre les fourchettes du jour (champion et challengers) et juge celles arrivées à échéance."""
    from datetime import datetime

    import forecast_journal
    import forecasting
    from data_provider import fetch_closed_ohlcv

    def closes(ticker: str):
        return fetch_closed_ohlcv(ticker, start=datetime(2000, 1, 1))[0]["Close"]

    added, missed = 0, []
    for ticker in dict.fromkeys(t.strip().upper() for t in tickers if t.strip()):
        try:
            close = closes(ticker)
            if len(close) < 320:  # actif trop récent : aucune fourchette validée à enregistrer
                log.info("journal : %s ignoré (%d séances seulement)", ticker, len(close))
                continue
            made_on = close.index[-1].strftime("%Y-%m-%d")
            for role, specs in (("champion", [forecasting.CHAMPION]), ("challenger", forecasting.CHALLENGERS)):
                for spec in specs:
                    ranges = forecasting.forecast(close, spec)
                    added += forecast_journal.record(
                        ticker, made_on, float(close.iloc[-1]), ranges, spec["name"], role, ranges[0]["regime"]
                    )
        except Exception as exc:
            log.warning("journal : %s indisponible (%s)", ticker, exc)
            missed.append(ticker)
    if missed:
        _step_failed("journal", "Fourchettes du jour non enregistrées", detail="cours indisponibles pour " + ", ".join(missed))
    judged, errors = forecast_journal.evaluate_due(closes)
    for ticker, error in errors.items():
        log.warning("journal : %s non jugé (%s)", ticker, error)
    print(f"\n=== Journal des prévisions : {added} fourchette(s) enregistrée(s), {judged} jugée(s) ===")
    for line in forecast_journal.calibration():
        coverage = f"{line['coverage_pct']} %" if line["coverage_pct"] is not None else "—"
        print(f"  {line['model']:<28} {line['horizon']:<10} couverture {coverage:>7} sur {line['n']} jugée(s) "
              f"({line['n_independent']} indépendante(s), {line['waiting']} en attente) : {line['verdict']}")
    drift = forecast_journal.drift_messages()
    for message in drift:
        print(f"  ALERTE — {message}")
    if drift and send:
        telegram_notifier.send_report("Surveillance du moteur\n\n" + "\n".join(f"- {m}" for m in drift))


def _step_failed(subject: str, what: str, exc: Exception | None = None, detail: str = "") -> None:
    """Rend visible la panne d'une étape gratuite : incident affiché sur la page et avertissement dans GitHub.

    L'exécution continue (les autres étapes et la sauvegarde de la base doivent passer), mais une
    panne ne doit plus ressembler à une soirée normale.
    """
    message = what + (f" ({type(exc).__name__})" if exc is not None else "") + (f" : {detail}" if detail else "") + ". Nouvelle tentative à la prochaine exécution."
    database.record_incident(subject, message)
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::warning::{message}", flush=True)


def run_spend(send: bool = False) -> None:
    """Dépense de modèles du mois, solde OpenRouter, et alerte à chaque nouveau palier franchi."""
    import usage_log

    settings = get_settings()
    account = usage_log.openrouter_account(settings.openrouter_key_for("cio"))
    status = usage_log.spend_status(settings=settings, rate=usage_log.eur_per_usd(), account=account)
    print(f"\n=== Dépense de modèles, {status['month']} : {status['amount']:.2f} {status['currency']} "
          f"(prochain palier d'alerte : {status['next_level']:.0f}) ===")
    for provider, cost in status["by_provider"].items():
        print(f"  {provider:<11} {cost:.4f} $")
    if account and "balance" in account:
        print(f"  solde du compte OpenRouter : {account['balance']:.2f} $")
    for message in status["messages"]:
        print(f"  ALERTE — {message}")
    fresh = usage_log.new_spend_alerts(status)
    low = [m for m in status["messages"] if m.startswith("Solde OpenRouter bas")]
    if send and (fresh or low):
        telegram_notifier.send_report("Dépenses de modèles\n\n" + "\n".join(f"- {m}" for m in fresh + low))


def run_scan(tickers: list[str]) -> None:
    import opportunity

    cards, errors = opportunity.scan(tickers)
    print("\n=== Grille de lecture (part des critères de prudence remplis ; ne prédit pas une hausse) ===")
    for card in cards:
        month = card.ranges[1]
        print(
            f"  {card.ticker:<10} {card.score:>3}/100  {card.category:<28} risque {card.risk_level:<7} "
            f"fourchette à 1 mois : {fmt_price(month.low)} – {fmt_price(month.high)}"
        )
    for ticker, error in errors.items():
        print(f"  {ticker:<10} indisponible : {error}")


def run_evaluation() -> None:
    done = database.evaluate_due()
    if not done:
        print("Aucune recommandation à évaluer aujourd'hui.")
    for item in done:
        print(
            f"  {item['ticker']} ({item['verdict']} du {item['entry_date']}, {item['horizon_days']} j) : "
            f"{item['outcome']} — rendement {fmt_pct(item['return_pct'], digits=2)}"
            + (" — invalidation touchée" if item["invalidation_hit"] else "")
        )


def _reload(prediction_id: int) -> AnalysisResult | None:
    """Relit une recommandation enregistrée ; None si la ligne est illisible
    (par exemple enregistrée par une version plus ancienne du programme)."""
    try:
        return load_stored(database.get_prediction(prediction_id))
    except Exception as exc:
        log.warning("recommandation %s illisible (%s)", prediction_id, type(exc).__name__)
        return None


def analyse_tickers(tickers: list[str], args: argparse.Namespace) -> tuple[list[AnalysisResult], int]:
    """Analyse chaque actif ; une panne sur l'un n'empêche pas les autres."""
    results: list[AnalysisResult] = []
    failures = 0
    settings = get_settings()
    if not args.force:
        import usage_log

        if usage_log.spend_status(settings=settings, rate=usage_log.eur_per_usd())["over_budget"]:
            print(f"\nPlafond mensuel de {settings.monthly_budget_eur:.0f} EUR atteint : aucune analyse rédigée "
                  "n'est lancée (--force pour passer outre, MONTHLY_BUDGET_EUR pour le modifier).")
            return results, failures
    import preflight

    shown: set[str] = set()
    for position, ticker in enumerate(tickers):
        # Contrôle gratuit avant de payer quoi que ce soit, refait pour chaque actif : le solde baisse
        # au fil des analyses, et mieux vaut s'arrêter avant un actif que de le payer à moitié.
        report = preflight.check(1, settings)
        for note in report["notes"]:
            # Seules les dégradations sont gardées comme incidents, pas les constats favorables.
            if note not in shown and ("inutilisable" in note or "insuffisant" in note or "sans crédit" in note):
                database.record_incident("contrôle", note)
            if note not in shown:
                print(f"Contrôle : {note}")
            shown.add(note)
        if not report["ok"]:
            remaining = tickers[position:]
            for reason in report["blocking"]:
                print(f"\nAnalyse non lancée pour {', '.join(remaining)} — {reason}")
                database.record_incident(", ".join(remaining), f"Analyse non lancée — {reason}")
            return results, failures + len(remaining)
        settings = get_settings()  # le contrôle a pu basculer les modèles Claude vers OpenRouter
        if position == 0:
            print("Modèles : " + " ; ".join(f"{role} = {model} ({provider})" for role, (model, provider) in report["served_by"].items()))
        if not args.force and settings.analysis_every_days > 1:
            last = database.last_entry_date(ticker)
            age = (datetime.now(timezone.utc).date() - date.fromisoformat(last)).days if last else None
            if age is not None and age < settings.analysis_every_days:
                print(f"\n{ticker} : dernière analyse il y a {age} jour(s) ; la prochaine est prévue après "
                      f"{settings.analysis_every_days} jours (ANALYSIS_EVERY_DAYS). Aucun appel de modèle.")
                continue
        try:
            result = run_analysis(
                ticker,
                save=not args.no_save,
                skip_if_recorded=not args.force and not args.no_save,
                on_step=lambda name, t=ticker: log.info("%s : %s", t, name),
            )
        except (DataError, QuantError, LLMError) as exc:
            failures += 1
            log.error("%s : analyse impossible — %s", ticker, exc)
            database.record_incident(ticker, f"Analyse impossible — {exc}")
            continue
        except Exception as exc:  # une panne imprévue sur un actif ne doit pas arrêter les autres
            failures += 1
            log.exception("%s : erreur inattendue (%s)", ticker, type(exc).__name__)
            database.record_incident(ticker, f"Erreur inattendue ({type(exc).__name__}) — {exc}")
            continue

        if result.skipped:
            print(
                f"\n{ticker} : recommandation déjà enregistrée pour la séance du {result.quant.as_of} "
                "(aucun appel LLM). Utilisez --force pour relancer sans l'écraser."
            )
            reloaded = _reload(result.prediction_id)
            if reloaded is not None:
                reloaded.data = result.data
                results.append(reloaded)
            continue

        results.append(result)
        print("\n" + result.report_md)
        if not args.no_save and not result.saved:
            print(
                f"ATTENTION : une recommandation existait déjà pour la séance du {result.quant.as_of}. "
                "C'est elle, et non cette nouvelle analyse, qui reste enregistrée et sera évaluée."
            )
        if args.telegram:
            sent = telegram_notifier.send_report(result.report_md)
            print(f"Telegram : {'envoyé' if sent else 'non envoyé (voir les messages ci-dessus)'}")
    return results, failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyse de marché multi-agents (usage personnel).")
    parser.add_argument("tickers", nargs="*", help="symboles à analyser : SPY, BTC-USD, GC=F, BTC/USDT…")
    parser.add_argument("--watchlist", action="store_true", help="analyse la liste WATCHLIST du .env")
    parser.add_argument("--quant-only", action="store_true", help="statistiques seules, sans LLM")
    parser.add_argument("--evaluate", action="store_true", help="évalue les conseils arrivés à échéance")
    parser.add_argument("--stats", action="store_true", help="affiche le taux de réussite réel")
    parser.add_argument("--telegram", action="store_true", help="envoie chaque rapport sur Telegram")
    parser.add_argument("--html", action="store_true", help="génère la page docs/index.html")
    parser.add_argument("--scan", action="store_true", help="classe les actifs selon la grille de lecture (sans LLM)")
    parser.add_argument("--alerts", action="store_true", help="vérifie les alertes et les envoie avec --telegram")
    parser.add_argument("--no-save", action="store_true", help="n'enregistre pas la recommandation")
    parser.add_argument("--journal", action="store_true",
                        help="enregistre les fourchettes du jour et juge celles arrivées à échéance (sans LLM)")
    parser.add_argument("--check", action="store_true",
                        help="vérifie sans rien dépenser que les clés, les modèles et le solde permettent une analyse")
    parser.add_argument("--spend", action="store_true",
                        help="affiche la dépense de modèles du mois et signale les paliers franchis")
    parser.add_argument("--force", action="store_true", help="relance l'analyse même si elle existe déjà")
    parser.add_argument("-v", "--verbose", action="store_true", help="journal détaillé")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s : %(message)s",
    )

    # Majuscules et dédoublonnage : « aaa » et « AAA » ne font qu'une analyse.
    requested = list(args.tickers) + (list(get_settings().watchlist) if args.watchlist else [])
    tickers = list(dict.fromkeys(t.strip().upper() for t in requested if t.strip()))
    if not (tickers or args.evaluate or args.stats or args.html or args.alerts or args.journal or args.spend or args.check):
        parser.print_help()
        return 2

    if args.check:
        import preflight

        report = preflight.check(max(len(tickers), 1))
        print("\n=== Contrôle avant analyse (aucune dépense) ===")
        for role, (model, provider) in report["served_by"].items():
            print(f"  {role:<5} {model} — servi par {provider}")
        for line in report["notes"] + report["blocking"]:
            print(f"  {line}")
        print("  Résultat : " + ("l'analyse peut partir." if report["ok"] else "l'analyse ne partirait pas."))
        if not (args.evaluate or args.stats or args.html or args.alerts or args.journal or args.spend):
            return 0 if report["ok"] else 1

    if args.evaluate:
        try:
            run_evaluation()
        except Exception as exc:  # l'évaluation sera retentée à la prochaine exécution
            log.exception("évaluation interrompue (%s)", type(exc).__name__)
            _step_failed("évaluation", "Jugement des analyses passées interrompu", exc)

    if args.alerts:
        try:
            run_alerts(args.telegram)
        except Exception as exc:
            log.exception("vérification des alertes interrompue (%s)", type(exc).__name__)
            _step_failed("alertes", "Vérification des alertes interrompue", exc)

    if args.journal:
        try:
            run_journal(list(get_settings().watchlist), args.telegram)
        except Exception as exc:
            log.exception("journal des prévisions interrompu (%s)", type(exc).__name__)
            _step_failed("journal", "Journal des prévisions interrompu", exc)

    failures = 0
    results: list[AnalysisResult] = []
    if tickers and args.scan:
        run_scan(tickers)
    elif tickers and args.quant_only:
        for ticker in tickers:
            try:
                print_quant(ticker)
            except Exception as exc:
                failures += 1
                log.error("%s : %s", ticker, exc)
    elif tickers:
        results, failures = analyse_tickers(tickers, args)

    if args.spend:  # après les analyses, pour compter les appels qui viennent d'avoir lieu
        try:
            run_spend(args.telegram)
        except Exception as exc:
            log.exception("suivi des dépenses interrompu (%s)", type(exc).__name__)

    if args.html:
        # Actifs absents de cet appel (ou en panne aujourd'hui) : on affiche leur
        # dernière recommandation enregistrée plutôt que de les faire disparaître.
        shown = {r.ticker for r in results}
        for row in database.latest_per_ticker():
            if row["ticker"] not in shown:
                stored = _reload(row["id"])
                if stored is not None:
                    results.append(stored)
        try:
            path = html_report.write_html(results)
            print(f"Page HTML écrite : {path}")
        except Exception as exc:  # la page est un confort : son échec ne doit pas perdre l'analyse
            log.exception("page HTML non générée (%s)", type(exc).__name__)

    if args.stats:
        print_stats()

    # Échec seulement si tout a échoué : le workflow quotidien ne doit pas tomber
    # parce qu'un seul actif est momentanément indisponible.
    return 1 if tickers and failures == len(tickers) else 0


if __name__ == "__main__":
    sys.exit(main())
