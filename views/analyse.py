"""Page « Analyse d'un actif ».

Cinq onglets : rapport, statistiques, simulation d'un achat ou d'une vente,
actualités et risques, historique avec le taux de réussite réel du système.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

import charts
import database
import ui
import telegram_notifier
from agents import quant_agent
from agents.llm_client import LLMError
from agents.quant_agent import QuantError
from config import ROLES, get_settings
from data_provider import DataError, fetch_ohlcv
from orchestrator import AnalysisResult, load_stored, run_analysis
from report import fmt_pct, fmt_price, fmt_signed, sanitize, verdict_label
from simulation import simulate
from ui import page_header

settings = get_settings()

try:  # thème clair ou sombre de Streamlit, pour choisir les couleurs des graphiques
    THEME = "dark" if st.context.theme.type == "dark" else "light"
except Exception:
    THEME = "light"


def show(fig) -> None:
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


# --------------------------------------------------------------------------- #
# Barre latérale : lancement d'une analyse
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Nouvelle analyse")
    ticker = st.text_input(
        "Actif",
        value=settings.watchlist[0] if settings.watchlist else "SPY",
        help="Symbole Yahoo (SPY, AIR.PA, BTC-USD, GC=F) ou paire d'échange (BTC/USDT).",
    ).strip()
    save = st.checkbox("Enregistrer la recommandation", value=True)
    send_telegram = st.checkbox(
        "Envoyer le rapport sur Telegram",
        value=False,
        disabled=not telegram_notifier.is_configured(settings),
        help="Nécessite TELEGRAM_BOT_TOKEN et TELEGRAM_CHAT_ID dans le fichier .env.",
    )
    run_full = st.button("Analyse complète", type="primary", width="stretch")
    run_quant = st.button("Statistiques seules (sans LLM)", width="stretch")
    st.caption(
        "L'analyse complète fait trois appels LLM payants. Les statistiques seules sont gratuites."
    )
    st.divider()
    st.caption("Modèle de chaque agent")
    for role in ROLES:
        st.caption(f"{role} : `{settings.model_for(role)}` (effort {settings.effort_for(role)})")

if ticker and (run_full or run_quant):
    try:
        if run_quant:
            with st.spinner("Calcul des statistiques…"):
                quant, data = quant_agent.run(ticker, settings)
            st.session_state["result"] = AnalysisResult(ticker=ticker, quant=quant, data=data)
        else:
            with st.status("Analyse en cours…", expanded=True) as status:
                import portfolio as pf

                result = run_analysis(ticker, settings, save=save, on_step=st.write,
                                      position=pf.situation(ticker, settings))
                status.update(label="Analyse terminée", state="complete", expanded=False)
            st.session_state["result"] = result
            st.session_state["notice"] = None
            if save and not result.saved:
                recorded = database.get_prediction(result.prediction_id, settings.db_path)
                st.session_state["notice"] = (
                    f"Analyse NON enregistrée : une recommandation existait déjà pour la séance du "
                    f"{result.quant.as_of} ({verdict_label(recorded['verdict'], settings.display_mode)}, "
                    f"confiance {recorded['confidence']}/100). C'est elle qui sera évaluée ; "
                    "celle affichée ici n'entre pas dans les statistiques."
                )
            if send_telegram:
                sent = telegram_notifier.send_report(result.report_md, settings)
                st.toast("Rapport envoyé sur Telegram" if sent else "Envoi Telegram impossible")
    except (DataError, QuantError, LLMError) as exc:
        st.error(f"Analyse impossible : {exc}")
    except Exception as exc:  # panne imprévue : un message clair plutôt qu'une trace technique
        st.error(f"Analyse interrompue par une erreur inattendue ({type(exc).__name__}) : {exc}")

result: AnalysisResult | None = st.session_state.get("result")
if st.session_state.get("notice"):  # reste visible tant que cette analyse est affichée
    st.warning(st.session_state["notice"])

page_header(
    "Analyse détaillée d'un actif",
    "Statistiques, test de la méthode, simulation, puis rapport des quatre agents avec thèse, contradiction "
    "et verdict. Aucun ordre n'est exécuté.",
    "Décider",
)

tab_report, tab_stats, tab_sim, tab_news, tab_history = st.tabs(
    ["Rapport", "Statistiques", "Simulation", "Actualités et risques", "Historique"]
)

# --------------------------------------------------------------------------- #
# Rapport
# --------------------------------------------------------------------------- #
with tab_report:
    if result is None:
        st.info("Choisissez un actif dans la barre latérale, puis lancez une analyse.")
    elif result.reco is None:
        st.info("Statistiques calculées. Lancez une « Analyse complète » pour obtenir le rapport.")
    else:
        reco = result.reco
        label = verdict_label(reco.verdict, settings.display_mode)
        ui.badge(label)
        ui.kpi_row([
            {"label": "Confiance", "value": f"{reco.confidence}/100",
             "hint": f"plafond statistique : {reco.confidence_cap}"},
            {"label": "Seuil d'invalidation", "value": fmt_price(reco.invalidation_price),
             "hint": reco.invalidation_label or "sans objet pour ce verdict"},
            {"label": "Taille de position", "value": fmt_pct(reco.position_size_pct, False), "hint": reco.size_meaning},
            {"label": "Dernier cours", "value": fmt_price(result.quant.last_close),
             "hint": f"clôture du {result.quant.as_of}"},
        ])
        st.markdown(result.report_md)
        st.download_button(
            "Télécharger le rapport (Markdown)",
            result.report_md,
            file_name=f"rapport_{result.ticker.replace('/', '-')}_{result.quant.as_of}.md",
        )

# --------------------------------------------------------------------------- #
# Statistiques
# --------------------------------------------------------------------------- #
with tab_stats:
    if result is None:
        st.info("Aucune analyse en cours.")
    else:
        quant = result.quant
        ind = quant.indicators
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Dernier cours", fmt_price(quant.last_close), help=f"Séance du {quant.as_of}")
        c2.metric("Tendance", ind.trend)
        c3.metric("RSI 14", f"{ind.rsi14:.1f}".replace(".", ","), help=ind.rsi_zone)
        c4.metric("ATR", fmt_pct(ind.atr_pct, False, 2), help="Amplitude quotidienne moyenne, en % du cours")
        c5.metric("Plafond de confiance", f"{quant.confidence_cap}/100", help=quant.confidence_cap_reason)

        if result.data is not None:
            show(charts.price_figure(result.data, quant.ticker, result.reco, THEME))
            left, right = st.columns(2)
            with left:
                show(charts.rsi_figure(result.data, THEME))
            with right:
                show(charts.macd_figure(result.data, THEME))

        st.subheader("Probabilités historiques")
        st.caption(
            f"{quant.n_analogs} configurations similaires parmi {quant.n_candidates} séances "
            f"depuis le {quant.history_start}. Comparez toujours la probabilité au taux de base."
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Horizon": f"{h.days} jours",
                        "Hausse retenue (%)": h.prob_up_adjusted_pct,
                        "Hausse, configurations similaires (%)": h.prob_up_pct,
                        "IC 95 % bas": h.ci_low_pct,
                        "IC 95 % haut": h.ci_high_pct,
                        "Taux de base (%)": h.base_rate_up_pct,
                        "Valeur p": h.p_value,
                        "Rendement moyen (%)": h.mean_return_pct,
                        "Gain moyen (%)": h.avg_gain_pct,
                        "Perte moyenne (%)": h.avg_loss_pct,
                        "Gain/perte": h.reward_risk,
                        "Pire cas (%)": h.worst_pct,
                    }
                    for h in quant.horizons
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        st.subheader("La méthode a-t-elle fonctionné sur cet actif ?")
        if quant.backtest is None:
            st.warning("Historique trop court pour tester la méthode : ses probabilités ne sont pas validées.")
        else:
            bt = quant.backtest
            (st.success if bt.has_skill else st.warning)(bt.conclusion)
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Horizon": f"{b.days} jours",
                            "Dates testées": b.n_dates,
                            "Erreur de la méthode": b.brier_model,
                            "Erreur du taux de base": b.brier_base,
                            "Écart (%)": b.skill_pct,
                            "Écart significatif": "oui" if b.significant else "non",
                            "Crédit accordé (%)": round(b.blend_weight * 100),
                        }
                        for b in bt.horizons
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                f"Test glissant du {bt.start} au {bt.end} : à chaque date, le calcul est refait avec les "
                "seules données connues ce jour-là, puis comparé à ce qui s'est produit. La « hausse "
                "retenue » n'accorde aux configurations similaires que le crédit que ce test justifie."
            )
        left, right = st.columns(2)
        with left:
            show(charts.distribution_figure(quant, 7, THEME))
        with right:
            show(charts.distribution_figure(quant, 30, THEME))

        st.subheader("Risque")
        rk = quant.risk
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Pire baisse historique", fmt_pct(rk.max_drawdown_pct))
        c2.metric("Baisse actuelle depuis le plus haut", fmt_pct(rk.current_drawdown_pct))
        c3.metric("Perte dépassée 1 fois sur 20 (30 j)", fmt_pct(rk.var5_30d_pct, digits=2))
        c4.metric("Volatilité vs historique", f"{rk.atr_pct_percentile:.0f}e centile")

        left, right = st.columns(2)
        with left:
            st.subheader("Niveaux d'invalidation")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Sens": lv.side,
                            "Niveau": lv.label,
                            "Prix": lv.price,
                            "Distance (%)": lv.distance_pct,
                            "Taille pleine (% du capital)": lv.base_size_pct,
                        }
                        for lv in quant.levels
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
        with right:
            st.subheader("Contexte inter-marchés")
            if quant.context:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Repère": c.label,
                                "Niveau": c.last,
                                "Variation 20 séances": f"{c.change_20d:+.2f} {c.change_unit}",
                                "Corrélation 60 séances": c.corr_60d,
                                "Corrélation en stress": c.corr_stress,
                            }
                            for c in quant.context
                        ]
                    ),
                    hide_index=True,
                    width="stretch",
                )
            else:
                st.caption("Repères indisponibles.")
        with st.expander("Limites de ces statistiques"):
            for limit in quant.limits:
                st.markdown(f"- {limit}")

# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
with tab_sim:
    if result is None:
        st.info("Aucune analyse en cours.")
    else:
        quant = result.quant
        st.caption(
            "La simulation rejoue votre position sur les trajectoires réelles qui ont suivi les "
            f"{quant.n_analogs} configurations passées les plus proches. C'est un éventail de résultats "
            "déjà observés, pas une prévision."
        )
        default_direction = 1 if result.reco is not None and result.reco.verdict == "VENDRE" else 0
        c1, c2, c3, c4 = st.columns(4)
        amount = c1.number_input("Montant engagé", min_value=10.0, value=1000.0, step=100.0)
        direction = c2.radio("Opération", ["achat", "vente"], index=default_direction, horizontal=True)
        side_levels = [lv for lv in quant.levels if lv.side == direction]
        options = ["Aucun stop"] + [f"{lv.label} — {fmt_price(lv.price)}" for lv in side_levels]
        preselected = 0
        if result.reco is not None and result.reco.invalidation_key:
            preselected = next(
                (i + 1 for i, lv in enumerate(side_levels) if lv.key == result.reco.invalidation_key), 0
            )
        elif side_levels:
            preselected = 1
        choice = c3.selectbox("Invalidation utilisée comme stop", options, index=preselected)
        leverage = c4.slider("Effet de levier", 1.0, 5.0, 1.0, 0.5)
        cost = st.slider(
            "Coût d'un aller-retour (frais, écart achat/vente, glissement), en %",
            0.0, 2.0, float(settings.round_trip_cost_pct), 0.05,
        )
        stop = side_levels[options.index(choice) - 1].distance_pct if choice != "Aucun stop" else None

        sim = simulate(
            quant.paths, amount, direction, stop, leverage, cost, settings.financing_rate_pct
        )
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Résultat positif à 30 j", fmt_pct(sim.prob_gain_pct, False))
        m2.metric("Résultat médian", fmt_signed(sim.median_final))
        m3.metric("Pire cas", fmt_signed(sim.worst_final))
        m4.metric("Stop touché", fmt_pct(sim.stopped_pct, False) if sim.stopped_pct is not None else "—")
        m5.metric("Mise perdue en totalité", fmt_pct(sim.liquidated_pct, False))
        show(charts.simulation_figure(sim, quant.currency, THEME))
        if direction == "vente":
            st.caption(
                "Vente : le résultat est positif quand le cours baisse. Pour une position que vous "
                "détenez déjà, il se lit comme la perte évitée (ou le gain manqué) en allégeant."
            )
        if leverage > 1:
            st.warning(
                f"Avec un levier de {leverage:g}, une variation contraire de "
                f"{fmt_pct(100 / leverage, False)} efface la mise. Coût de financement retenu : "
                f"{fmt_pct(settings.financing_rate_pct, False)} par an sur la part empruntée."
            )
        with st.expander("Résultat final de chaque trajectoire"):
            st.dataframe(
                pd.DataFrame({"Date de la configuration": quant.paths.dates, "Résultat à 30 j": sim.final}),
                hide_index=True,
                width="stretch",
            )

# --------------------------------------------------------------------------- #
# Actualités et risques
# --------------------------------------------------------------------------- #
with tab_news:
    if result is None or result.news is None:
        st.info("Lancez une « Analyse complète » pour lire les actualités et l'avis du contradicteur.")
    else:
        # Textes de LLM : neutralisés comme dans le rapport (pas de faux titre ni de faux tableau).
        news = result.news.model_copy(
            update={"analyse": sanitize(result.news.analyse) if result.news.analyse else None}
        )
        risk = sanitize(result.risk)
        left, right = st.columns(2)
        with left:
            st.subheader("Actualités")
            if news.analyse is None:
                st.warning("Aucune actualité exploitable n'a pu être récupérée.")
            else:
                a = news.analyse
                st.metric("Sentiment", a.sentiment, help=f"Score {a.score_sentiment:+d} sur 100")
                st.write(a.resume)
                st.markdown(f"**Lecture macro** — {a.lecture_macro}")
                st.markdown("**Catalyseurs**")
                for c in a.catalyseurs:
                    st.markdown(f"- **{c.titre}** ({c.impact}, échéance : {c.echeance}) — {c.description}")
                st.markdown("**Risques macroéconomiques**")
                for item in a.risques_macro:
                    st.markdown(f"- {item}")
                st.caption(f"Couverture de l'actif par les titres : {a.couverture}. {a.limites}")
            if news.sources_en_echec:
                st.caption("Sources non lues : " + ", ".join(news.sources_en_echec))
        with right:
            st.subheader(f"Avocat du diable — risque {risk.niveau_risque}")
            st.markdown(f"**Objection principale** — {risk.argument_le_plus_fort}")
            for title, items in (
                ("Failles de la thèse haussière", risk.failles_these_haussiere),
                ("Fragilité des statistiques", risk.fragilite_statistiques),
                ("Risques de queue", risk.risques_de_queue),
                ("Biais à surveiller", risk.biais_cognitifs),
            ):
                st.markdown(f"**{title}**")
                for item in items:
                    st.markdown(f"- {item}")
            st.markdown("**Scénarios de baisse brutale**")
            for s in risk.scenarios_baisse:
                st.markdown(f"- **{s.titre}** (gravité {s.gravite}) — {s.declencheur} {s.mecanisme}")
        st.subheader(f"Titres lus ({news.n_titres})")
        st.dataframe(
            pd.DataFrame([t.model_dump() for t in news.titres]).rename(
                columns={
                    "title": "Titre", "source": "Source", "published": "Publication (UTC)",
                    "category": "Catégorie", "link": "Lien",
                }
            ),
            hide_index=True,
            width="stretch",
            column_config={"Lien": st.column_config.LinkColumn("Lien", display_text="ouvrir")},
        )

# --------------------------------------------------------------------------- #
# Historique et auto-évaluation
# --------------------------------------------------------------------------- #
with tab_history:
    if st.button("Évaluer les conseils arrivés à échéance"):
        try:
            done = database.evaluate_due(db_path=settings.db_path)
            st.success(f"{len(done)} évaluation(s) tranchée(s).")
        except Exception as exc:
            st.error(f"Évaluation impossible : {exc}")

    perf = database.performance(settings.db_path)
    c1, c2, c3 = st.columns(3)
    for column, horizon in ((c1, 7), (c2, 30)):
        stats = perf["global"].get(horizon)
        if stats and stats["n"]:
            column.metric(
                f"Taux de réussite à {horizon} jours",
                fmt_pct(stats["taux_reussite_pct"], False),
                help=f"{stats['gagnantes']} gagnantes sur {stats['n']} évaluées",
            )
        else:
            column.metric(f"Taux de réussite à {horizon} jours", "—", help="Aucune évaluation échue")
    c3.metric("Évaluations en attente", perf["en_attente"])
    st.caption(
        "Un taux de réussite ne veut rien dire sur quelques conseils : il faut plusieurs dizaines "
        "d'évaluations avant d'en tirer une conclusion."
    )
    if perf["par_verdict"]:
        st.dataframe(pd.DataFrame(perf["par_verdict"]), hide_index=True, width="stretch")

    rows = database.list_predictions(200, settings.db_path)
    if not rows:
        st.info("Aucune recommandation enregistrée pour l'instant.")
    else:
        st.dataframe(pd.DataFrame(rows).drop(columns=["created_at"]), hide_index=True, width="stretch")
        labels = {f"{r['entry_date']} — {r['ticker']} — {r['verdict']}": r["id"] for r in rows}
        selected = st.selectbox("Revoir une recommandation", list(labels))
        row = database.get_prediction(labels[selected], settings.db_path)
        if st.button("Afficher le cours depuis ce conseil"):
            try:
                start = pd.Timestamp(row["entry_date"]) - pd.Timedelta(days=30)
                prices, _ = fetch_ohlcv(row["ticker"], start=start.to_pydatetime())
                show(charts.realized_figure(prices, row, THEME))
            except DataError as exc:
                st.error(f"Cours indisponibles : {exc}")
        with st.expander("Rapport d'origine"):
            st.markdown(row["report_md"] or "_Rapport indisponible._")
