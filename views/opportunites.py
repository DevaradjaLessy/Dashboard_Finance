"""Page Opportunités et alertes : fiche simple d'un actif, scanner d'une liste, alertes."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import alerts
import opportunity as op
import portfolio as pf
import telegram_notifier
from config import get_settings
from report import fmt_price, verdict_label
import charts
import ui
from ui import money, page_header, show, theme

settings = get_settings()
BASE = settings.base_currency

page_header(
    "Opportunités et alertes",
    "Regardez un actif et sachez en une minute si les conditions méritent d'être étudiées, où le cours "
    "peut aller et ce que vous risquez.",
    "Décider",
)
tab_card, tab_scan, tab_alerts = st.tabs(["Fiche d'un actif", "Scanner une liste", "Alertes"])

held = {t.ticker for t in pf.list_transactions()}


def pct(value: float, signed: bool = True) -> str:
    return (f"{value:+.1f} %" if signed else f"{value:.1f} %").replace(".", ",")


REGIME_TONES = {"calme": "good", "tendu": "warning", "crise": "serious"}


def show_card(card: op.AssetCard) -> None:
    """Fiche lisible d'un coup d'œil ; le détail est replié."""
    ui.asset_hero(
        card.name, card.ticker, fmt_price(card.price), card.currency, card.as_of, card.category, card.category_reason,
        ["détenu"] if card.ticker in held else None,
    )
    month = card.ranges[1]
    ui.kpi_row([
        {"label": "Grille de lecture", "value": f"{card.score}/100",
         "hint": "critères de prudence remplis ; ne prédit pas une hausse"},
        {"label": "Risque", "value": card.risk_level, "tone": ui.RISK_TONES.get(card.risk_level),
         "hint": f"volatilité prévue : {card.volatility_pct:.1f} % par an".replace(".", ",")},
        {"label": "Fourchette à 1 mois", "value": f"{pct(month.low_pct)} à {pct(month.high_pct)}",
         "hint": f"de {fmt_price(month.low)} à {fmt_price(month.high)}"},
        {"label": "Régime de volatilité", "value": card.regime or "—", "tone": REGIME_TONES.get(card.regime),
         "hint": card.regime_detail},
        {"label": "Seuil d'invalidation", "value": fmt_price(card.invalidation) if card.invalidation else "—",
         "hint": "2 ATR sous le cours"},
    ])

    left, right = st.columns([3, 2])
    with left:
        show(charts.range_figure(card.ranges, card.price, card.currency, theme()))
        st.caption(
            "Testées de 2010 à 2026 sur 254 actifs, ces fourchettes ont contenu le cours 77 à 79 fois sur 100, et il est "
            "passé sous la borne basse environ 1 fois sur 10. Elles disent jusqu'où le cours peut aller, pas dans quel "
            "sens : aucun modèle testé ne prévoit le sens mieux que le taux de base, de 1 semaine à 12 mois."
        )
    with right:
        ui.section("Critères remplis par thème")
        ui.score_bars(card.component_scores, card.component_max)

    ui.section("Horizon par horizon")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Horizon": r.horizon, "Borne basse": fmt_price(r.low), "Borne haute": fmt_price(r.high),
                    "En %": f"{pct(r.low_pct)} à {pct(r.high_pct)}",
                    "Hausse dans le passé": pct(r.base_rate_up_pct, False),
                    "Risque de perdre 10 % ou plus": pct(r.prob_loss_10_pct, False),
                    "Appui": "passé de l'actif" if r.calibrated else "surtout la référence multi-actifs",
                }
                for r in card.ranges
            ]
        ),
        hide_index=True, width="stretch",
    )
    st.caption(
        "« Hausse dans le passé » : fréquence historique de hausse de cet actif sur la durée indiquée ; "
        "ce n'est pas une prévision."
    )

    ui.section("Scénarios d'entrée")
    if card.scenarios:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Scénario": s.label, "Entrée": fmt_price(s.entry), "Stop": fmt_price(s.stop),
                        "Niveau haut plausible": fmt_price(s.target), "Gain / risque": s.reward_risk,
                        "Chance d'y arriver avant le stop": pct(s.neutral_hit_prob_pct, False),
                        "Quantité": s.quantity, f"Montant ({BASE})": s.amount,
                        f"Perte au stop ({BASE})": s.loss_at_stop, f"Gain au niveau haut ({BASE})": s.gain_at_target,
                    }
                    for s in card.scenarios
                ]
            ),
            hide_index=True, width="stretch",
        )
        st.caption(
            "« Niveau haut plausible » : borne haute de la fourchette à 3 mois, pas un objectif de cours. "
            "« Chance d'y arriver avant le stop » : estimation sans tendance supposée ; un ratio gain/risque "
            "élevé se paie toujours par une chance faible, et l'espérance est nulle avant frais. "
            "Montants calculés pour le capital indiqué, frais et écart achat/vente inclus, hors change."
        )
    with st.expander("Détail des critères de la grille"):
        st.dataframe(
            pd.DataFrame(
                [{"Thème": c.component, "Critère": c.label,
                  "Rempli": {1.0: "✓ oui", 0.5: "◔ à moitié", 0.0: "✗ non"}[c.passed], "Valeur": c.detail} for c in card.checks]
            ),
            hide_index=True, width="stretch",
        )
    with st.expander("Comment lire cette fiche"):
        for note in card.notes:
            st.markdown(f"- {note}")
    advanced_analysis(card)
    st.page_link("views/analyse.py", label="Ouvrir l'analyse détaillée (statistiques, test glissant, simulation)", icon="📈")


def advanced_analysis(card: op.AssetCard) -> None:
    """Analyse à plusieurs modèles, lancée seulement sur demande : c'est elle qui coûte."""
    import portfolio as pf
    from agents.llm_client import LLMError
    from orchestrator import run_analysis

    ui.section("Analyse avancée, avant de décider")
    lineup = " · ".join(f"{label} : {settings.model_for(role)}"
                        for role, label in (("news", "actualités"), ("risk", "avocat du diable"), ("cio", "décision")))
    st.caption(
        "Trois modèles se répartissent le travail (" + lineup + "). Vous obtenez la thèse haussière et baissière, trois "
        "scénarios, le niveau qui invaliderait l'idée, une taille de position et une conclusion adaptée à votre situation "
        "(actif détenu ou non). Coût : environ 0,40 $ par analyse. Elle ne prédit pas le sens du cours : elle vérifie "
        "qu'une décision résiste à la contradiction."
    )
    if not settings.has_llm_key("cio"):
        st.info("Aucune clé de modèle n'est configurée (OPENROUTER_API_KEY ou ANTHROPIC_API_KEY dans le fichier .env).")
        return
    if st.button(f"Lancer l'analyse avancée de {card.ticker}", key=f"advanced-{card.ticker}"):
        import preflight

        check = preflight.check(1, settings)  # gratuit : clés, modèles, solde
        for note in check["notes"]:
            st.caption(note)
        if not check["ok"]:
            for reason in check["blocking"]:
                st.error(f"Analyse non lancée — {reason}")
            return
        try:
            with st.status("Analyse avancée en cours…", expanded=True) as status:
                result = run_analysis(card.ticker, settings, on_step=st.write, position=pf.situation(card.ticker, settings))
                status.update(label="Analyse terminée", state="complete", expanded=False)
            st.session_state["advanced"] = (card.ticker, result.reco.verdict, result.reco.confidence, result.report_md)
        except LLMError as exc:
            st.error(f"Analyse impossible : {exc}")
        except Exception as exc:
            st.error(f"Analyse interrompue ({type(exc).__name__}) : {exc}")
    stored = st.session_state.get("advanced")
    if stored and stored[0] == card.ticker:
        ticker, verdict, confidence, report_md = stored
        tone = {"INVESTIR": "good", "VENDRE": "serious"}.get(verdict)
        ui.badge(f"{verdict_label(verdict, settings.display_mode)} · confiance {confidence}/100", tone)
        with st.expander("Lire le rapport complet", expanded=True):
            st.markdown(report_md)
        st.caption("Analyse enregistrée : elle sera jugée à 7 et 30 jours sur les cours réels (onglet historique de l'analyse détaillée).")


# --------------------------------------------------------------------------- #
with tab_card:
    c1, c2 = st.columns([2, 1])
    ticker = c1.text_input("Actif", settings.watchlist[0] if settings.watchlist else "SPY").strip().upper()
    capital = c2.number_input(f"Capital pour les scénarios ({BASE})", min_value=100.0, value=10_000.0, step=1000.0)
    if st.button("Voir la fiche", type="primary") and ticker:
        with st.spinner("Analyse…"):
            cards, errors = op.scan([ticker], held, capital, settings)
        st.session_state["card"] = cards[0] if cards else None
        for name, error in errors.items():
            st.error(f"{name} : {error}")
    if st.session_state.get("card") is not None:
        show_card(st.session_state["card"])

# --------------------------------------------------------------------------- #
with tab_scan:
    st.caption(
        "Classe une liste d'actifs selon la part des critères de prudence qu'ils remplissent. "
        "Ce classement oriente votre attention ; il ne désigne pas les futurs gagnants."
    )
    default = ", ".join(dict.fromkeys(list(settings.watchlist) + sorted(held)))
    raw = st.text_area("Actifs à scanner (séparés par des virgules)", default)
    if st.button("Scanner", type="primary"):
        tickers = [t.strip().upper() for t in raw.replace("\n", ",").split(",") if t.strip()][:30]
        progress = st.progress(0.0, text="Analyse…")
        cards, errors = [], {}
        for position, name in enumerate(tickers):
            found, failed = op.scan([name], held, 10_000.0, settings)
            cards += found
            errors |= failed
            progress.progress((position + 1) / len(tickers), text=f"{name} analysé")
        progress.empty()
        st.session_state["scan"] = (sorted(cards, key=lambda c: -c.score), errors)
    if "scan" in st.session_state:
        cards, errors = st.session_state["scan"]
        for name, error in errors.items():
            st.warning(f"{name} : {error}")
        if cards:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Actif": c.ticker, "Nom": c.name, "Conclusion": c.category, "Grille (/100)": c.score,
                            **{k.capitalize(): f"{c.component_scores[k]:g}/{c.component_max[k]:g}" for k in c.component_max},
                            "Fourchette à 1 mois": f"{pct(c.ranges[1].low_pct)} à {pct(c.ranges[1].high_pct)}",
                            "Risque": c.risk_level, "Détenu": "oui" if c.ticker in held else "",
                        }
                        for c in cards
                    ]
                ),
                hide_index=True, width="stretch",
            )
            chosen = st.selectbox("Ouvrir une fiche", [c.ticker for c in cards])
            show_card(next(c for c in cards if c.ticker == chosen))

# --------------------------------------------------------------------------- #
with tab_alerts:
    st.caption(
        "Une règle ne parle qu'une fois par séance, puis se tait pendant sa période de silence. Le workflow du soir "
        "vérifie les règles de la base du dépôt : pour qu'il voie une règle ajoutée ici, envoyez predictions_log.db "
        "sur GitHub (git add, commit, push), ou vérifiez les alertes depuis cette page."
    )
    with st.form("new_rule", clear_on_submit=True):
        c1, c2, c3, c4 = st.columns([1, 2, 1, 1])
        rule_ticker = c1.text_input("Actif").strip().upper()
        kind = c2.selectbox("Alerte", list(alerts.KINDS), format_func=lambda k: alerts.KINDS[k])
        threshold = c3.number_input("Seuil", min_value=0.0, value=0.0, format="%.4f",
                                    help="Prix, niveau de RSI, multiple ou pourcentage selon l'alerte. Inutile pour un croisement.")
        cooldown = c4.number_input("Silence (jours)", min_value=1, value=7)
        note = st.text_input("Rappel (facultatif)", help="Ce que vous comptez faire si l'alerte se déclenche.")
        if st.form_submit_button("Ajouter l'alerte", type="primary"):
            try:
                alerts.add_rule(alerts.Rule(ticker=rule_ticker, kind=kind, threshold=threshold or None,
                                            cooldown_days=int(cooldown), note=note))
                st.rerun()
            except alerts.AlertError as exc:
                st.error(f"Alerte refusée : {exc}")

    rules = alerts.list_rules()
    if rules:
        st.dataframe(
            pd.DataFrame(
                [{"N°": r.id, "Actif": r.ticker, "Alerte": alerts.KINDS.get(r.kind, r.kind), "Seuil": r.threshold,
                  "Silence (jours)": r.cooldown_days, "Rappel": r.note} for r in rules]
            ),
            hide_index=True, width="stretch",
        )
        c1, c2, c3 = st.columns([1, 1, 2])
        target = c1.selectbox("Supprimer l'alerte n°", [r.id for r in rules])
        if c2.button("Supprimer"):
            alerts.delete_rule(target)
            st.rerun()
        if c3.button("Vérifier les alertes maintenant"):
            with st.spinner("Vérification…"):
                messages, errors = alerts.check_all()
            for name, error in errors.items():
                st.warning(f"{name} : {error}")
            if not messages:
                st.info("Aucune nouvelle alerte.")
            for message in messages:
                st.warning(message)
            if messages and telegram_notifier.is_configured(settings):
                telegram_notifier.send_report("Alertes\n\n" + "\n".join(f"- {m}" for m in messages), settings)
    else:
        st.info("Aucune alerte définie.")

    transactions, market, assets = pf.load(settings)
    if market is not None:
        losses = alerts.portfolio_loss_alerts(pf.summarize(transactions, market, assets))
        for message in losses:
            st.error(message)

    events = alerts.recent_events()
    if events:
        st.subheader("Dernières alertes déclenchées")
        st.dataframe(pd.DataFrame(events).rename(columns={"bar_date": "Séance", "ticker": "Actif", "message": "Alerte"}),
                     hide_index=True, width="stretch")
