"""Page Opportunités et alertes : fiche simple d'un actif, scanner d'une liste, alertes."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import alerts
import opportunity as op
import portfolio as pf
import telegram_notifier
from config import get_settings
from report import fmt_price
from ui import money

st.set_page_config(page_title="Opportunités et alertes", page_icon="🔎", layout="wide")
settings = get_settings()
BASE = settings.base_currency

st.title("Opportunités et alertes")
tab_card, tab_scan, tab_alerts = st.tabs(["Fiche d'un actif", "Scanner une liste", "Alertes"])

held = {t.ticker for t in pf.list_transactions()}


def pct(value: float, signed: bool = True) -> str:
    return (f"{value:+.1f} %" if signed else f"{value:.1f} %").replace(".", ",")


def show_card(card: op.AssetCard) -> None:
    """Fiche lisible d'un coup d'œil ; le détail est replié."""
    st.subheader(f"{card.ticker} — {card.name}")
    st.markdown(f"### {card.category}")
    st.caption(f"Parce que {card.category_reason}. Une piste à étudier, jamais une garantie.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Cours", f"{fmt_price(card.price)} {card.currency}", help=f"Clôture du {card.as_of}")
    c2.metric("Grille de lecture", f"{card.score}/100", help="Part des critères de prudence remplis. Ne prédit pas une hausse.")
    c3.metric("Risque", card.risk_level, help=f"Volatilité prévue : {card.volatility_pct} % par an")

    st.markdown("**Où le cours peut aller (fourchettes à 80 %)**")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Horizon": r.horizon, "Borne basse": fmt_price(r.low), "Borne haute": fmt_price(r.high),
                    "En %": f"{pct(r.low_pct)} à {pct(r.high_pct)}",
                    "Hausse dans le passé": pct(r.base_rate_up_pct, False),
                    "Risque de perdre 10 % ou plus": pct(r.prob_loss_10_pct, False),
                }
                for r in card.ranges
            ]
        ),
        hide_index=True, width="stretch",
    )
    st.caption(
        "Fourchettes tirées de la volatilité récente ; sur vingt ans, elles ont contenu le cours environ 4 fois "
        "sur 5. « Hausse dans le passé » : fréquence historique de hausse de cet actif sur la durée indiquée, "
        "pas une prévision — aucun modèle testé ne fait mieux que ce taux de base."
    )

    left, right = st.columns(2)
    with left:
        st.markdown("**Points remplis par thème**")
        for component, maximum in card.component_max.items():
            points = card.component_scores[component]
            st.progress(points / maximum, text=f"{component.capitalize()} : {points:g} sur {maximum:g}")
    with right:
        if card.invalidation:
            st.markdown(f"**Seuil d'invalidation** : {fmt_price(card.invalidation)} {card.currency} (2 ATR sous le cours).")
        st.markdown("**Scénarios d'entrée**")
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
    with st.expander("Détail des critères"):
        st.dataframe(
            pd.DataFrame(
                [{"Thème": c.component, "Critère": c.label,
                  "Rempli": {1.0: "oui", 0.5: "à moitié", 0.0: "non"}[c.passed], "Valeur": c.detail} for c in card.checks]
            ),
            hide_index=True, width="stretch",
        )
    for note in card.notes:
        st.caption(note)
    st.caption("Analyse technique détaillée, statistiques et rapport complet : page « app » (analyse d'un actif).")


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
        "Les alertes sont vérifiées chaque soir par le workflow et envoyées sur Telegram. Une règle ne parle "
        "qu'une fois par séance, puis se tait pendant sa période de silence."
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
