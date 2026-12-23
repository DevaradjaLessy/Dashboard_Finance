"""Page Portefeuille : positions, performance face à l'indice, risque, taille de position."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

import charts
import portfolio as pf
import portfolio_risk as pr
from config import get_settings
from data_provider import fetch_closed_ohlcv, get_metadata
from ui import money, page_header, show, signed_money, theme

settings = get_settings()
BASE = settings.base_currency
THEME = theme()

page_header(
    "Portefeuille",
    "Vos positions, leur performance face à un indice et leur risque. Ces données restent sur cette "
    "machine : le fichier portfolio.db n'est jamais envoyé sur GitHub.",
    "Piloter",
)

try:
    transactions, market, assets = pf.load(settings)
except Exception as exc:
    st.error(f"Portefeuille illisible : {exc}")
    st.stop()

tab_overview, tab_journal, tab_risk, tab_size, tab_cards = st.tabs(
    ["Vue d'ensemble", "Transactions", "Risque", "Taille de position", "Fiches des actifs"]
)

summary = None
if market is not None:
    try:
        summary = pf.summarize(transactions, market, assets)
    except pf.PortfolioError as exc:
        st.error(
            f"Portefeuille non calculable : {exc}. Corrigez ou supprimez la ligne en cause dans l'onglet "
            "« Transactions »."
        )

# --------------------------------------------------------------------------- #
# Vue d'ensemble
# --------------------------------------------------------------------------- #
with tab_overview:
    if summary is None and not transactions:
        st.info("Aucune opération enregistrée. Ajoutez votre premier achat dans l'onglet « Transactions ».")
    elif summary is None:
        st.info("Corrigez le journal pour afficher la vue d'ensemble.")
    else:
        for ticker, error in market.errors.items():
            st.warning(f"Données indisponibles pour {ticker} : {error}")
        for note in summary.notes:
            st.warning(note)
        if summary.late:
            st.info(
                "Cours en retard (la source n'a pas publié les dernières séances) : "
                + ", ".join(summary.late) + ". La valeur du portefeuille est approximative."
            )
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Valeur", money(summary.value_base, BASE), help=f"Cours du {summary.as_of}")
        c2.metric("Plus-value latente", signed_money(summary.unrealized_base, BASE),
                  help="Sur les titres encore détenus, change inclus")
        c3.metric("Plus-values encaissées", signed_money(summary.realized_base, BASE))
        c4.metric("Dividendes reçus", money(summary.dividends_base, BASE))
        c5.metric("Frais payés", money(summary.fees_base, BASE))

        st.subheader("Positions")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Actif": p.ticker, "Nom": p.name, "Classe": p.asset_class, "Quantité": p.quantity,
                        "Prix de revient": p.avg_cost, "Dernier cours": p.last_price, "Devise": p.currency,
                        "Cours du": p.price_date, f"Valeur ({BASE})": p.value_base,
                        f"Plus-value ({BASE})": p.pnl_base, "Plus-value (%)": p.pnl_pct,
                        "Dont hors change (%)": p.pnl_local_pct, "Poids (%)": p.weight_pct,
                        "Cours périmé": "oui" if p.stale else "",
                    }
                    for p in summary.positions if p.quantity > 0
                ]
            ),
            hide_index=True, width="stretch",
        )

        try:
            history = pf.value_history(transactions, market)
        except (pf.PortfolioError, KeyError) as exc:
            st.warning(f"Historique de performance indisponible : {exc}")
            history = pd.DataFrame()
        benchmark = market.adjusted.get(settings.benchmark)
        benchmark_base = None
        if benchmark is not None:
            currency = market.meta.get(settings.benchmark, {}).get("currency") or BASE
            try:
                benchmark_base = pf.to_base(benchmark, currency, market)
            except KeyError:
                st.caption(f"Indice de référence {settings.benchmark} : taux de change indisponible.")
        if not history.empty:
            st.subheader(f"Performance face à l'indice de référence ({settings.benchmark})")
            table = pf.performance_table(history["index"], benchmark_base)
            st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
            equivalent = pf.benchmark_equivalent(history, benchmark_base) if benchmark_base is not None else None
            show(charts.history_figure(history, equivalent, BASE, THEME))
            if equivalent is not None and len(equivalent):
                gap = summary.value_base + float(history["dividends"].sum()) - float(equivalent.iloc[-1])
                st.caption(
                    f"Étalon « ne rien choisir » : les mêmes versements placés dans {settings.benchmark} "
                    f"vaudraient {money(float(equivalent.iloc[-1]), BASE)} aujourd'hui. Écart de vos choix, "
                    f"dividendes inclus : {signed_money(gap, BASE)}. La performance en % neutralise l'effet "
                    "des versements ; elle ne tient pas compte de la fiscalité."
                )

        st.subheader("Répartition")
        left, right = st.columns(2)
        with left:
            show(charts.allocation_figure(summary.by_class, "Par classe d'actifs", THEME))
            if any(piece.label != "Non renseigné" for piece in summary.by_sector):
                show(charts.allocation_figure(summary.by_sector, "Par secteur", THEME))
        with right:
            show(charts.allocation_figure(summary.by_currency, "Par devise de cotation", THEME))
            if any(piece.label != "Non renseigné" for piece in summary.by_zone):
                show(charts.allocation_figure(summary.by_zone, "Par zone géographique", THEME))
        st.caption(
            "Secteur et zone viennent des fiches que vous remplissez (onglet « Fiches des actifs ») : "
            "ces informations ne sont pas disponibles de façon fiable dans les données gratuites."
        )

# --------------------------------------------------------------------------- #
# Transactions
# --------------------------------------------------------------------------- #
with tab_journal:
    st.subheader("Ajouter une opération")
    with st.form("new_transaction", clear_on_submit=True):
        c1, c2, c3 = st.columns(3)
        when = c1.date_input("Date", value=date.today(), max_value=date.today())
        ticker = c2.text_input("Symbole", help="Symbole Yahoo : MC.PA, IWDA.AS, NVDA, BTC-USD…").strip().upper()
        kind = c3.selectbox("Opération", list(pf.KINDS))
        c4, c5, c6, c7 = st.columns(4)
        quantity = c4.number_input("Quantité", min_value=0.0, value=0.0, step=1.0, format="%.6f",
                                   help="Laissez 0 pour un dividende.")
        price = c5.number_input("Cours unitaire (ou montant total du dividende)", min_value=0.0, value=0.0,
                                format="%.4f")
        fees = c6.number_input("Frais", min_value=0.0, value=0.0, format="%.2f")
        currency = c7.text_input("Devise", value="", help="Laissez vide : la devise de cotation est détectée.")
        note = st.text_input("Note (facultatif)", help="Par exemple la raison de l'achat et le seuil d'invalidation.")
        if st.form_submit_button("Enregistrer", type="primary"):
            try:
                detected = currency.strip()
                if ticker:
                    fetch_closed_ohlcv(ticker, years=1)
                    quoted = get_metadata(ticker).get("currency") or BASE
                    if detected and detected != quoted and {detected, quoted} != {"GBP", "GBp"}:
                        raise pf.PortfolioError(
                            f"{ticker} cote en {quoted}, pas en {detected}. Laissez la devise vide pour la "
                            "détecter automatiquement."
                        )
                    detected = detected or quoted
                pf.add_transaction(
                    pf.Transaction(trade_date=when.isoformat(), ticker=ticker, kind=kind, quantity=quantity,
                                   price=price, fees=fees, currency=detected, note=note),
                )
                st.success("Opération enregistrée.")
                st.rerun()
            except pf.PortfolioError as exc:
                st.error(f"Opération refusée : {exc}")
            except Exception as exc:
                st.error(f"Symbole introuvable ou données indisponibles : {exc}")

    st.subheader("Journal")
    if not transactions:
        st.caption("Journal vide.")
    else:
        st.dataframe(
            pd.DataFrame([t.model_dump() for t in transactions]).rename(
                columns={"id": "N°", "trade_date": "Date", "ticker": "Actif", "kind": "Opération",
                         "quantity": "Quantité", "price": "Cours ou montant", "fees": "Frais",
                         "currency": "Devise", "note": "Note"}
            ),
            hide_index=True, width="stretch",
        )
        c1, c2 = st.columns([1, 3])
        target = c1.selectbox("Supprimer l'opération n°", [t.id for t in transactions])
        if c2.button("Supprimer cette opération"):
            try:
                pf.delete_transaction(target)
                st.rerun()
            except pf.PortfolioError as exc:
                st.error(f"Suppression refusée : {exc}")

# --------------------------------------------------------------------------- #
# Risque
# --------------------------------------------------------------------------- #
with tab_risk:
    if summary is None:
        st.info("Aucune position à analyser.")
    else:
        report = pr.assess(summary, market, settings, rates=pr.load_rates())
        for warning in report.warnings:
            st.warning(warning)
        c1, c2, c3 = st.columns(3)
        c1.metric("Plus grosse position", f"{report.top_weight_pct:.1f} %".replace(".", ","))
        c2.metric("Positions équivalentes", f"{report.effective_positions:.1f}".replace(".", ","),
                  help="Nombre de positions de taille égale qui donneraient la même concentration. "
                       "Un ETF diversifié compte ici pour une seule ligne.")
        c3.metric("Exposition hors " + BASE, f"{report.foreign_pct:.1f} %".replace(".", ","))
        if not report.available:
            st.info(f"Mesures de risque indisponibles : {report.reason}.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Volatilité annualisée", f"{report.volatility_pct:.1f} %".replace(".", ","))
            c2.metric("Pire baisse sommet-creux", f"{report.max_drawdown_pct:.1f} %".replace(".", ","))
            if report.var95_1d_now_pct is not None:
                c3.metric("Perte dépassée 1 jour sur 20", f"{report.var95_1d_now_pct:.2f} %".replace(".", ","),
                          help=f"Mesure ajustée à la volatilité du moment ({report.volatility_now_pct:.1f} % par an). "
                               f"Ces jours-là, perte moyenne attendue : {report.cvar95_1d_now_pct:.2f} %. "
                               f"Sur l'historique brut de la période : {report.var95_1d_pct:.2f} %.".replace(".", ",", 3))
            else:
                c3.metric("Perte dépassée 1 jour sur 20", f"{report.var95_1d_pct:.2f} %".replace(".", ","),
                          help=f"Ces jours-là, la perte moyenne a été de {report.cvar95_1d_pct:.2f} %.")
            c4.metric("Sensibilité à l'indice", "—" if report.beta is None else f"{report.beta:.2f}".replace(".", ","),
                      help="1 = bouge comme l'indice de référence ; 1,5 = amplifie ses mouvements de moitié.")
            st.subheader("Scénarios de crise")
            st.dataframe(
                pd.DataFrame(
                    [{"Scénario": s.scenario, f"Perte estimée ({BASE})": s.loss_base, "Perte (%)": s.loss_pct,
                      "Méthode": s.method} for s in report.stress]
                ),
                hide_index=True, width="stretch",
            )
            if report.risk_shares:
                st.subheader("D'où vient le risque")
                st.dataframe(
                    pd.DataFrame(
                        [{"Actif": r.ticker, "Part du capital (%)": r.weight_pct, "Part du risque (%)": r.risk_pct,
                          "Repère : risque égal (%)": r.equal_risk_pct, "Repère : variance minimale (%)": r.min_variance_pct}
                         for r in report.risk_shares]
                    ),
                    hide_index=True, width="stretch",
                )
                st.caption(
                    "Une position peut peser peu en capital et beaucoup en risque. Les deux colonnes « repère » montrent "
                    "ce que donneraient deux règles de répartition qui n'exigent aucune prévision de rendement. Ce sont "
                    "des points de comparaison calculés sur le passé, pas une répartition conseillée."
                )
            if len(report.correlation) > 1:
                show(charts.correlation_figure(report.correlation, THEME))
            st.caption(
                f"Mesures calculées sur {report.n_sessions} séances communes, en appliquant la répartition "
                "actuelle aux cours passés. Ce n'est ni l'historique réel du compte ni une prévision : en "
                "période de crise, les corrélations montent et le pire cas passé peut être dépassé."
            )

# --------------------------------------------------------------------------- #
# Taille de position
# --------------------------------------------------------------------------- #
with tab_size:
    st.caption(
        "Combien acheter pour ne perdre qu'une part choisie du capital si le seuil d'invalidation est touché."
    )
    default_capital = float(summary.value_base) if summary is not None and summary.value_base > 0 else 10_000.0
    c1, c2, c3 = st.columns(3)
    capital = c1.number_input(f"Capital total ({BASE})", min_value=1.0, value=default_capital, step=500.0)
    entry = c2.number_input("Cours d'entrée (devise de l'actif)", min_value=0.0001, value=100.0, format="%.4f")
    stop = c3.number_input("Seuil d'invalidation (stop)", min_value=0.0001, value=95.0, format="%.4f")
    c4, c5, c6, c7 = st.columns(4)
    risk_pct = c4.number_input("Risque accepté (% du capital)", 0.1, 10.0, float(settings.risk_per_trade_pct), 0.1)
    max_pct = c5.number_input("Plafond par position (%)", 1.0, 100.0, float(settings.max_position_pct), 1.0)
    fee = c6.number_input(f"Frais par ordre ({BASE})", min_value=0.0, value=0.0, step=0.5)
    fx_rate = c7.number_input(f"Taux de change (1 unité de devise en {BASE})", min_value=0.0001, value=1.0,
                              format="%.4f", help="Laissez 1 si l'actif cote dans la devise du portefeuille.")
    fractions = st.checkbox("Fractions de titres autorisées (cryptos, certains courtiers)")
    if stop >= entry:
        st.error("Pour un achat, le stop doit être sous le cours d'entrée.")
    else:
        size = pr.size_position(capital, entry, stop, risk_pct, max_pct, fee, fx_rate, fractions)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Quantité", f"{size.quantity:g}")
        m2.metric("Montant à engager", money(size.amount_base, BASE), help=f"{size.position_pct} % du capital")
        m3.metric("Perte si le stop est touché", money(size.risk_base, BASE), help=f"{size.risk_pct} % du capital")
        m4.metric("Distance du stop", f"{(entry - stop) / entry * 100:.2f} %".replace(".", ","))
        for warning in size.warnings:
            st.warning(warning)
        if summary is not None and summary.value_base > 0 and size.amount_base > 0:
            st.caption(
                f"Après cet achat, la position pèserait environ "
                f"{size.amount_base / (summary.value_base + size.amount_base) * 100:.1f} % du portefeuille titres."
            )
        st.caption("En cas d'ouverture en gap sous le stop, la perte réelle dépasse le montant calculé.")

# --------------------------------------------------------------------------- #
# Fiches des actifs
# --------------------------------------------------------------------------- #
with tab_cards:
    st.caption(
        "Complétez secteur, zone et frais annuels (TER des ETF) : ils alimentent les répartitions. "
        "Ces informations sont à reprendre sur la fiche de l'émetteur ou de votre courtier."
    )
    tickers = sorted({t.ticker for t in transactions})
    if not tickers:
        st.info("Les fiches apparaissent dès qu'une opération est enregistrée.")
    else:
        current = pd.DataFrame(
            [
                {
                    "Actif": t,
                    "Secteur": assets.get(t, {}).get("sector", ""),
                    "Zone": assets.get(t, {}).get("zone", ""),
                    "Frais annuels (%)": assets.get(t, {}).get("ter_pct"),
                    "Note": assets.get(t, {}).get("note", ""),
                }
                for t in tickers
            ]
        )
        edited = st.data_editor(current, hide_index=True, width="stretch", disabled=["Actif"], key="cards")
        if st.button("Enregistrer les fiches"):
            for _, row in edited.iterrows():
                fee_value = row["Frais annuels (%)"]
                pf.save_asset(
                    row["Actif"], sector=row["Secteur"] or "", zone=row["Zone"] or "",
                    ter_pct=None if pd.isna(fee_value) else float(fee_value), note=row["Note"] or "",
                )
            st.success("Fiches enregistrées.")
            st.rerun()
