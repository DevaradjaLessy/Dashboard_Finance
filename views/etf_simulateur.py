"""Page ETF et simulateur : comparaison de fonds, projection d'épargne, stratégies d'entrée, Monte-Carlo."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import streamlit as st

import charts
import etf
import portfolio as pf
import simulator as sim
from config import get_settings
from ui import money, page_header, show, theme

settings = get_settings()
BASE = settings.base_currency
THEME = theme()

page_header(
    "ETF et simulateur",
    "Comparer des fonds, projeter une épargne, tester des façons d'entrer sur le marché. "
    "Des outils de mesure et d'hypothèse, pas des prévisions.",
    "Piloter",
)
tab_etf, tab_projection, tab_strategies, tab_mc = st.tabs(
    ["Comparer des ETF", "Projection d'épargne", "Stratégies d'entrée", "Monte-Carlo"]
)


def load_prices(tickers: list[str], years: int) -> pf.MarketData:
    start = (datetime.now(timezone.utc) - timedelta(days=int(365.25 * years) + 10)).date()
    return pf.load_market_data(tickers, BASE, start)


def base_series(ticker: str, years: int) -> pd.Series:
    """Clôtures ajustées d'un actif, converties dans la devise du portefeuille."""
    market = load_prices([ticker], years)
    if ticker not in market.adjusted:
        raise ValueError(market.errors.get(ticker, "cours indisponibles"))
    currency = market.meta.get(ticker, {}).get("currency") or BASE
    return pf.to_base(market.adjusted[ticker], currency, market)


# --------------------------------------------------------------------------- #
# Comparer des ETF
# --------------------------------------------------------------------------- #
with tab_etf:
    st.caption(
        f"Comparaison en {BASE}, change inclus. Le premier symbole sert de référence. "
        "Frais, réplication et domiciliation ne figurent dans aucune source gratuite fiable : "
        "saisissez les frais annuels ci-dessous d'après la fiche de l'émetteur."
    )
    raw = st.text_input("Symboles à comparer (séparés par des virgules)", "IWDA.AS, CW8.PA, URTH")
    tickers = list(dict.fromkeys(t.strip().upper() for t in raw.split(",") if t.strip()))[: charts.MAX_SERIES]
    if st.button("Comparer", type="primary") and tickers:
        st.session_state["etf_tickers"] = tickers
    chosen = st.session_state.get("etf_tickers")
    if chosen:
        with st.spinner("Chargement des cours…"):
            market = load_prices(chosen, 6)
        assets = pf.get_assets()
        result = etf.compare(chosen, market, assets)
        for note in result.notes:
            st.caption(note)
        if result.lines:
            for a, b, value in result.duplicates:
                st.warning(
                    f"{a} et {b} évoluent presque à l'identique (corrélation {value:.3f}) : "
                    "les détenir ensemble n'ajoute pratiquement aucune diversification."
                )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Actif": line.ticker, "Nom": line.name, "Devise": line.currency,
                            "1 an (%)": line.perf_1y_pct, "3 ans (%/an)": line.perf_3y_annual_pct,
                            "5 ans (%/an)": line.perf_5y_annual_pct, "Volatilité (%)": line.volatility_pct,
                            "Pire baisse (%)": line.max_drawdown_pct,
                            f"Écart annuel face à {result.reference} (%)": line.tracking_difference_pct,
                            "Dispersion de l'écart (%)": line.tracking_error_pct,
                            "Frais annuels (%)": line.ter_pct,
                            "Frais sur 10 ans pour 10 000": line.fee_cost_10y,
                            "Historique (ans)": line.history_years, "Cours du": line.last_date,
                        }
                        for line in result.lines
                    ]
                ),
                hide_index=True, width="stretch",
            )
            st.caption(
                f"Période commune : depuis le {result.common_start} ({result.common_years} ans). "
                "« Écart annuel » : différence de performance annualisée sur cette période ; entre deux fonds "
                "suivant le même indice, elle reflète surtout les frais et la fiscalité des dividendes."
            )
            show(charts.lines_figure(etf.normalized(chosen, market), f"Évolution en {BASE} (base 100)", "Base 100", THEME))

            st.subheader("Frais annuels connus")
            fees = pd.DataFrame(
                [{"Actif": line.ticker, "Frais annuels (%)": line.ter_pct} for line in result.lines]
            )
            edited = st.data_editor(fees, hide_index=True, disabled=["Actif"], key="ter_editor")
            if st.button("Enregistrer les frais"):
                for _, row in edited.iterrows():
                    value = row["Frais annuels (%)"]
                    pf.save_asset(row["Actif"], ter_pct=None if pd.isna(value) else float(value))
                st.rerun()

# --------------------------------------------------------------------------- #
# Projection d'épargne
# --------------------------------------------------------------------------- #
with tab_projection:
    st.caption(
        "Calculatrice d'intérêts composés. Le rendement est une HYPOTHÈSE que vous fixez : "
        "rien ne garantit qu'un marché la réalisera."
    )
    c1, c2, c3 = st.columns(3)
    initial = c1.number_input(f"Versement initial ({BASE})", min_value=0.0, value=5000.0, step=500.0)
    monthly = c2.number_input(f"Versement mensuel ({BASE})", min_value=0.0, value=200.0, step=50.0)
    years = c3.slider("Durée (années)", 1, 40, 15)
    c4, c5, c6 = st.columns(3)
    pessimistic = c4.number_input("Hypothèse basse (% par an)", -10.0, 20.0, 2.0, 0.5)
    central = c5.number_input("Hypothèse centrale (% par an)", -10.0, 20.0, 5.0, 0.5)
    optimistic = c6.number_input("Hypothèse haute (% par an)", -10.0, 20.0, 8.0, 0.5)
    c7, c8, c9 = st.columns(3)
    annual_fee = c7.number_input("Frais annuels du support (%)", 0.0, 5.0, 0.25, 0.05)
    entry_fee = c8.number_input("Frais sur chaque versement (%)", 0.0, 10.0, 0.0, 0.1)
    tax = c9.number_input("Impôt sur les gains à la sortie (%)", 0.0, 60.0, 30.0, 1.0,
                          help="À régler selon votre pays et votre enveloppe fiscale.")
    c10, c11 = st.columns(2)
    dividend_yield = c10.number_input("Dont rendement versé en dividendes (%)", 0.0, 10.0, 0.0, 0.5)
    reinvest = c11.checkbox("Dividendes réinvestis", value=True)

    scenarios, tables = {}, {}
    for label, rate in (("Hypothèse basse", pessimistic), ("Hypothèse centrale", central), ("Hypothèse haute", optimistic)):
        rows = sim.project(initial, monthly, years, rate, annual_fee, entry_fee, tax, dividend_yield, reinvest)
        scenarios[f"{label} ({rate:g} %)"] = [r.capital for r in rows]
        tables[label] = rows
    last = tables["Hypothèse centrale"][-1]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Versements cumulés", money(last.contributed, BASE))
    m2.metric("Capital (hypothèse centrale)", money(last.capital, BASE))
    m3.metric("Après impôt si tout est vendu", money(last.net_if_sold, BASE))
    without_fee = sim.project(initial, monthly, years, central, 0.0, 0.0, tax, dividend_yield, reinvest)[-1].capital
    m4.metric("Coût total des frais", money(without_fee - last.capital, BASE),
              help="Écart de capital final entre ce support et un support sans frais.")
    show(charts.projection_figure(scenarios, [r.contributed for r in tables["Hypothèse centrale"]], BASE, THEME))
    with st.expander("Tableau année par année (hypothèse centrale)"):
        st.dataframe(
            pd.DataFrame([r.model_dump() for r in tables["Hypothèse centrale"]]).rename(
                columns={"year": "Année", "contributed": "Versements cumulés", "capital": "Capital",
                         "gains": "Gains", "net_if_sold": "Net d'impôt si vendu",
                         "dividends_paid": "Dividendes encaissés (nets)"}
            ),
            hide_index=True, width="stretch",
        )

# --------------------------------------------------------------------------- #
# Stratégies d'entrée
# --------------------------------------------------------------------------- #
with tab_strategies:
    st.caption(
        "Faut-il tout investir d'un coup, étaler, ou attendre une correction ? Les stratégies sont rejouées "
        "sur les cours réels de l'actif, sur la dernière période puis sur toutes les périodes passées de même durée."
    )
    c1, c2, c3, c4 = st.columns(4)
    ticker = c1.text_input("Actif", settings.benchmark, key="strategy_ticker").strip().upper()
    total = c2.number_input(f"Somme totale à placer ({BASE})", min_value=100.0, value=12_000.0, step=1000.0)
    months = c3.slider("Durée d'étalement (mois)", 3, 36, 12)
    fee = c4.number_input(f"Frais par ordre ({BASE})", min_value=0.0, value=1.0, step=0.5)
    if st.button("Rejouer les stratégies", type="primary") and ticker:
        try:
            with st.spinner("Chargement des cours…"):
                prices = base_series(ticker, 15)
            latest, rolling = sim.compare_strategies(prices, total, months, fee)
            st.subheader(f"Sur les {months} derniers mois")
            st.dataframe(
                pd.DataFrame(
                    [{"Stratégie": r.label, "Valeur finale": r.final_value, "Résultat (%)": r.gain_pct,
                      "Investi": r.invested, "Resté en attente": r.cash_left, "Ordres": r.orders,
                      "Frais": r.fees, "Prix moyen d'achat": r.avg_price} for r in latest]
                ),
                hide_index=True, width="stretch",
            )
            if rolling:
                st.subheader(f"Sur les {rolling[0].n_windows} périodes passées de {months} mois")
                st.dataframe(
                    pd.DataFrame(
                        [{"Stratégie": r.label, "Résultat médian (%)": r.median_gain_pct,
                          "Pire période (%)": r.worst_gain_pct, "Meilleure période (%)": r.best_gain_pct,
                          "A battu le versement unique (% des périodes)": r.beat_lump_sum_pct} for r in rolling]
                    ),
                    hide_index=True, width="stretch",
                )
                st.caption(
                    f"Historique utilisé : du {prices.index[0]:%d/%m/%Y} au {prices.index[-1]:%d/%m/%Y}. "
                    "Ces périodes se chevauchent et viennent d'un seul historique : elles décrivent le passé de "
                    "cet actif, pas une loi. L'argent en attente est compté sans intérêt. « Achat sur correction » : "
                    "le budget mensuel n'est investi que si le cours est au moins 10 % sous son plus haut d'un an."
                )
        except Exception as exc:
            st.error(f"Comparaison impossible : {exc}")

# --------------------------------------------------------------------------- #
# Monte-Carlo
# --------------------------------------------------------------------------- #
with tab_mc:
    st.caption(
        "Des milliers de trajectoires obtenues en remélangeant, par blocs d'un an, les rendements mensuels "
        "réels de l'actif. Le résultat est un éventail de possibles construit sur le passé ; l'avenir peut "
        "sortir de cet éventail, surtout si l'historique est court ou particulièrement favorable."
    )
    c1, c2, c3, c4, c5 = st.columns(5)
    mc_ticker = c1.text_input("Actif", settings.benchmark, key="mc_ticker").strip().upper()
    mc_initial = c2.number_input(f"Versement initial ({BASE})", min_value=0.0, value=5000.0, step=500.0, key="mc_i")
    mc_monthly = c3.number_input(f"Versement mensuel ({BASE})", min_value=0.0, value=200.0, step=50.0, key="mc_m")
    mc_years = c4.slider("Durée (années)", 1, 40, 15, key="mc_y")
    mc_fee = c5.number_input("Frais annuels (%)", 0.0, 5.0, 0.0, 0.05, key="mc_f",
                             help="Laissez 0 pour un ETF : ses frais sont déjà dans ses cours.")
    if st.button("Lancer la simulation", type="primary") and mc_ticker:
        try:
            with st.spinner("Chargement des cours…"):
                history = sim.monthly_returns(base_series(mc_ticker, 25))
            result = sim.monte_carlo(history, mc_initial, mc_monthly, mc_years, mc_fee)
            if result.warning:
                st.warning(result.warning)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Versements cumulés", money(result.contributed[-1], BASE))
            m2.metric("Capital médian", money(result.p50[-1], BASE))
            m3.metric("1 trajectoire sur 10 finit sous", money(result.p10[-1], BASE))
            m4.metric("Finit sous les versements", f"{result.prob_loss_pct:.1f} %".replace(".", ","))
            show(charts.fan_figure(result, BASE, THEME))
            st.caption(
                f"Historique utilisé : {result.n_months_history} mois de {mc_ticker}, en {BASE}. "
                "Montants avant impôt et sans tenir compte de l'inflation."
            )
        except Exception as exc:
            st.error(f"Simulation impossible : {exc}")
