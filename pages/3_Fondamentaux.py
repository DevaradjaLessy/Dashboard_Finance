"""Page Fondamentaux : comptes, ratios et comparaison entre sociétés."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import charts
import fundamentals as F
from ui import show, theme

st.set_page_config(page_title="Fondamentaux", page_icon="📊", layout="wide")
THEME = theme()

st.title("Fondamentaux")
st.caption(
    "Ratios calculés à partir des comptes annuels publiés (source : Yahoo Finance). Ils décrivent la "
    "société telle qu'elle était à la clôture du dernier exercice, pas son trimestre en cours. "
    "Un fonds, un indice ou une crypto n'a pas de comptes."
)

raw = st.text_input(
    "Sociétés à analyser (séparées par des virgules ; ajoutez des concurrents pour comparer)", "NVDA, AMD"
)
if st.button("Analyser", type="primary"):
    st.session_state["fundamentals_tickers"] = [t.strip().upper() for t in raw.split(",") if t.strip()][:8]

tickers = st.session_state.get("fundamentals_tickers")
if tickers:
    with st.spinner("Lecture des comptes…"):
        results, errors = F.compare(tickers)
    for ticker, error in errors.items():
        st.warning(f"{ticker} : {error}")
    if results:
        def amount(value):
            return None if value is None else round(value / 1e9, 2)

        rows = [
            ("Exercice clos le", lambda f: f.last_fiscal_year),
            ("Devise de cotation", lambda f: f.currency),
            ("Cours", lambda f: f.price),
            ("Capitalisation (Md)", lambda f: amount(f.market_cap)),
            ("— Croissance —", lambda f: ""),
            ("Chiffre d'affaires (%)", lambda f: f.revenue_growth_pct),
            ("Chiffre d'affaires, 3 ans (%/an)", lambda f: f.revenue_cagr_3y_pct),
            ("Résultat net (%)", lambda f: f.net_income_growth_pct),
            ("Bénéfice par action (%)", lambda f: f.eps_growth_pct),
            ("— Rentabilité —", lambda f: ""),
            ("Marge brute (%)", lambda f: f.gross_margin_pct),
            ("Marge opérationnelle (%)", lambda f: f.operating_margin_pct),
            ("Marge nette (%)", lambda f: f.net_margin_pct),
            ("Flux de trésorerie disponible / chiffre d'affaires (%)", lambda f: f.fcf_margin_pct),
            ("Rentabilité des capitaux propres (%)", lambda f: f.roe_pct),
            ("Rentabilité du capital investi (%)", lambda f: f.roic_pct),
            ("— Bilan —", lambda f: ""),
            ("Dette nette (Md)", lambda f: amount(f.net_debt)),
            ("Dette nette / EBITDA", lambda f: f.net_debt_to_ebitda),
            ("Dette / capitaux propres", lambda f: f.debt_to_equity),
            ("Couverture des intérêts (fois)", lambda f: f.interest_coverage),
            ("Liquidité générale", lambda f: f.current_ratio),
            ("— Valorisation —", lambda f: ""),
            ("PER", lambda f: f.per),
            ("Base du PER", lambda f: f.per_basis),
            ("PER médian en fin d'exercice", lambda f: f.per_median_history),
            ("PEG", lambda f: f.peg),
            ("Cours / actif net", lambda f: f.price_to_book),
            ("Cours / chiffre d'affaires", lambda f: f.price_to_sales),
            ("Valeur d'entreprise / EBITDA", lambda f: f.ev_to_ebitda),
            ("Rendement du flux de trésorerie (%)", lambda f: f.fcf_yield_pct),
            ("Rendement du dividende (%)", lambda f: f.dividend_yield_pct),
            ("Part du bénéfice distribuée (%)", lambda f: f.payout_ratio_pct),
        ]
        table = pd.DataFrame(
            {"Indicateur": [label for label, _ in rows]}
            | {f.ticker: [str(v) if v not in (None, "") else ("—" if v is None else "") for v in (get(f) for _, get in rows)]
               for f in results}
        )
        st.dataframe(table, hide_index=True, width="stretch", height=35 * len(rows) + 40)
        st.caption(
            "« — » : donnée absente des comptes, ratio non calculé (jamais estimé). Comparer des sociétés de "
            "secteurs différents sur ces ratios n'a guère de sens : choisissez de vrais concurrents. "
            "Sociétés de devises différentes : les montants ne sont pas convertis, seuls les ratios se comparent."
        )

        for f in results:
            st.subheader(f"{f.ticker} — {f.name}")
            left, right = st.columns([3, 2])
            with left:
                show(charts.accounts_figure(f, THEME))
            with right:
                st.markdown("**Lecture des comptes**")
                marks = {"favorable": "✓", "défavorable": "✗", "neutre": "•"}
                for signal in f.signals:
                    st.markdown(f"- {marks[signal.tone]} {signal.text} _({signal.tone})_")
                st.caption(
                    "« Favorable » ou « défavorable » qualifie un constat isolé, à seuil fixe ; ce n'est pas "
                    "un avis sur la société. Un PER bas peut aussi signaler des bénéfices au sommet d'un cycle."
                )
                for note in f.notes:
                    st.caption(note)
                if f.missing:
                    st.caption("Non calculables faute de données : " + ", ".join(f.missing) + ".")
            with st.expander("Comptes année par année"):
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Exercice clos le": y.year_end, "Chiffre d'affaires (Md)": amount(y.revenue),
                                "Résultat opérationnel (Md)": amount(y.operating_income),
                                "EBITDA (Md)": amount(y.ebitda), "Résultat net (Md)": amount(y.net_income),
                                "Flux de trésorerie disponible (Md)": amount(y.free_cash_flow),
                                "Capitaux propres (Md)": amount(y.equity), "Dette nette (Md)": amount(y.net_debt),
                                "Bénéfice par action": y.eps, "PER à la clôture": y.per_at_close,
                            }
                            for y in f.years
                        ]
                    ),
                    hide_index=True, width="stretch",
                )
