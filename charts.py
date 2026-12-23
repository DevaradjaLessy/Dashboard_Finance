"""Graphiques Plotly partagés par le tableau de bord Streamlit et la page HTML.

Conventions :
- un seul axe vertical par graphique (prix, RSI et MACD ont chacun le leur) ;
- couleurs fixes par série, choisies pour rester distinguables par les daltoniens ;
- le survol affiche les valeurs exactes.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from agents.cio_agent import Recommendation
from agents.quant_agent import QuantReport
from simulation import SimulationResult

# Palette par thème : séries 1 à 3, puis encres et traits secondaires.
PALETTES = {
    "light": {
        "s1": "#257de0", "s2": "#f47230", "s3": "#00b894",
        "series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
        "text": "#14171f", "muted": "#5b6472", "grid": "#e3e6eb", "band": "37,125,224", "surface": "#ffffff",
    },
    "dark": {
        "s1": "#338ced", "s2": "#e76624", "s3": "#00a888",
        "series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
        "text": "#eef0f4", "muted": "#9aa3b2", "grid": "#2b303b", "band": "51,140,237", "surface": "#191c23",
    },
}


def _layout(fig: go.Figure, theme: str, title: str, height: int, y_title: str = "") -> go.Figure:
    p = PALETTES[theme]
    fig.update_layout(
        title={"text": title, "font": {"size": 15, "color": p["text"]}, "x": 0, "xanchor": "left"},
        height=height,
        margin={"l": 10, "r": 10, "t": 70, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": p["muted"], "size": 12, "family": "Source Sans Pro, Source Sans, system-ui, sans-serif"},
        hoverlabel={"bgcolor": p["surface"], "bordercolor": p["grid"], "font": {"color": p["text"], "size": 12}},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0, "font": {"color": p["text"]}},
        bargap=0.08,
    )
    fig.update_xaxes(showgrid=False, linecolor=p["grid"])
    fig.update_yaxes(title_text=y_title, gridcolor=p["grid"], zeroline=False)
    # Lignes seules : avec peu de points, Plotly ajouterait des marqueurs parasites.
    fig.update_traces(mode="lines", selector={"type": "scatter"})
    return fig


def _last_year(data: pd.DataFrame) -> pd.DataFrame:
    """Douze derniers mois, que l'actif cote 5 jours (actions) ou 7 jours (cryptos) par semaine."""
    return data.loc[data.index >= data.index[-1] - pd.Timedelta(days=365)]


def _date_axis(fig: go.Figure) -> None:
    """Dates au format français sur l'axe et au survol."""
    fig.update_xaxes(tickformat="%m/%Y", hoverformat="%d/%m/%Y")


def price_figure(
    data: pd.DataFrame, ticker: str, reco: Recommendation | None = None, theme: str = "light"
) -> go.Figure:
    """Cours de clôture et moyennes mobiles sur un an, avec le seuil d'invalidation."""
    p = PALETTES[theme]
    view = _last_year(data)
    fig = go.Figure()
    fig.add_scatter(x=view.index, y=view["Close"], name="Clôture", line={"color": p["s1"], "width": 2})
    fig.add_scatter(x=view.index, y=view["sma50"], name="Moyenne 50 j", line={"color": p["s2"], "width": 2})
    fig.add_scatter(x=view.index, y=view["sma200"], name="Moyenne 200 j", line={"color": p["s3"], "width": 2})
    if reco is not None and reco.invalidation_price is not None:
        fig.add_hline(
            y=reco.invalidation_price,
            line={"color": p["muted"], "width": 1, "dash": "dash"},
            annotation_text="Invalidation",
            annotation_position="bottom left",
            annotation_font_color=p["text"],
        )
    _date_axis(fig)
    return _layout(fig, theme, f"{ticker} — cours et moyennes mobiles (1 an)", 420, "Cours")


def rsi_figure(data: pd.DataFrame, theme: str = "light") -> go.Figure:
    p = PALETTES[theme]
    view = _last_year(data)
    fig = go.Figure()
    fig.add_scatter(x=view.index, y=view["rsi14"], name="RSI 14", line={"color": p["s1"], "width": 2})
    for level, label in ((70, "Surachat (70)"), (30, "Survente (30)")):
        fig.add_hline(
            y=level,
            line={"color": p["muted"], "width": 1, "dash": "dot"},
            annotation_text=label,
            annotation_position="top left",
            annotation_font_color=p["muted"],
        )
    fig.update_yaxes(range=[0, 100])
    fig.update_layout(showlegend=False)
    _date_axis(fig)
    return _layout(fig, theme, "RSI 14 séances", 260)


def macd_figure(data: pd.DataFrame, theme: str = "light") -> go.Figure:
    """Histogramme MACD : la couleur indique le signe (positif ou négatif)."""
    p = PALETTES[theme]
    view = _last_year(data)
    colors = [p["s1"] if value >= 0 else p["s2"] for value in view["macd_hist"]]
    fig = go.Figure()
    fig.add_bar(x=view.index, y=view["macd_hist"], name="Histogramme", marker={"color": colors, "line": {"width": 0}})
    fig.add_scatter(x=view.index, y=view["macd"], name="MACD", line={"color": p["text"], "width": 2})
    fig.add_scatter(
        x=view.index, y=view["macd_signal"], name="Signal", line={"color": p["muted"], "width": 2, "dash": "dot"}
    )
    _date_axis(fig)
    return _layout(fig, theme, "MACD (12, 26, 9) — bleu : positif, orange : négatif", 280)


def distribution_figure(quant: QuantReport, days: int, theme: str = "light") -> go.Figure:
    """Répartition des rendements observés après les configurations similaires."""
    p = PALETTES[theme]
    returns = [row[days] for row in quant.paths.close]
    stats = quant.horizon(days)
    fig = go.Figure()
    fig.add_histogram(
        x=returns,
        nbinsx=14,
        name="Configurations",
        marker={"color": p["s1"], "line": {"width": 0}},
        hovertemplate="Rendement : %{x} %<br>Nombre de cas : %{y}<extra></extra>",
    )
    fig.add_vline(x=0, line={"color": p["muted"], "width": 1})
    fig.add_vline(
        x=stats.mean_return_pct,
        line={"color": p["text"], "width": 1, "dash": "dash"},
        annotation_text=f"Moyenne {stats.mean_return_pct:+.2f} %".replace(".", ","),
        annotation_position="top right",
        annotation_yshift=14,
        annotation_font_color=p["text"],
    )
    fig.update_layout(showlegend=False, hovermode="closest")
    fig.update_xaxes(title_text="Rendement (%)")
    return _layout(
        fig, theme, f"Rendements à {days} jours des {stats.n} configurations similaires", 300, "Nombre de cas"
    )


def simulation_figure(sim: SimulationResult, currency: str = "", theme: str = "light") -> go.Figure:
    """Éventail des résultats d'une position, rejouée sur les trajectoires historiques."""
    p = PALETTES[theme]
    unit = f" {currency}" if currency else ""
    fig = go.Figure()
    # Bandes : une seule teinte, plus dense au centre de la distribution.
    fig.add_scatter(x=sim.days, y=sim.p90, line={"width": 0}, hoverinfo="skip", showlegend=False)
    fig.add_scatter(
        x=sim.days, y=sim.p10, fill="tonexty", fillcolor=f"rgba({p['band']},0.15)", line={"width": 0},
        name="8 cas sur 10", hovertemplate="10e centile : %{y:,.0f}" + unit + "<extra></extra>",
    )
    fig.add_scatter(x=sim.days, y=sim.p75, line={"width": 0}, hoverinfo="skip", showlegend=False)
    fig.add_scatter(
        x=sim.days, y=sim.p25, fill="tonexty", fillcolor=f"rgba({p['band']},0.30)", line={"width": 0},
        name="1 cas sur 2", hovertemplate="25e centile : %{y:,.0f}" + unit + "<extra></extra>",
    )
    fig.add_scatter(
        x=sim.days, y=sim.p50, name="Médiane", line={"color": p["s1"], "width": 2},
        hovertemplate="Médiane : %{y:,.0f}" + unit + "<extra></extra>",
    )
    fig.add_hline(y=0, line={"color": p["muted"], "width": 1})
    fig.update_xaxes(title_text="Jours après l'entrée")
    title = (
        f"Résultat d'un{'e vente' if sim.direction == 'vente' else ' achat'} rejoué sur "
        f"{sim.n_paths} trajectoires passées — historique observé, pas une prévision"
    )
    return _layout(fig, theme, title, 400, f"Gain ou perte{unit}")


def realized_figure(df: pd.DataFrame, row: dict, theme: str = "light") -> go.Figure:
    """Ce qu'a fait le cours depuis une recommandation enregistrée."""
    p = PALETTES[theme]
    fig = go.Figure()
    fig.add_scatter(x=df.index, y=df["Close"], name="Clôture", line={"color": p["s1"], "width": 2})
    fig.add_hline(
        y=row["entry_price"],
        line={"color": p["text"], "width": 1},
        annotation_text="Cours du conseil",
        annotation_position="top left",
        annotation_font_color=p["text"],
    )
    if row.get("invalidation_price"):
        fig.add_hline(
            y=row["invalidation_price"],
            line={"color": p["muted"], "width": 1, "dash": "dash"},
            annotation_text="Invalidation",
            annotation_position="bottom left",
            annotation_font_color=p["text"],
        )
    fig.update_layout(showlegend=False)
    _date_axis(fig)
    return _layout(
        fig, theme, f"{row['ticker']} depuis le conseil du {row['entry_date']} ({row['verdict']})", 340, "Cours"
    )


def allocation_figure(slices: list, title: str, theme: str = "light") -> go.Figure:
    """Répartition du portefeuille : une barre par catégorie, de la plus lourde à la plus légère."""
    p = PALETTES[theme]
    ordered = sorted(slices, key=lambda piece: piece.weight_pct)
    fig = go.Figure()
    fig.add_bar(
        x=[piece.weight_pct for piece in ordered],
        y=[piece.label for piece in ordered],
        orientation="h",
        marker={"color": p["s1"], "line": {"width": 0}},
        text=[f"{piece.weight_pct:.1f} %".replace(".", ",") for piece in ordered],
        textposition="outside",
        textfont={"color": p["text"]},
        hovertemplate="%{y} : %{x:.1f} %<extra></extra>",
    )
    fig.update_xaxes(range=[0, max([piece.weight_pct for piece in ordered] + [1]) * 1.2], showticklabels=False)
    fig.update_layout(showlegend=False, hovermode="closest")
    fig = _layout(fig, theme, title, 110 + 34 * len(ordered))
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)", tickfont={"color": p["text"]})
    return fig


def history_figure(history: pd.DataFrame, equivalent: pd.Series | None, currency: str, theme: str = "light") -> go.Figure:
    """Valeur du portefeuille face à l'étalon « tout dans l'indice de référence »."""
    p = PALETTES[theme]
    fig = go.Figure()
    fig.add_scatter(
        x=history.index, y=history["value"], name="Portefeuille", line={"color": p["s1"], "width": 2},
        hovertemplate="Portefeuille : %{y:,.0f} " + currency + "<extra></extra>",
    )
    if equivalent is not None and len(equivalent):
        fig.add_scatter(
            x=equivalent.index, y=equivalent, name="Mêmes versements dans l'indice de référence",
            line={"color": p["s2"], "width": 2},
            hovertemplate="Indice de référence : %{y:,.0f} " + currency + "<extra></extra>",
        )
    fig.add_scatter(
        x=history.index, y=history["flow"].cumsum(), name="Versements nets cumulés",
        line={"color": p["muted"], "width": 2, "dash": "dot"},
        hovertemplate="Versements nets : %{y:,.0f} " + currency + "<extra></extra>",
    )
    _date_axis(fig)
    return _layout(fig, theme, "Valeur du portefeuille", 400, currency)


def correlation_figure(matrix: dict, theme: str = "light") -> go.Figure:
    """Corrélations entre positions : bleu = évoluent ensemble, orange = en sens contraire, gris = sans lien."""
    p = PALETTES[theme]
    labels = list(matrix)
    values = [[matrix[a][b] for b in labels] for a in labels]
    fig = go.Figure(
        go.Heatmap(
            z=values, x=labels, y=labels, zmin=-1, zmax=1,
            colorscale=[[0.0, p["s2"]], [0.5, p["grid"]], [1.0, p["s1"]]],
            text=[[f"{v:.2f}".replace(".", ",") for v in row] for row in values],
            texttemplate="%{text}", textfont={"color": p["text"]},
            hovertemplate="%{y} / %{x} : %{z:.2f}<extra></extra>",
            xgap=2, ygap=2, colorbar={"title": "Corrélation", "thickness": 12},
        )
    )
    fig.update_layout(hovermode="closest")
    fig = _layout(fig, theme, "Corrélation des rendements quotidiens (3 ans)", 140 + 44 * len(labels))
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    return fig


MAX_SERIES = 8  # au-delà, les couleurs ne seraient plus distinguables


def lines_figure(frame: pd.DataFrame, title: str, y_title: str = "", theme: str = "light") -> go.Figure:
    """Plusieurs séries sur un même axe (couleurs attribuées dans un ordre fixe)."""
    p = PALETTES[theme]
    fig = go.Figure()
    for position, column in enumerate(list(frame.columns)[:MAX_SERIES]):
        fig.add_scatter(x=frame.index, y=frame[column], name=str(column),
                        line={"color": p["series"][position], "width": 2})
    _date_axis(fig)
    return _layout(fig, theme, title, 420, y_title)


def projection_figure(scenarios: dict, contributed: list[float], currency: str = "", theme: str = "light") -> go.Figure:
    """Projection du capital selon plusieurs hypothèses de rendement."""
    p = PALETTES[theme]
    fig = go.Figure()
    years = list(range(1, len(contributed) + 1))
    for position, (label, values) in enumerate(scenarios.items()):
        fig.add_scatter(x=years, y=values, name=label, line={"color": p["series"][position], "width": 2},
                        hovertemplate=label + " : %{y:,.0f} " + currency + "<extra></extra>")
    fig.add_scatter(x=years, y=contributed, name="Versements cumulés",
                    line={"color": p["muted"], "width": 2, "dash": "dot"},
                    hovertemplate="Versements : %{y:,.0f} " + currency + "<extra></extra>")
    fig.update_xaxes(title_text="Années")
    return _layout(fig, theme, "Capital selon l'hypothèse de rendement (hypothèses, pas prévisions)", 420, currency)


def fan_figure(result, currency: str = "", theme: str = "light") -> go.Figure:
    """Éventail Monte-Carlo : une seule teinte, plus dense au centre."""
    p = PALETTES[theme]
    fig = go.Figure()
    x = result.years
    fig.add_scatter(x=x, y=result.p90, line={"width": 0}, hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=x, y=result.p10, fill="tonexty", fillcolor=f"rgba({p['band']},0.15)", line={"width": 0},
                    name="8 trajectoires sur 10", hovertemplate="10e centile : %{y:,.0f} " + currency + "<extra></extra>")
    fig.add_scatter(x=x, y=result.p75, line={"width": 0}, hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=x, y=result.p25, fill="tonexty", fillcolor=f"rgba({p['band']},0.30)", line={"width": 0},
                    name="1 trajectoire sur 2", hovertemplate="25e centile : %{y:,.0f} " + currency + "<extra></extra>")
    fig.add_scatter(x=x, y=result.p50, name="Médiane", line={"color": p["s1"], "width": 2},
                    hovertemplate="Médiane : %{y:,.0f} " + currency + "<extra></extra>")
    fig.add_scatter(x=x, y=result.contributed, name="Versements cumulés",
                    line={"color": p["muted"], "width": 2, "dash": "dot"},
                    hovertemplate="Versements : %{y:,.0f} " + currency + "<extra></extra>")
    fig.update_xaxes(title_text="Années")
    return _layout(
        fig, theme,
        f"{result.n_paths} trajectoires tirées de {result.n_months_history} mois d'historique — un éventail, pas une prévision",
        420, currency,
    )


def accounts_figure(fundamentals, theme: str = "light") -> go.Figure:
    """Chiffre d'affaires, résultat net et flux de trésorerie disponible par exercice (même unité, même axe)."""
    p = PALETTES[theme]
    years = list(reversed(fundamentals.years))
    labels = [y.year_end[:4] for y in years]
    fig = go.Figure()
    for position, (name, attribute) in enumerate(
        (("Chiffre d'affaires", "revenue"), ("Résultat net", "net_income"), ("Flux de trésorerie disponible", "free_cash_flow"))
    ):
        values = [getattr(y, attribute) for y in years]
        fig.add_bar(
            x=labels, y=[None if v is None else v / 1e9 for v in values], name=name,
            marker={"color": p["series"][position], "line": {"width": 0}},
            hovertemplate=name + " %{x} : %{y:.2f} Md<extra></extra>",
        )
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.06)
    fig.update_xaxes(type="category", title_text="Exercice")
    return _layout(
        fig, theme, f"{fundamentals.ticker} — comptes annuels", 380,
        f"Milliards ({fundamentals.currency or 'devise de cotation'})",
    )


def range_figure(ranges: list, price: float, currency: str = "", theme: str = "light") -> go.Figure:
    """Fourchettes de cours à 80 % par horizon : une barre de la borne basse à la borne haute,
    le cours actuel en repère. Plus l'horizon est long, plus la barre est large."""
    p = PALETTES[theme]
    labels = [r.horizon for r in ranges][::-1]
    lows = [r.low for r in ranges][::-1]
    highs = [r.high for r in ranges][::-1]
    fig = go.Figure()
    fig.add_bar(
        y=labels, x=[h - l for h, l in zip(highs, lows)], base=lows, orientation="h",
        marker={"color": f"rgba({p['band']},0.30)", "line": {"color": p["s1"], "width": 1.5}, "cornerradius": 6},
        customdata=[[l, h] for l, h in zip(lows, highs)],
        hovertemplate="%{y} : de %{customdata[0]:,.2f} à %{customdata[1]:,.2f} " + currency + "<extra></extra>",
        width=0.46,
    )
    fig.add_vline(x=price, line={"color": p["text"], "width": 2})
    span = max(highs) - min(lows)
    for label, low, high in zip(labels, lows, highs):
        fig.add_annotation(x=low, y=label, text=f"{low:,.2f}".replace(",", " ").replace(".", ","), showarrow=False,
                           xanchor="right", xshift=-8, font={"color": p["text"], "size": 12})
        fig.add_annotation(x=high, y=label, text=f"{high:,.2f}".replace(",", " ").replace(".", ","), showarrow=False,
                           xanchor="left", xshift=8, font={"color": p["text"], "size": 12})
    fig.add_annotation(x=price, y=1.0, yref="paper", yshift=10, text="cours actuel", showarrow=False,
                       font={"color": p["muted"], "size": 11})
    fig.update_layout(showlegend=False, hovermode="closest")
    fig.update_xaxes(range=[min(lows) - span * 0.26, max(highs) + span * 0.26], showticklabels=False)
    fig = _layout(fig, theme, "Où le cours peut aller — fourchettes à 80 %", 140 + 54 * len(labels))
    fig.update_layout(margin={"l": 10, "r": 10, "t": 78, "b": 18})
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)", tickfont={"color": p["text"], "size": 13})
    return fig
