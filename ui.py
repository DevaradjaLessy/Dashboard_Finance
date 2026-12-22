"""Système de design du tableau de bord.

Un seul endroit pour l'apparence : couleurs, cartes, badges d'état, en-têtes de page.
Chaque page appelle `apply_design()` puis `page_header(...)`, et utilise les composants
ci-dessous au lieu de bricoler du HTML.

Principes :
- une couleur d'accent (le bleu des graphiques) ; le reste est neutre ;
- les couleurs d'état (favorable, attention, alerte) ne sont jamais seules : elles
  accompagnent toujours une icône et un libellé ;
- les chiffres importants dans des cartes, alignés et de même taille ;
- tout texte variable est échappé avant d'être inséré dans la page.
"""

from __future__ import annotations

import html

import streamlit as st

# Jetons de couleur par thème. Les mêmes valeurs que .streamlit/config.toml et charts.py.
TOKENS = {
    "light": {
        "surface": "#ffffff", "page": "#f6f7f9", "text": "#14171f", "muted": "#5b6472", "border": "#dfe3e9",
        "accent": "#257de0", "accent_soft": "#e9f2fd", "accent_text": "#1757a6",
        "good": "#0aac23", "good_soft": "#e6f6e9", "good_text": "#006c10",
        "warning": "#fbb315", "warning_soft": "#fff4d9", "warning_text": "#7a5200",
        "serious": "#f18a59", "serious_soft": "#fdeee6", "serious_text": "#99421a",
        "critical": "#dc3c3d", "critical_soft": "#fbe9e9", "critical_text": "#a32424",
        "neutral_soft": "#eef1f5", "shadow": "0 1px 2px rgba(20,23,31,.05), 0 4px 14px rgba(20,23,31,.04)",
    },
    "dark": {
        "surface": "#191c23", "page": "#111318", "text": "#eef0f4", "muted": "#9aa3b2", "border": "#2b303b",
        "accent": "#338ced", "accent_soft": "#152a44", "accent_text": "#8cc0f7",
        "good": "#0aac23", "good_soft": "#11301a", "good_text": "#5fd472",
        "warning": "#fbb315", "warning_soft": "#3a2e0c", "warning_text": "#fcd06a",
        "serious": "#f18a59", "serious_soft": "#3b2318", "serious_text": "#f7b292",
        "critical": "#dc3c3d", "critical_soft": "#3b1a1b", "critical_text": "#f08a8b",
        "neutral_soft": "#1d2129", "shadow": "0 1px 2px rgba(0,0,0,.4)",
    },
}

# Ton et icône de chaque conclusion. L'icône et le libellé portent le sens ; la couleur le renforce.
TONES = {
    "good": "✓", "accent": "◆", "neutral": "●", "warning": "▲", "serious": "▼", "critical": "✕",
}
CATEGORY_TONES = {
    "Opportunité intéressante": "good", "Achat à étudier": "accent", "Surveillance": "neutral",
    "Attente d'un meilleur prix": "warning", "Position à conserver": "neutral", "Vente à étudier": "serious",
    "Risque élevé": "critical",
    "INVESTIR": "good", "VENDRE": "serious", "VENDRE / ALLÉGER": "serious", "ATTENDRE": "neutral",
    "Scénario central : haussier": "good", "Scénario central : baissier": "serious", "Scénario central : neutre": "neutral",
}
RISK_TONES = {"faible": "good", "modéré": "warning", "élevé": "critical"}


def theme() -> str:
    """Thème clair ou sombre de Streamlit."""
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def apply_design() -> None:
    """Injecte la feuille de style commune. À appeler en haut de chaque page."""
    t = TOKENS[theme()]
    st.html(f"""
<style>
:root {{
  --ci-surface:{t['surface']}; --ci-text:{t['text']}; --ci-muted:{t['muted']}; --ci-border:{t['border']};
  --ci-accent:{t['accent']}; --ci-accent-soft:{t['accent_soft']}; --ci-accent-text:{t['accent_text']};
  --ci-neutral-soft:{t['neutral_soft']}; --ci-shadow:{t['shadow']};
}}
/* Largeur de lecture et respiration */
[data-testid="stMainBlockContainer"] {{ max-width: 1240px; padding-top: 3.6rem; padding-bottom: 4rem; }}
/* Chiffres : mêmes largeurs de caractères, pour des colonnes qui s'alignent */
[data-testid="stMetricValue"], .ci-kpi-value, [data-testid="stDataFrame"] {{ font-variant-numeric: tabular-nums; }}
/* Les indicateurs deviennent des cartes */
[data-testid="stMetric"] {{
  background: var(--ci-surface); border: 1px solid var(--ci-border); border-radius: 14px;
  padding: 14px 16px 12px; box-shadow: var(--ci-shadow); height: 100%;
}}
[data-testid="stMetricLabel"] p {{ color: var(--ci-muted); font-size: .82rem; font-weight: 600; letter-spacing: .01em; }}
[data-testid="stMetricValue"] {{ line-height: 1.2; }}
/* Onglets : soulignement net, libellés lisibles */
[data-baseweb="tab-list"] {{ gap: 6px; border-bottom: 1px solid var(--ci-border); }}
[data-baseweb="tab"] {{ padding: 8px 14px; border-radius: 10px 10px 0 0; }}
[data-baseweb="tab"] p {{ font-size: .95rem; font-weight: 600; }}
[data-baseweb="tab"][aria-selected="true"] {{ background: var(--ci-accent-soft); }}
/* Titres de section */
h2, h3 {{ letter-spacing: -.01em; }}
[data-testid="stCaptionContainer"] {{ color: var(--ci-muted); }}
/* Tableaux, graphiques, formulaires et replis : même bord, même arrondi */
[data-testid="stDataFrame"], [data-testid="stExpander"] details, [data-testid="stForm"] {{
  border-radius: 14px; background: var(--ci-surface);
}}
[data-testid="stPlotlyChart"] {{
  background: var(--ci-surface); border: 1px solid var(--ci-border); border-radius: 14px;
  padding: 10px 12px 4px; box-shadow: var(--ci-shadow);
}}
[data-testid="stForm"] {{ border: 1px solid var(--ci-border); box-shadow: var(--ci-shadow); }}
/* Barre latérale : menu */
[data-testid="stSidebar"] [data-testid="stPageLink"] a {{ border-radius: 10px; padding: 7px 10px; }}
.ci-nav-active {{ display: flex; align-items: center; gap: 9px; border-radius: 10px; padding: 7px 10px;
  background: var(--ci-accent-soft); color: var(--ci-accent-text); font-weight: 650; font-size: .93rem; }}
.ci-nav-section {{ color: var(--ci-muted); font-size: .74rem; font-weight: 700; letter-spacing: .09em;
  text-transform: uppercase; margin: 14px 0 2px 10px; }}

/* ---------- Composants maison ---------- */
.ci-hero {{ margin: 0 0 1.4rem; }}
.ci-eyebrow {{ color: var(--ci-accent-text); font-size: .78rem; font-weight: 700; letter-spacing: .09em; text-transform: uppercase; }}
.ci-hero h1 {{ font-size: 2rem; font-weight: 700; letter-spacing: -.02em; margin: .15rem 0 .35rem; padding: 0; color: var(--ci-text); }}
.ci-hero p {{ color: var(--ci-muted); font-size: 1rem; margin: 0; max-width: 78ch; }}
.ci-card {{
  background: var(--ci-surface); border: 1px solid var(--ci-border); border-radius: 16px;
  padding: 20px 22px; box-shadow: var(--ci-shadow); margin-bottom: 1rem;
}}
.ci-asset {{ display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between; gap: 14px 28px; }}
.ci-asset-name {{ font-size: 1.45rem; font-weight: 700; letter-spacing: -.01em; color: var(--ci-text); line-height: 1.25; }}
.ci-chip {{
  display: inline-block; font-size: .78rem; font-weight: 650; color: var(--ci-muted);
  background: var(--ci-neutral-soft); border-radius: 6px; padding: 2px 8px; margin-right: 6px;
}}
.ci-price {{ font-size: 2.1rem; font-weight: 700; letter-spacing: -.02em; font-variant-numeric: tabular-nums; color: var(--ci-text); line-height: 1.1; }}
.ci-price small {{ font-size: .95rem; font-weight: 600; color: var(--ci-muted); margin-left: 4px; }}
.ci-sub {{ color: var(--ci-muted); font-size: .88rem; }}
.ci-badge {{
  display: inline-flex; align-items: center; gap: 8px; border-radius: 999px; padding: 6px 14px 6px 12px;
  font-weight: 650; font-size: .98rem; border: 1px solid transparent;
}}
.ci-reason {{ color: var(--ci-muted); margin: .55rem 0 0; font-size: .95rem; }}
.ci-kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 0 0 1rem; }}
.ci-kpi {{
  background: var(--ci-surface); border: 1px solid var(--ci-border); border-radius: 14px;
  padding: 14px 16px 12px; box-shadow: var(--ci-shadow); border-left-width: 4px;
}}
.ci-kpi-label {{ color: var(--ci-muted); font-size: .82rem; font-weight: 600; }}
.ci-kpi-value {{ font-size: 1.55rem; font-weight: 700; letter-spacing: -.01em; color: var(--ci-text); line-height: 1.3; }}
.ci-kpi-hint {{ color: var(--ci-muted); font-size: .8rem; }}
.ci-bars {{ display: grid; gap: 12px; }}
.ci-bar-head {{ display: flex; justify-content: space-between; font-size: .9rem; font-weight: 600; color: var(--ci-text); margin-bottom: 5px; }}
.ci-bar-head span:last-child {{ color: var(--ci-muted); font-variant-numeric: tabular-nums; }}
.ci-track {{ height: 8px; border-radius: 999px; background: var(--ci-neutral-soft); overflow: hidden; }}
.ci-fill {{ height: 100%; border-radius: 999px; background: var(--ci-accent); }}
.ci-brand {{ padding: 4px 4px 14px; }}
.ci-brand-name {{ font-weight: 750; font-size: 1.12rem; letter-spacing: -.01em; color: var(--ci-text); }}
.ci-brand-tag {{ color: var(--ci-muted); font-size: .8rem; }}
.ci-section {{ font-size: 1.05rem; font-weight: 650; color: var(--ci-text); margin: 1.2rem 0 .5rem; }}
</style>
""")


def _e(text) -> str:
    return html.escape(str(text), quote=True)


def page_header(title: str, subtitle: str = "", eyebrow: str = "") -> None:
    """En-tête de page : rubrique, titre, phrase d'explication."""
    st.html(
        '<div class="ci-hero">'
        + (f'<div class="ci-eyebrow">{_e(eyebrow)}</div>' if eyebrow else "")
        + f"<h1>{_e(title)}</h1>"
        + (f"<p>{_e(subtitle)}</p>" if subtitle else "")
        + "</div>"
    )


def badge_html(label: str, tone: str = "neutral") -> str:
    """Pastille d'état : icône + libellé, la couleur ne porte jamais le sens à elle seule."""
    t = TOKENS[theme()]
    soft = t.get(f"{tone}_soft", t["neutral_soft"])
    text = t.get(f"{tone}_text", t["text"])
    edge = t.get(tone, t["border"]) if tone != "neutral" else t["border"]
    return (
        f'<span class="ci-badge" style="background:{soft};color:{text};border-color:{edge}">'
        f'<span aria-hidden="true">{TONES.get(tone, "●")}</span>{_e(label)}</span>'
    )


def badge(label: str, tone: str | None = None) -> None:
    st.html(badge_html(label, tone or CATEGORY_TONES.get(label, "neutral")))


def kpi_row(items: list[dict]) -> None:
    """Rangée de cartes chiffrées. Chaque élément : label, value, hint (facultatif), tone (facultatif)."""
    t = TOKENS[theme()]
    cards = []
    for item in items:
        tone = item.get("tone")
        edge = t.get(tone, t["border"]) if tone else t["border"]
        icon = f'{TONES.get(tone, "")} ' if tone else ""
        cards.append(
            f'<div class="ci-kpi" style="border-left-color:{edge}">'
            f'<div class="ci-kpi-label">{_e(item["label"])}</div>'
            f'<div class="ci-kpi-value">{_e(icon)}{_e(item["value"])}</div>'
            f'<div class="ci-kpi-hint">{_e(item.get("hint", ""))}</div></div>'
        )
    st.html('<div class="ci-kpis">' + "".join(cards) + "</div>")


def asset_hero(name: str, ticker: str, price: str, currency: str, as_of: str, category: str, reason: str,
               chips: list[str] | None = None) -> None:
    """Carte d'identité d'un actif : nom, cours, conclusion."""
    tone = CATEGORY_TONES.get(category, "neutral")
    chip_html = "".join(f'<span class="ci-chip">{_e(c)}</span>' for c in [ticker] + (chips or []))
    st.html(
        '<div class="ci-card"><div class="ci-asset">'
        f'<div><div class="ci-asset-name">{_e(name)}</div><div style="margin-top:6px">{chip_html}</div></div>'
        f'<div style="text-align:right"><div class="ci-price">{_e(price)}<small>{_e(currency)}</small></div>'
        f'<div class="ci-sub">clôture du {_e(as_of)}</div></div></div>'
        f'<div style="margin-top:16px">{badge_html(category, tone)}'
        f'<p class="ci-reason">Parce que {_e(reason)}. Une piste à étudier, jamais une garantie.</p></div></div>'
    )


def score_bars(points: dict[str, float], maxima: dict[str, float]) -> None:
    """Barres de progression par thème de la grille de lecture."""
    rows = []
    for name, maximum in maxima.items():
        got = points.get(name, 0.0)
        width = 0 if not maximum else max(min(got / maximum * 100, 100), 0)
        rows.append(
            f'<div><div class="ci-bar-head"><span>{_e(name.capitalize())}</span>'
            f'<span>{got:g} / {maximum:g}</span></div>'
            f'<div class="ci-track"><div class="ci-fill" style="width:{width:.0f}%"></div></div></div>'
        )
    st.html('<div class="ci-card"><div class="ci-bars">' + "".join(rows) + "</div></div>")


def section(title: str) -> None:
    st.html(f'<div class="ci-section">{_e(title)}</div>')


def sidebar_brand() -> None:
    st.sidebar.html(
        '<div class="ci-brand"><div class="ci-brand-name"><span style="color:var(--ci-accent)">◆</span> Copilote</div>'
        '<div class="ci-brand-tag">Aide à la décision · aucun ordre exécuté</div></div>'
    )


def sidebar_active_page(title: str, icon: str) -> None:
    """Entrée de menu de la page affichée (mise en avant, non cliquable)."""
    st.sidebar.html(f'<div class="ci-nav-active" aria-current="page"><span aria-hidden="true">{_e(icon)}</span>{_e(title)}</div>')


def show(fig) -> None:
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def money(value: float | None, currency: str = "") -> str:
    """Montant avec espaces pour les milliers : « 12 345 EUR »."""
    if value is None:
        return "—"
    return f"{value:,.0f}".replace(",", " ") + (f" {currency}" if currency else "")


def signed_money(value: float, currency: str = "") -> str:
    return f"{value:+,.0f}".replace(",", " ") + (f" {currency}" if currency else "")
