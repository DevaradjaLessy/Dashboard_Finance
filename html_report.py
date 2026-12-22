"""Page HTML statique : `docs/index.html`.

Une seule page, lisible dans n'importe quel navigateur, régénérée à chaque analyse :
taux de réussite réel du système, dernière analyse de chaque actif (verdict,
statistiques, graphiques, simulation, rapport complet) et historique des conseils.

Attention : une page publiée avec GitHub Pages est PUBLIQUE, même si le dépôt est
privé (sauf offre Enterprise). Pour un usage strictement personnel, ouvrez le
fichier localement ou depuis le dépôt.

Sécurité : tout le texte venant des actualités ou des modèles est échappé avant
d'être inséré dans la page (aucun HTML externe n'est interprété).
"""

from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from pathlib import Path

import charts
import database
from config import BASE_DIR, Settings, get_settings
from orchestrator import AnalysisResult
from report import fmt_pct, fmt_price, fmt_signed, verdict_label
from simulation import simulate

OUTPUT_PATH = BASE_DIR / "docs" / "index.html"
VERDICT_ICONS = {"INVESTIR": "✓", "VENDRE": "▼", "ATTENDRE": "●"}  # l'icône et le libellé portent le sens
SIMULATION_AMOUNT = 1000.0

CSS = """
:root { color-scheme: light; --page:#f6f7f9; --card:#ffffff; --text:#14171f; --muted:#5b6472;
        --line:#dfe3e9; --accent:#257de0; --accent-soft:#e9f2fd; --accent-text:#1757a6; --soft:#eef1f5;
        --good:#0aac23; --good-soft:#e6f6e9; --good-text:#006c10;
        --serious:#f18a59; --serious-soft:#fdeee6; --serious-text:#99421a;
        --shadow:0 1px 2px rgba(20,23,31,.05), 0 4px 14px rgba(20,23,31,.04); }
* { box-sizing: border-box; }
body { margin:0; background:var(--page); color:var(--text);
       font:16px/1.55 "Source Sans 3","Source Sans Pro",system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }
main { max-width:1120px; margin:0 auto; padding:40px 18px 72px; }
.brand { font-weight:750; letter-spacing:-.01em; margin:0 0 22px; }
.brand span { color:var(--accent); }
.eyebrow { color:var(--accent-text); font-size:.78rem; font-weight:700; letter-spacing:.09em; text-transform:uppercase; }
h1 { font-size:2.1rem; font-weight:700; letter-spacing:-.02em; margin:.15rem 0 .35rem; }
h2 { font-size:1.4rem; font-weight:700; letter-spacing:-.01em; margin:0 0 6px; }
h3 { font-size:1.05rem; font-weight:650; margin:28px 0 10px; } h4 { font-size:1rem; margin:18px 0 6px; }
h5 { font-size:.95rem; margin:14px 0 4px; }
.sub { color:var(--muted); margin:0 0 28px; max-width:78ch; }
.card { background:var(--card); border:1px solid var(--line); border-radius:16px; padding:22px 24px;
        margin:0 0 22px; box-shadow:var(--shadow); }
.tiles { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin:0 0 20px; }
.tile { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:14px 16px 12px; box-shadow:var(--shadow); }
.card .tile { box-shadow:none; background:var(--page); }
.tile .label { color:var(--muted); font-size:.82rem; font-weight:600; }
.tile .value { font-size:1.5rem; font-weight:700; letter-spacing:-.01em; font-variant-numeric:tabular-nums; line-height:1.3; }
.tile .hint { color:var(--muted); font-size:.8rem; }
.verdict { display:inline-flex; align-items:center; gap:8px; padding:6px 14px 6px 12px; border-radius:999px;
           font-weight:650; border:1px solid var(--line); background:var(--soft); margin:6px 0 14px; }
.verdict.INVESTIR { background:var(--good-soft); border-color:var(--good); color:var(--good-text); }
.verdict.VENDRE { background:var(--serious-soft); border-color:var(--serious); color:var(--serious-text); }
.scroll { overflow-x:auto; border:1px solid var(--line); border-radius:12px; margin:10px 0; }
table { border-collapse:collapse; width:100%; font-size:.92rem; }
th,td { text-align:left; padding:9px 12px; border-bottom:1px solid var(--line); vertical-align:top; }
tbody tr:last-child td { border-bottom:0; }
th { color:var(--muted); font-weight:600; white-space:nowrap; background:var(--soft); }
.num { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
.good { color:var(--good-text); font-weight:650; } .bad { color:#a32424; font-weight:650; } .muted { color:var(--muted); }
details { margin-top:18px; border-top:1px solid var(--line); padding-top:14px; }
summary { cursor:pointer; font-weight:650; color:var(--accent-text); }
nav { margin:0 0 22px; display:flex; flex-wrap:wrap; gap:8px; }
nav a { color:var(--accent-text); background:var(--accent-soft); text-decoration:none; font-weight:650;
        padding:5px 12px; border-radius:999px; font-size:.9rem; }
footer { color:var(--muted); font-size:.85rem; margin-top:36px; }
hr { border:0; border-top:1px solid var(--line); margin:22px 0; }
ul { padding-left:1.2rem; } li { margin:.2rem 0; }
"""


# --------------------------------------------------------------------------- #
# Markdown -> HTML (sous-ensemble utilisé par report.py, tout est échappé)
# --------------------------------------------------------------------------- #
def _inline(text: str) -> str:
    text = html.escape(text, quote=False)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    return re.sub(r"(?<![\w*])_(.+?)_(?![\w*])", r"<em>\1</em>", text)


def markdown_to_html(markdown: str) -> str:
    """Convertit titres, paragraphes, listes, tableaux et filets. Pas de liens ni
    de HTML brut : un texte externe ne peut donc rien injecter dans la page."""
    out: list[str] = []
    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
        elif line.startswith("#"):
            level = min(len(line) - len(line.lstrip("#")), 4)
            out.append(f"<h{level + 1}>{_inline(line.lstrip('#').strip())}</h{level + 1}>")
            i += 1
        elif line.strip() == "---":
            out.append("<hr>")
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([cell.strip() for cell in lines[i].strip().strip("|").split("|")])
                i += 1
            body = [r for r in rows[1:] if not all(set(c) <= set("-: ") for c in r)]
            head = "".join(f"<th>{_inline(c)}</th>" for c in rows[0])
            cells = "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>" for r in body)
            out.append(f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{cells}</tbody></table></div>')
        elif line.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(f"<li>{_inline(lines[i][2:].strip())}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
        else:
            # La première ligne est toujours consommée : quelle que soit sa forme,
            # la boucle avance (une ligne comme « ---- » ne peut pas la bloquer).
            paragraph = [line.strip()]
            i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "|", "- ", "---")):
                paragraph.append(lines[i].strip())
                i += 1
            out.append(f"<p>{_inline(' '.join(paragraph))}</p>")
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# Blocs de la page
# --------------------------------------------------------------------------- #
def _tile(label: str, value: str, hint: str = "") -> str:
    return (
        f'<div class="tile"><div class="label">{html.escape(label)}</div>'
        f'<div class="value">{html.escape(value)}</div><div class="hint">{html.escape(hint)}</div></div>'
    )


def _probability_tile(h) -> str:
    """Probabilité de hausse retenue (recalée par le test glissant), avec ses deux composantes."""
    kept = h.prob_up_adjusted_pct if h.prob_up_adjusted_pct is not None else h.base_rate_up_pct
    return _tile(
        f"Hausse à {h.days} jours (retenue)",
        fmt_pct(kept, False),
        f"similaires {fmt_pct(h.prob_up_pct, False)} · base {fmt_pct(h.base_rate_up_pct, False)}",
    )


def _performance_tiles(perf: dict) -> str:
    tiles = []
    for horizon in (7, 30):
        stats = perf["global"].get(horizon)
        if stats and stats["n"]:
            tiles.append(
                _tile(
                    f"Taux de réussite à {horizon} jours",
                    fmt_pct(stats["taux_reussite_pct"], False),
                    f"{stats['gagnantes']} gagnantes sur {stats['n']} évaluées",
                )
            )
        else:
            tiles.append(_tile(f"Taux de réussite à {horizon} jours", "—", "aucune évaluation échue"))
    tiles.append(_tile("Évaluations en attente", str(perf["en_attente"]), "échéance non atteinte"))
    return '<div class="tiles">' + "".join(tiles) + "</div>"


def _outcome_cell(outcome: str | None, return_pct: float | None) -> str:
    if outcome is None:
        return '<td class="muted">en attente</td>'
    css = "good" if outcome == "GAGNANT" else "bad"
    mark = "✓" if outcome == "GAGNANT" else "✗"
    return f'<td class="{css}">{mark} {outcome.lower()} ({fmt_pct(return_pct, digits=2)})</td>'


def _history_table(rows: list[dict], display_mode: str) -> str:
    if not rows:
        return '<p class="muted">Aucune recommandation enregistrée pour l\'instant.</p>'
    body = []
    for r in rows:
        body.append(
            "<tr>"
            f"<td>{html.escape(r['entry_date'])}</td><td>{html.escape(r['ticker'])}</td>"
            f"<td>{html.escape(verdict_label(r['verdict'], display_mode))}</td>"
            f'<td class="num">{r["confidence"]}/100</td>'
            f'<td class="num">{fmt_price(r["entry_price"])}</td>'
            f'<td class="num">{fmt_price(r["invalidation_price"])}</td>'
            f"{_outcome_cell(r['outcome_7d'], r['return_7d_pct'])}"
            f"{_outcome_cell(r['outcome_30d'], r['return_30d_pct'])}"
            "</tr>"
        )
    return (
        '<div class="scroll"><table><thead><tr><th>Séance</th><th>Actif</th><th>Verdict</th>'
        '<th class="num">Confiance</th><th class="num">Cours</th><th class="num">Invalidation</th>'
        "<th>Résultat à 7 j</th><th>Résultat à 30 j</th></tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def _figure_html(fig, first: list[bool]) -> str:
    """Insère un graphique ; la bibliothèque Plotly n'est chargée qu'une fois."""
    include = "cdn" if first[0] else False
    first[0] = False
    return fig.to_html(full_html=False, include_plotlyjs=include, config={"displaylogo": False})


def _asset_section(result: AnalysisResult, settings: Settings, first: list[bool]) -> str:
    quant, reco = result.quant, result.reco
    label = verdict_label(reco.verdict, settings.display_mode)
    anchor = re.sub(r"[^A-Za-z0-9]", "-", quant.ticker)
    h7, h30 = quant.horizon(7), quant.horizon(30)

    tiles = "".join(
        [
            _tile("Dernier cours", fmt_price(quant.last_close), f"séance du {quant.as_of}"),
            _tile("Confiance", f"{reco.confidence}/100", f"plafond statistique : {reco.confidence_cap}"),
            _probability_tile(h7),
            _probability_tile(h30),
            _tile(
                "Invalidation",
                fmt_price(reco.invalidation_price),
                reco.invalidation_label or "sans objet pour ce verdict",
            ),
        ]
    )

    figures = []
    if result.data is not None:
        figures.append(_figure_html(charts.price_figure(result.data, quant.ticker, reco), first))
    figures.append(_figure_html(charts.distribution_figure(quant, 30), first))

    # Simulation : dans le sens du verdict (un achat « pour information » si ATTENDRE).
    direction = "vente" if reco.verdict == "VENDRE" else "achat"
    stop = reco.invalidation_distance_pct or next(
        (lv.distance_pct for lv in quant.levels if lv.key == f"{direction}_atr_2x"), None
    )
    sim = simulate(
        quant.paths, SIMULATION_AMOUNT, direction, stop,
        round_trip_cost_pct=settings.round_trip_cost_pct, financing_rate_pct=settings.financing_rate_pct,
    )
    figures.append(_figure_html(charts.simulation_figure(sim, quant.currency), first))
    stop_name = "L'invalidation" if reco.invalidation_price is not None else "Un stop indicatif à 2 ATR"
    stop_text = (
        f"{stop_name} (à {fmt_pct(stop, False, 2)} du cours) a été touché dans {fmt_pct(sim.stopped_pct, False)} des cas. "
        if stop is not None
        else ""
    )
    sim_text = (
        f"Pour {fmt_price(SIMULATION_AMOUNT)} engagés ({direction}), coûts d'aller-retour de "
        f"{fmt_pct(settings.round_trip_cost_pct, False, 2)} inclus : résultat positif à 30 jours dans "
        f"{fmt_pct(sim.prob_gain_pct, False)} des cas, médiane {fmt_signed(sim.median_final)}, "
        f"pire cas {fmt_signed(sim.worst_final)}. {stop_text}Le résultat est proportionnel au montant engagé."
    )

    return f"""
<section class="card" id="{anchor}">
  <h2>{html.escape(quant.ticker)} — {html.escape(result.news.asset_name)}</h2>
  <div><span class="verdict {reco.verdict}"><span aria-hidden="true">{VERDICT_ICONS[reco.verdict]}</span>{html.escape(label)}</span></div>
  <div class="tiles">{tiles}</div>
  {''.join(figures)}
  <p class="muted">{html.escape(sim_text)}</p>
  <details><summary>Rapport complet</summary>{markdown_to_html(result.report_md)}</details>
</section>"""


def build_html(results: list[AnalysisResult], settings: Settings | None = None) -> str:
    """Construit la page à partir des analyses fournies et de la base SQLite."""
    settings = settings or get_settings()
    perf = database.performance(settings.db_path)
    history = database.list_predictions(100, settings.db_path)
    complete = [r for r in results if r.reco is not None]
    first = [True]
    sections = "".join(_asset_section(r, settings, first) for r in complete)
    nav = "".join(
        f'<a href="#{re.sub(r"[^A-Za-z0-9]", "-", r.ticker)}">{html.escape(r.ticker)}</a>' for r in complete
    )
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>Analyses de marché</title>
<style>{CSS}</style>
</head>
<body>
<main>
  <div class="brand"><span>◆</span> Copilote</div>
  <div class="eyebrow">Journal des analyses</div>
  <h1>Analyses de marché</h1>
  <p class="sub">Page générée le {generated}. Outil personnel d'aide à la décision : aucun ordre n'est exécuté,
  et aucune de ces analyses ne prédit le sens d'un cours.</p>
  <h3>Fiabilité mesurée du système</h3>
  {_performance_tiles(perf)}
  <nav>{nav}</nav>
  {sections or '<p class="muted">Aucune analyse complète à afficher.</p>'}
  <section class="card"><h2>Historique des recommandations</h2>{_history_table(history, settings.display_mode)}</section>
  <footer>Les statistiques viennent de l'historique réel des cours ; elles décrivent le passé et ne garantissent
  rien. Ce document n'est pas un conseil en investissement.</footer>
</main>
</body>
</html>
"""


def write_html(
    results: list[AnalysisResult], settings: Settings | None = None, path: Path | None = None
) -> Path:
    """Écrit la page et renvoie son chemin."""
    path = path or OUTPUT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_html(results, settings), encoding="utf-8")
    return path
