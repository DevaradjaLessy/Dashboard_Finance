"""Assemblage du rapport final en Markdown.

Répartition voulue : tous les TABLEAUX DE CHIFFRES sont écrits ici, par Python, à
partir du rapport quantitatif. Les agents LLM ne fournissent que le texte d'analyse.
Un chiffre du tableau ne peut donc pas avoir été inventé.
"""

from __future__ import annotations

import re

from pydantic import BaseModel

from agents.cio_agent import CIODecision, Recommendation
from agents.news_agent import NewsReport
from agents.quant_agent import QuantReport
from agents.risk_agent import RiskAnalysis

VERDICT_LABELS = {
    "verdict": {"INVESTIR": "INVESTIR", "VENDRE": "VENDRE / ALLÉGER", "ATTENDRE": "ATTENDRE"},
    "neutre": {
        "INVESTIR": "Scénario central : haussier",
        "VENDRE": "Scénario central : baissier",
        "ATTENDRE": "Scénario central : neutre",
    },
}


def clean(text: str) -> str:
    """Neutralise un texte rédigé par un LLM avant de l'insérer dans le rapport.

    Sans cela, un champ contenant un retour à la ligne, un « # » ou un « | »
    pourrait fabriquer un faux titre ou une fausse ligne de tableau, impossible à
    distinguer des chiffres calculés. Le texte devient une simple ligne de prose.
    """
    text = re.sub(r"\s+", " ", str(text)).strip()
    text = text.replace("|", "/").replace("*", "").replace("`", "'")
    # Marqueurs Markdown de début de ligne. Un tiret ou un plus n'est retiré que s'il
    # est suivi d'une espace : « -12 % en un mois » doit garder son signe.
    return re.sub(r"^(?:[#>=]+\s*|[-+]\s+)+", "", text)


def sanitize(model: BaseModel) -> BaseModel:
    """Copie d'une réponse LLM dont tous les textes sont passés par `clean`."""

    def walk(value):
        if isinstance(value, str):
            return clean(value)
        if isinstance(value, list):
            return [walk(item) for item in value]
        if isinstance(value, dict):
            return {key: walk(item) for key, item in value.items()}
        return value

    return type(model).model_validate(walk(model.model_dump()))


# Pourcentages « de langage courant » qui ne sont pas des statistiques de l'actif.
COMMON_PERCENTAGES = {0.0, 1.0, 5.0, 10.0, 20.0, 50.0, 90.0, 95.0, 100.0}
# Un nombre suivi de l'un de ces mots est une durée ou un décompte, pas une statistique.
_UNITS = r"(?:jours?|j|séances?|semaines?|mois|ans?|années?|fois|heures?|h|ATR|horizons?|scénarios?|configurations?|périodes?|dates?|titres?|cas|sur|e|er|ème)\b"
_NUMBER = re.compile(
    r"(?<![\w.,/])(\d{1,3}(?:[ \u202f]\d{3})+|\d+)(?:[.,](\d+))?\s?(%|pour cent|points?\b)?", re.IGNORECASE
)


def _known_numbers(
    quant: QuantReport, extra: list[float], context: dict | None = None
) -> tuple[set[float], set[float]]:
    """Nombres issus du calcul, séparés en pourcentages (champs `*_pct`) et autres valeurs."""
    percentages: set[float] = set(COMMON_PERCENTAGES) | {abs(float(v)) for v in extra}
    others: set[float] = set()

    def collect(value, is_pct: bool) -> None:
        if isinstance(value, bool) or value is None:
            return
        if isinstance(value, (int, float)):
            (percentages if is_pct else others).add(abs(float(value)))
            # Un montant des comptes se cite en millions ou en milliards.
            if not is_pct and abs(value) >= 1e6:
                others.update({abs(value) / 1e6, abs(value) / 1e9})
        elif isinstance(value, list):
            for item in value:
                collect(item, is_pct)
        elif isinstance(value, dict):
            for key, item in value.items():
                collect(item, is_pct or key.endswith("_pct") or key in ("change_20d", "skill_pct"))

    collect(quant.llm_view(), False)
    collect(context or {}, False)
    return percentages, others


def _matches(token_value: float, decimals: int, known: set[float]) -> bool:
    """Le nombre cité correspond-il à une valeur calculée, à l'arrondi affiché près ?"""
    return any(abs(round(k, decimals) - token_value) < 10 ** -(decimals + 3) for k in known)


def unverified_numbers(
    texts: list[str],
    quant: QuantReport,
    extra: list[float],
    sources: list[str] | None = None,
    context: dict | None = None,
) -> list[str]:
    """Chiffres cités par les LLM qu'on ne retrouve ni dans le calcul ni dans les sources.

    Garde-fou partiel, à lire comme tel : il attrape les pourcentages et les montants
    inventés, pas une affirmation fausse écrite sans chiffre. Un nombre signalé n'est
    pas forcément faux (il peut être une somme ou une différence), il est non vérifié.

    Args:
        texts: champs rédigés par les LLM.
        extra: pourcentages légitimes hors rapport quant (confiance, taille…).
        sources: textes d'origine (titres de presse) où un chiffre cité peut figurer.
    """
    percentages, others = _known_numbers(quant, extra, context)
    source_text = " ".join(sources or [])
    suspects: list[str] = []
    for text in texts:
        for match in _NUMBER.finditer(text):
            whole, fraction, unit = match.group(1), match.group(2) or "", (match.group(3) or "").lower()
            after = text[match.end():].lstrip()
            is_pct = bool(unit)
            if not is_pct and re.match(_UNITS, after, re.IGNORECASE):
                continue  # durée ou décompte (« 30 jours », « 25 sur 40 »), pas une statistique
            value = float(whole.replace(" ", "").replace("\u202f", "") + ("." + fraction if fraction else ""))
            if not is_pct and not fraction and (value <= 12 or 1900 <= value <= 2100):
                continue  # petits entiers du langage courant, années
            label = match.group(0).strip()
            if label in source_text:
                continue
            known = percentages if is_pct else others | percentages
            if not _matches(value, len(fraction), known) and label not in suspects:
                suspects.append(label)
    return suspects


def _llm_texts(*models: BaseModel) -> list[str]:
    texts: list[str] = []

    def walk(value) -> None:
        if isinstance(value, str):
            texts.append(value)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)

    for model in models:
        walk(model.model_dump())
    return texts


def verdict_label(verdict: str, display_mode: str = "verdict") -> str:
    return VERDICT_LABELS.get(display_mode, VERDICT_LABELS["verdict"])[verdict]


def fmt_price(value: float | None) -> str:
    """Prix lisible quel que soit l'ordre de grandeur (0,000123 comme 68 000)."""
    if value is None:
        return "—"
    if abs(value) >= 1000:
        return f"{value:,.0f}".replace(",", " ")
    if abs(value) >= 10:
        return f"{value:,.2f}".replace(",", " ").replace(".", ",")
    if abs(value) >= 1:
        # Quatre décimales sous 10 : un taux de change à 1,0668 et son seuil
        # d'invalidation à 1,0566 ne doivent pas s'afficher tous deux « 1,07 ».
        return f"{value:.4f}".replace(".", ",")
    return f"{value:.6g}".replace(".", ",")


def fmt_signed(value: float) -> str:
    """Montant entier avec son signe et des espaces pour les milliers (+1 250)."""
    return f"{value:+,.0f}".replace(",", " ")


def fmt_pct(value: float | None, signed: bool = True, digits: int = 1) -> str:
    if value is None:
        return "—"
    text = f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    return text.replace(".", ",") + " %"


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items) if items else "- (rien à signaler)"


def _backtest_block(quant: QuantReport) -> str:
    """Ce que la méthode aurait donné dans le passé, face au simple taux de base."""
    bt = quant.backtest
    if bt is None:
        return (
            "**Test glissant** — historique trop court pour vérifier la méthode sur cet actif : "
            "ses probabilités ne sont pas validées."
        )
    rows = [
        f"**Test glissant** ({bt.n_dates} dates, du {bt.start} au {bt.end}) — {bt.conclusion}",
        "",
        "| Horizon | Erreur de la méthode | Erreur du taux de base | Écart | Crédit accordé à la méthode |",
        "|---|---|---|---|---|",
    ]
    for b in bt.horizons:
        verdict = "mieux, écart net" if b.significant else "mieux, non significatif" if b.skill_pct > 0 else "moins bien"
        rows.append(
            f"| {b.days} jours | {str(b.brier_model).replace('.', ',')} | {str(b.brier_base).replace('.', ',')} | "
            f"{fmt_pct(b.skill_pct)} ({verdict}) | {fmt_pct(b.blend_weight * 100, False, 0)} |"
        )
    rows += [
        "",
        "_Erreur : score de Brier, écart quadratique moyen entre la probabilité annoncée et ce qui s'est "
        "produit (plus bas = mieux). La « hausse retenue » du tableau ci-dessus applique ce crédit : à 0 %, "
        "elle est égale au taux de base._",
    ]
    return "\n".join(rows)


def _amount(value: float | None) -> str:
    """Montant des comptes en milliards ou en millions."""
    if value is None:
        return "—"
    if abs(value) >= 1e9:
        return f"{value / 1e9:,.1f} Md".replace(",", " ").replace(".", ",")
    return f"{value / 1e6:,.0f} M".replace(",", " ")


def _num(value: float | None, digits: int = 1, suffix: str = "") -> str:
    return "—" if value is None else f"{value:.{digits}f}".replace(".", ",") + suffix


def _fundamentals_block(f) -> str:
    """Tableaux des fondamentaux, écrits par Python à partir des comptes publiés."""
    if f is None:
        return (
            "_Sans objet ou indisponibles pour cet actif (fonds, indice, crypto, matière première ou "
            "société non couverte par la source) : l'analyse ci-dessous est uniquement technique._"
        )
    history = ["| Exercice clos le | Chiffre d'affaires | Résultat net | Flux de trésorerie disponible | Bénéfice par action | PER à la clôture |",
               "|---|---|---|---|---|---|"]
    for y in f.years:
        history.append(
            f"| {y.year_end} | {_amount(y.revenue)} | {_amount(y.net_income)} | {_amount(y.free_cash_flow)} | "
            f"{_num(y.eps, 2)} | {_num(y.per_at_close)} |"
        )
    ratios = [
        "| Croissance | Rentabilité | Bilan | Valorisation |",
        "|---|---|---|---|",
        f"| Chiffre d'affaires : {fmt_pct(f.revenue_growth_pct)} | Marge opérationnelle : {fmt_pct(f.operating_margin_pct, False)} | "
        f"Dette nette / EBITDA : {_num(f.net_debt_to_ebitda, 2)} | PER : {_num(f.per)} ({f.per_basis}) |",
        f"| Sur 3 ans, par an : {fmt_pct(f.revenue_cagr_3y_pct)} | Marge nette : {fmt_pct(f.net_margin_pct, False)} | "
        f"Dette / capitaux propres : {_num(f.debt_to_equity, 2)} | PER médian historique : {_num(f.per_median_history)} |",
        f"| Résultat net : {fmt_pct(f.net_income_growth_pct)} | Rentabilité des capitaux propres : {fmt_pct(f.roe_pct, False)} | "
        f"Couverture des intérêts : {_num(f.interest_coverage, 1, ' fois')} | Cours / actif net : {_num(f.price_to_book, 2)} |",
        f"| Bénéfice par action : {fmt_pct(f.eps_growth_pct)} | Rentabilité du capital investi : {fmt_pct(f.roic_pct, False)} | "
        f"Liquidité générale : {_num(f.current_ratio, 2)} | Rendement du dividende : {fmt_pct(f.dividend_yield_pct, False, 2)} |",
    ]
    signals = "\n".join(f"- {s.text} ({s.tone})" for s in f.signals) or "- (aucun constat)"
    notes = "\n".join(f"- {note}" for note in f.notes)
    missing = f"\n- Ratios non calculables faute de données : {', '.join(f.missing)}." if f.missing else ""
    return (
        f"Comptes de l'exercice clos le {f.last_fiscal_year}, en {f.currency or 'devise de cotation'} ; "
        f"capitalisation {_amount(f.market_cap)}.\n\n" + "\n".join(ratios) + "\n\n" + "\n".join(history)
        + f"\n\n**Lecture des comptes**\n\n{signals}\n\n**Réserves**\n\n{notes}{missing}"
    )


def _stats_table(quant: QuantReport) -> str:
    rows = [
        "| Horizon | Hausse retenue | Hausse (configurations similaires) | Intervalle à 95 % | Taux de base | Rendement moyen | Gain moyen | Perte moyenne | Gain/perte | Pire cas |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for h in quant.horizons:
        ratio = f"{h.reward_risk:.2f}".replace(".", ",") if h.reward_risk is not None else "—"
        kept = f"**{fmt_pct(h.prob_up_adjusted_pct, False)}**" if h.prob_up_adjusted_pct is not None else "non validée"
        rows.append(
            f"| {h.days} jours | {kept} | {fmt_pct(h.prob_up_pct, False)} | "
            f"{fmt_pct(h.ci_low_pct, False)} à {fmt_pct(h.ci_high_pct, False)} | "
            f"{fmt_pct(h.base_rate_up_pct, False)} | {fmt_pct(h.mean_return_pct, digits=2)} | "
            f"{fmt_pct(h.avg_gain_pct, digits=2)} | {fmt_pct(h.avg_loss_pct, digits=2)} | "
            f"{ratio} | {fmt_pct(h.worst_pct, digits=2)} |"
        )
    return "\n".join(rows)


def _scenario_table(quant: QuantReport, decision: CIODecision) -> str:
    h = quant.horizon(30)
    band = fmt_pct(h.neutral_band_pct, False, 2)
    return "\n".join(
        [
            "| Scénario à 30 jours | Fréquence observée | Description |",
            "|---|---|---|",
            f"| Haussier (au-delà de +{band}) | {fmt_pct(h.scen_up_pct, False)} | {decision.scenario_haussier} |",
            f"| Neutre (entre −{band} et +{band}) | {fmt_pct(h.scen_flat_pct, False)} | {decision.scenario_neutre} |",
            f"| Baissier (en deçà de −{band}) | {fmt_pct(h.scen_down_pct, False)} | {decision.scenario_baissier} |",
        ]
    )


def _context_table(quant: QuantReport) -> str:
    if not quant.context:
        return "_Repères inter-marchés indisponibles au moment de l'analyse._"
    rows = [
        "| Repère | Dernier niveau | Variation sur 20 séances | Corrélation 60 séances | Corrélation en stress |",
        "|---|---|---|---|---|",
    ]
    for c in quant.context:
        change = f"{c.change_20d:+.2f}".replace(".", ",") + (" %" if c.change_unit == "%" else " pt")
        corr = "—" if c.corr_60d is None else f"{c.corr_60d:+.2f}".replace(".", ",")
        stress = "—" if c.corr_stress is None else f"{c.corr_stress:+.2f}".replace(".", ",")
        rows.append(f"| {c.label} | {fmt_price(c.last)} | {change} | {corr} | {stress} |")
    n_stress = max(c.n_stress for c in quant.context)
    rows.append("")
    rows.append(
        f"_Stress : les {n_stress} séances des deux dernières années où le S&P 500 a perdu 1 % ou plus. "
        "Corrélations calculées à date égale : entre places de fuseaux horaires différents "
        "(Europe et États-Unis), elles sous-estiment le lien réel._"
    )
    return "\n".join(rows)


def _decision_block(reco: Recommendation, quant: QuantReport, display_mode: str) -> str:
    neutral = display_mode == "neutre"
    lines: list[str] = []
    if reco.verdict == "ATTENDRE":
        lines.append(
            f"- **Seuils de révision** : l'analyse est à refaire si le cours sort de la bande "
            f"{fmt_price(reco.band_low)} – {fmt_price(reco.band_high)} dans les 30 jours "
            f"(mouvement absolu médian de l'actif sur cette durée)."
        )
        lines.append("- **Taille de position** : aucune position nouvelle.")
    else:
        side = "sous" if reco.verdict == "INVESTIR" else "au-dessus de"
        lines.append(
            f"- **Prix d'invalidation** : **{fmt_price(reco.invalidation_price)}** "
            f"({reco.invalidation_label}, à {fmt_pct(reco.invalidation_distance_pct, False, 2)} du cours). "
            f"Si le cours passe {side} ce niveau, l'analyse est fausse."
        )
        if reco.win_30d_pct is not None:
            lines.append(
                f"- **Réussite historique avec ce niveau** (bon sens à l'échéance et niveau jamais touché, "
                f"règle de l'auto-évaluation) : {fmt_pct(reco.win_7d_pct, False)} à 7 jours, "
                f"{fmt_pct(reco.win_30d_pct, False)} à 30 jours ; niveau touché dans "
                f"{fmt_pct(reco.hit_30d_pct, False)} des cas en 30 jours."
            )
        prefix = "Si vous agissez, taille indicative" if neutral else "Taille de position suggérée"
        lines.append(
            f"- **{prefix}** : **{fmt_pct(reco.position_size_pct, False)}** "
            f"({reco.size_meaning} ; réduction « {reco.size_factor} » appliquée)."
        )
    lines.extend(f"- {note}" for note in reco.notes)
    return "\n".join(lines)


def render_markdown(
    quant: QuantReport,
    news: NewsReport,
    risk: RiskAnalysis,
    decision: CIODecision,
    reco: Recommendation,
    display_mode: str = "verdict",
    fundamentals=None,
    position: dict | None = None,
) -> str:
    """Construit le rapport complet en français."""
    # Tout texte venant d'un LLM est neutralisé avant insertion (voir `clean`).
    decision, risk, news = sanitize(decision), sanitize(risk), sanitize(news)
    titles = [item.title for item in news.titres]
    suspects = unverified_numbers(
        _llm_texts(decision, risk) + (_llm_texts(news.analyse) if news.analyse else []),
        quant,
        [reco.confidence, reco.confidence_llm, reco.confidence_cap, reco.position_size_pct,
         reco.invalidation_distance_pct or 0.0]
        + [float(v) for v in (position or {}).values() if isinstance(v, (int, float)) and not isinstance(v, bool)],
        titles,
        fundamentals.model_dump() if fundamentals is not None else None,
    )
    warnings = (
        ["Chiffres cités dans le texte d'analyse qu'on ne retrouve ni dans le calcul ni dans les "
         "titres de presse (non vérifiés) : " + " ; ".join(suspects[:15]) + "."]
        if suspects
        else []
    )
    ind, rk = quant.indicators, quant.risk
    label = verdict_label(reco.verdict, display_mode)
    h30 = quant.horizon(30)

    news_block = "_Aucune actualité exploitable n'a pu être récupérée : cette partie de l'analyse manque._"
    if news.analyse:
        a = news.analyse
        catalysts = "\n".join(
            f"- **{c.titre}** ({c.impact}, échéance : {c.echeance}) — {c.description}"
            for c in a.catalyseurs
        ) or "- (aucun catalyseur relevé)"
        news_block = (
            f"**Sentiment : {a.sentiment}** (score {a.score_sentiment:+d} sur 100, "
            f"d'après {news.n_titres} titres"
            + (f" et {len(news.articles_lus)} article(s) lu(s) en entier" if getattr(news, "articles_lus", None) else "")
            + f" ; couverture de l'actif : {a.couverture}).\n\n"
            f"{a.resume}\n\n**Lecture macro** — {a.lecture_macro}\n\n"
            f"**Catalyseurs**\n{catalysts}\n\n**Risques macroéconomiques**\n{_bullets(a.risques_macro)}\n\n"
            f"_Limite : {a.limites}_"
        )
    if news.sources_en_echec:
        news_block += f"\n\n_Sources non lues : {', '.join(news.sources_en_echec)}._"

    scenarios = "\n".join(
        f"- **{s.titre}** (gravité {s.gravite}) — déclencheur : {s.declencheur} Mécanisme : {s.mecanisme}"
        for s in risk.scenarios_baisse
    ) or "- (aucun scénario détaillé)"

    season = (
        f"{fmt_pct(rk.season_mean_pct, digits=2)} en moyenne, positif {fmt_pct(rk.season_pct_positive, False, 0)} "
        f"du temps sur {rk.season_n_years} années (échantillon minuscule)"
        if rk.season_mean_pct is not None
        else "historique insuffisant"
    )
    volume = (
        f"{rk.volume_ratio_20d:.2f}".replace(".", ",") + " fois la moyenne des 20 séances"
        if rk.volume_ratio_20d is not None
        else "non disponible pour cet actif"
    )

    return f"""# {quant.ticker} — {news.asset_name}

_Analyse du {quant.as_of} · dernier cours {fmt_price(quant.last_close)} · source {quant.source}_

## {label} — confiance {reco.confidence}/100

{decision.justification_incertitude}

{_decision_block(reco, quant, display_mode)}

## 1. Statistiques et probabilités historiques

{decision.resume_statistiques}

{_stats_table(quant)}

Base de calcul : les {quant.n_analogs} configurations passées les plus proches de celle d'aujourd'hui \
({quant.n_independent_30d} périodes de 30 jours sans chevauchement), parmi {quant.n_candidates} séances depuis le \
{quant.history_start}. Le « taux de base » est la fréquence de hausse \
sur tout l'historique : une probabilité qui n'en diffère pas nettement n'est pas un avantage \
(valeur p à 30 jours : {str(h30.p_value).replace(".", ",")}, calculée sur {h30.n_independent} périodes indépendantes).

{_backtest_block(quant)}

**Indicateurs** — tendance {ind.trend} · RSI {str(ind.rsi14).replace(".", ",")} ({ind.rsi_zone}) · \
histogramme MACD {fmt_price(ind.macd_hist)} · écart à la moyenne 50 jours {fmt_pct(ind.dist_sma50_pct, digits=2)} · \
écart à la moyenne 200 jours {fmt_pct(ind.dist_sma200_pct, digits=2)} · ATR {fmt_pct(ind.atr_pct, False, 2)} du cours · \
volatilité annualisée {fmt_pct(ind.vol_annual_pct, False)}.

## 2. Fondamentaux

{_fundamentals_block(fundamentals)}

## 3. Lecture de marché et contexte macro

{decision.lecture_marche}

{_context_table(quant)}

## 4. Mécanique de marché

{decision.mecanique_marche}

- Volatilité : ATR au {rk.atr_pct_percentile:.0f}e centile de son historique.
- Volume de la dernière séance : {volume}.
- Saisonnalité de {rk.season_month} : {season}.

## 5. Thèse haussière contre thèse baissière

**Pour**

{_bullets(decision.these_haussiere)}

**Contre**

{_bullets(decision.these_baissiere)}

## 6. Trois scénarios

{_scenario_table(quant, decision)}

## 7. Risque et asymétrie

- Pire baisse sommet-creux de l'historique : {fmt_pct(rk.max_drawdown_pct)} ; baisse actuelle depuis le plus haut : {fmt_pct(rk.current_drawdown_pct)}.
- Risque de queue à 30 jours : une fois sur vingt, la perte a dépassé {fmt_pct(rk.var5_30d_pct, digits=2)} ; ces pires cas ont perdu {fmt_pct(rk.cvar5_30d_pct, digits=2)} en moyenne.
- Pire creux en cours de route parmi les configurations similaires : {fmt_pct(rk.worst_analog_drawdown_pct, digits=2)}.
- Coûts et exécution : {risk.couts_et_execution}

## 8. Avocat du diable (niveau de risque : {risk.niveau_risque})

**Objection principale** — {risk.argument_le_plus_fort}

**Failles de la thèse haussière**

{_bullets(risk.failles_these_haussiere)}

**Fragilité des statistiques**

{_bullets(risk.fragilite_statistiques)}

**Scénarios de baisse brutale**

{scenarios}

**Risques de queue**

{_bullets(risk.risques_de_queue)}

**Biais à surveiller chez le lecteur**

{_bullets(risk.biais_cognitifs)}

## 9. Actualités et catalyseurs

{news_block}

## 10. Taille de position et révision

{decision.justification_taille}

**Ce qui ferait changer d'avis** — {decision.conditions_de_revision}

## 11. Limites de l'analyse

{_bullets(warnings + decision.limites + quant.limits)}

---
_Outil personnel d'aide à la décision. Ce rapport n'est pas un conseil en investissement et n'exécute \
aucun ordre. Les performances passées ne préjugent pas des performances futures._
"""
