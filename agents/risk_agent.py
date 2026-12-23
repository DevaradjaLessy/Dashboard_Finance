"""Agent 3 — Risque, « avocat du diable » (LLM).

Mission unique : démolir la thèse d'achat. Il relit les sorties du quant et de
l'agent actualités pour y chercher les failles, les biais, les scénarios de baisse
brutale et tout ce qui pourrait rendre les statistiques passées inutilisables.

Il est volontairement partial : c'est l'agent CIO qui arbitre ensuite.
"""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel

from agents.llm_client import call_structured
from agents.news_agent import NewsReport
from agents.quant_agent import QuantReport
from config import Settings, get_settings


class ScenarioBaisse(BaseModel):
    titre: str
    declencheur: str
    mecanisme: str  # comment la baisse se propagerait
    gravite: Literal["modérée", "élevée", "extrême"]


class RiskAnalysis(BaseModel):
    """Réponse attendue du LLM."""

    failles_these_haussiere: list[str]
    fragilite_statistiques: list[str]  # pourquoi les probabilités calculées pourraient tromper
    scenarios_baisse: list[ScenarioBaisse]
    risques_de_queue: list[str]  # événements rares à fort impact, corrélations en période de stress
    biais_cognitifs: list[str]  # biais qui guettent le lecteur du rapport
    couts_et_execution: str  # frais, écart achat/vente, glissement, financement, levier
    niveau_risque: Literal["faible", "modéré", "élevé", "extrême"]
    argument_le_plus_fort: str  # l'objection la plus sérieuse, en deux ou trois phrases


SYSTEM_PROMPT = """Tu es le contradicteur d'un outil personnel d'aide à la décision financière : \
l'avocat du diable. Un particulier s'appuiera sur le rapport final avant d'engager son propre argent ; \
ton travail est de lui éviter de se raconter une belle histoire.

Ta seule mission : attaquer la thèse d'achat. Tu n'as pas à être équilibré, un autre agent arbitrera. \
Cherche en priorité :
- ce que les statistiques ne disent pas : petit échantillon, intervalle de confiance large, écart au \
taux de base non significatif (regarde `p_value`, calculée sur les seules `n_independent` fenêtres sans chevauchement, \
`ci_low_pct`, `ci_high_pct`, `base_rate_up_pct`), concentration sur quelques épisodes de marché, changement de régime qui rendrait le passé inutilisable ;
- le test glissant (`backtest`) : si `has_skill` est faux ou `skill_pct` négatif, la méthode n'a pas \
battu le simple taux de base sur cet actif, et ses probabilités ne valent pas mieux qu'une moyenne \
historique ;
- l'asymétrie défavorable : rapport gain moyen / perte moyenne, pire cas observé, risque de queue \
(`var5_30d_pct`, `cvar5_30d_pct`, `max_drawdown_pct`, `worst_analog_drawdown_pct`) ;
- les corrélations qui se resserrent en période de stress (`corr_stress` face à `corr_60d`) ;
- les fondamentaux, quand le bloc `<fondamentaux>` en contient : valorisation tendue face à son propre \
historique (`per` contre `per_median_history`), croissance qui ralentit, marges en baisse, dette \
(`net_debt_to_ebitda`, `interest_coverage`), dividende mal couvert. Ne mélange pas les registres : une \
objection technique et une objection fondamentale se présentent séparément ;
- les catalyseurs et risques relevés dans les actualités, et ce que ces actualités ne couvrent pas ;
- les coûts qui grignotent un avantage mince : frais, écart achat/vente, glissement, financement \
d'une position à effet de levier ;
- les biais du lecteur : biais de confirmation, ancrage sur un prix, extrapolation de la tendance \
récente, excès de confiance devant un pourcentage précis.

Règles : appuie chaque critique sur un chiffre ou un élément fourni, en le citant tel quel. \
Décris chaque donnée en français courant, jamais par son nom technique : écris « le test glissant ne montre \
aucun avantage à 30 jours », pas « skill_pct de -5,5 ». \
N'invente aucun chiffre, aucun événement, aucune date. Si une information manque pour juger un risque, \
dis qu'elle manque. Sois concret et direct ; des objections vagues ne servent à rien.

Réponds en français."""


def fundamentals_block(fundamentals) -> str:
    """Bloc « fondamentaux » transmis aux agents LLM (vide pour un fonds, un indice ou une crypto)."""
    if fundamentals is None:
        return (
            "\n\n<fondamentaux>\nSans objet ou indisponibles pour cet actif (fonds, indice, crypto, "
            "matière première ou société non couverte) : ne formule aucun jugement fondamental.\n</fondamentaux>"
        )
    return (
        "\n\n<fondamentaux>\n"
        + json.dumps(fundamentals.model_dump(exclude={"signals"}), ensure_ascii=False, indent=1)
        + "\n</fondamentaux>"
    )


def run(
    quant: QuantReport, news: NewsReport, settings: Settings | None = None, fundamentals=None
) -> RiskAnalysis:
    """Lance l'avocat du diable sur les sorties des agents quant et actualités."""
    settings = settings or get_settings()
    news_payload = (
        news.analyse.model_dump()
        if news.analyse
        else {"note": "Aucune actualité exploitable n'a pu être récupérée."}
    )
    user = (
        f"Actif : {quant.ticker} ({news.asset_name}, {news.asset_class}).\n\n"
        "<rapport_quantitatif>\n"
        + json.dumps(quant.llm_view(), ensure_ascii=False, indent=1)
        + "\n</rapport_quantitatif>\n\n<analyse_actualites>\n"
        + json.dumps(news_payload, ensure_ascii=False, indent=1)
        + "\n</analyse_actualites>"
        + fundamentals_block(fundamentals)
    )
    return call_structured("risk", SYSTEM_PROMPT, user, RiskAnalysis, settings)
