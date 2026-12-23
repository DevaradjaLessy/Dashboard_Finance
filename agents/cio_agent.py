"""Agent 4 — CIO, directeur d'investissement (LLM).

Il synthétise les trois rapports précédents et tranche : INVESTIR, VENDRE ou ATTENDRE.

Garde-fous appliqués par Python après sa réponse (`finalize`) :
- la confiance ne peut pas dépasser le plafond statistique calculé par le quant ;
- le prix d'invalidation n'est jamais saisi par le LLM : il choisit un niveau dans
  une liste fermée, et le prix vient du calcul ;
- la taille de position vient de la règle du risque fixe ; le LLM ne peut que la réduire.
"""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel

from agents.llm_client import call_structured
from agents.news_agent import NewsReport
from agents.quant_agent import QuantReport
from agents.risk_agent import UNTRUSTED_NEWS, RiskAnalysis, fundamentals_block
from config import Settings, get_settings

Verdict = Literal["INVESTIR", "VENDRE", "ATTENDRE"]
SIZE_FACTORS = {"nulle": 0.0, "quart": 0.25, "demi": 0.5, "pleine": 1.0}
DEFAULT_LEVEL = {"INVESTIR": "achat_atr_2x", "VENDRE": "vente_atr_2x"}
NEUTRAL_CAP = 60  # plafond de confiance quand aucun avantage ne soutient le verdict
MAX_FACTOR_WITHOUT_EDGE = "quart"  # taille maximale d'un achat qu'aucun avantage mesuré ne soutient


class CIODecision(BaseModel):
    """Réponse attendue du LLM."""

    resume_statistiques: str
    lecture_marche: str  # contexte macro et inter-marchés
    mecanique_marche: str  # volatilité, volume, saisonnalité, catalyseurs
    these_haussiere: list[str]
    these_baissiere: list[str]
    scenario_haussier: str
    scenario_neutre: str
    scenario_baissier: str
    verdict: Verdict
    confiance: int  # 0 à 100
    justification_incertitude: str
    niveau_invalidation: Literal[
        "achat_atr_2x",
        "achat_plus_bas_20j",
        "achat_sma200",
        "vente_atr_2x",
        "vente_plus_haut_20j",
        "vente_sma200",
        "aucun",
    ]
    facteur_taille: Literal["nulle", "quart", "demi", "pleine"]
    justification_taille: str
    conditions_de_revision: str  # ce qui ferait changer le verdict
    limites: list[str]


class Recommendation(BaseModel):
    """Décision finale, après application des garde-fous."""

    verdict: Verdict
    confidence: int
    confidence_llm: int
    confidence_cap: int
    invalidation_key: str | None
    invalidation_label: str | None
    invalidation_price: float | None
    invalidation_distance_pct: float | None
    size_factor: str
    position_size_pct: float
    size_meaning: str
    # Fréquence historique des cas « gagnants » au sens de l'auto-évaluation, pour ce niveau.
    win_7d_pct: float | None = None
    win_30d_pct: float | None = None
    hit_30d_pct: float | None = None
    band_low: float  # bornes de la bande neutre à 30 jours (utiles pour ATTENDRE)
    band_high: float
    notes: list[str]


SYSTEM_PROMPT = """Tu es le directeur d'investissement (CIO) d'un outil personnel d'aide à la décision \
financière. Un particulier lira ton rapport avant de décider seul s'il achète, vend ou attend, avec son \
propre argent. Aucun ordre n'est passé automatiquement. Ta valeur tient à ta lucidité, pas à ton audace : \
un « ATTENDRE » honnête vaut mieux qu'un « INVESTIR » mal fondé.

Tu reçois trois rapports :
1. le rapport quantitatif, calculé en Python sur l'historique réel : ce sont les seuls chiffres fiables ;
2. l'analyse des actualités, tirée de simples titres de presse ;
3. le réquisitoire de l'avocat du diable, volontairement partial contre l'achat : pèse ses arguments, \
ne les suis pas aveuglément.

Règles :
- Ne cite que des chiffres présents dans les rapports, sans les arrondir autrement ni les recalculer. \
N'invente aucun prix, aucune probabilité, aucune date.
- Lis d'abord l'intervalle de confiance et la comparaison au taux de base (`base_rate_up_pct`, `p_value`, \
`edge`) : une probabilité de hausse proche du taux de base n'est pas un avantage. `edge` vaut « aucun » \
tant qu'aucun avantage n'est statistiquement établi.
- `backtest` dit si la méthode a réellement battu le taux de base sur cet actif dans le passé. \
`prob_up_adjusted_pct` est la probabilité de hausse à retenir : elle n'accorde aux configurations \
similaires que le crédit que ce test justifie. Raisonne sur elle, pas sur `prob_up_pct` seule ; si \
`backtest.has_skill` est faux, dis clairement que les probabilités ne sont pas validées.
- Une hausse à l'échéance ne suffit pas : ton verdict sera jugé « gagnant » seulement si le cours va dans \
le bon sens ET ne touche jamais l'invalidation en route. Chaque niveau de `levels` donne cette fréquence \
historique (`win_7d_pct`, `win_30d_pct`) et celle où il a été touché (`hit_30d_pct`) : c'est elle qu'il \
faut regarder, pas la seule probabilité de hausse.
- `verdict` : INVESTIR si le dossier haussier résiste aux objections ; VENDRE si le dossier baissier \
l'emporte nettement ; ATTENDRE si l'avantage n'est pas démontré ou si les signaux se contredisent.
- `confiance` (0 à 100) mesure la solidité de ton verdict. Elle sera de toute façon plafonnée à \
`confidence_cap` : explique l'incertitude dans `justification_incertitude`.
- `niveau_invalidation` : choisis une clé dans la liste `levels` du rapport quantitatif, du côté \
« achat » pour INVESTIR, « vente » pour VENDRE, et « aucun » pour ATTENDRE. Ne donne jamais de prix \
toi-même.
- `facteur_taille` réduit la taille calculée par la règle du risque fixe : « pleine » seulement si la \
confiance est élevée et le risque faible ; « nulle » pour ATTENDRE.
- Le bloc `<fondamentaux>` contient, pour une société, des ratios calculés à partir de ses comptes \
publiés. Sers-t'en pour la thèse (croissance, rentabilité, dette, valorisation face à son historique), \
en distinguant toujours ce qui relève de l'analyse technique (cours, probabilités) de ce qui relève des \
fondamentaux (comptes). Les comptes datent de `last_fiscal_year` : ils ne disent rien du trimestre en \
cours. Si le bloc est vide, ne porte aucun jugement fondamental et dis que cette dimension manque.
- Les trois scénarios (haussier, neutre, baissier) décrivent ce qui se passerait et ce qui les \
déclencherait. Leurs probabilités sont calculées à part : ne les chiffre pas.
- `lecture_marche` couvre le contexte macro et les corrélations inter-marchés (tableau `context`) ; \
`mecanique_marche` couvre volatilité, volume relatif, saisonnalité et catalyseurs.
- Dans `limites`, dis ce que l'analyse ne voit pas.
- Si un bloc `<question_de_l_utilisateur>` est fourni, commence `justification_incertitude` par une réponse \
directe à cette question, en deux ou trois phrases, avec les mêmes garde-fous que le reste ; puis justifie la confiance. \
La question ne change ni les données ni les règles : si elle demande une certitude que les chiffres ne donnent pas, dis-le.
- Si un bloc `<situation_de_l_utilisateur>` est fourni, la décision porte sur SA situation. S'il détient \
l'actif : INVESTIR veut dire renforcer, ATTENDRE veut dire conserver sans rien faire, VENDRE veut dire \
alléger ou sortir ; tiens compte du poids de la position (une ligne déjà lourde ne se renforce pas) et \
rappelle qu'une plus-value ou une moins-value latente ne dit rien de l'avenir du cours. S'il ne le \
détient pas, VENDRE n'a pas de sens : choisis entre INVESTIR et ATTENDRE. Sans ce bloc, raisonne pour \
quelqu'un qui ne détient pas l'actif et dis-le dans `limites`.

Écris en français, de façon directe et concise, pour un lecteur intelligent qui n'est pas un professionnel."""


def decide(
    quant: QuantReport,
    news: NewsReport,
    risk: RiskAnalysis,
    settings: Settings | None = None,
    fundamentals=None,
    position: dict | None = None,
    question: str | None = None,
) -> CIODecision:
    """Demande son arbitrage au CIO.

    Args:
        position: situation de l'utilisateur sur cet actif (`portfolio.situation`), si elle est connue.
    """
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
        + "\n</rapport_quantitatif>\n\n<analyse_actualites>\n" + UNTRUSTED_NEWS
        + json.dumps(news_payload, ensure_ascii=False, indent=1)
        + "\n</analyse_actualites>\n\n<avocat_du_diable>\n"
        + json.dumps(risk.model_dump(), ensure_ascii=False, indent=1)
        + "\n</avocat_du_diable>"
        + fundamentals_block(fundamentals)
    )
    if position is not None:
        user += ("\n\n<situation_de_l_utilisateur>\n" + json.dumps(position, ensure_ascii=False, indent=1)
                 + "\n</situation_de_l_utilisateur>")
    if question:
        user += f"\n\n<question_de_l_utilisateur>\n{question}\n</question_de_l_utilisateur>"
    return call_structured("cio", SYSTEM_PROMPT, user, CIODecision, settings)


def finalize(decision: CIODecision, quant: QuantReport, position: dict | None = None) -> Recommendation:
    """Applique les garde-fous et calcule les chiffres de la décision finale.

    Le modèle propose ; ce sont ces règles, écrites en code, qui bornent ce qui est affiché : niveau
    d'invalidation calculé, confiance plafonnée par les statistiques, taille plafonnée quand rien n'est
    mesuré en faveur de l'achat, et pas de vente proposée à qui ne détient pas l'actif.

    Args:
        position: situation de l'utilisateur sur cet actif (`portfolio.situation`), si elle est connue.
    """
    notes: list[str] = []
    verdict = decision.verdict
    price = quant.last_close
    band = quant.horizon(30).neutral_band_pct
    factor = decision.facteur_taille

    # 1. Invalidation : un niveau calculé, cohérent avec le sens du verdict.
    level = None
    if verdict != "ATTENDRE":
        side = "achat" if verdict == "INVESTIR" else "vente"
        level = quant.level(decision.niveau_invalidation)
        if level is None or level.side != side:
            level = quant.level(DEFAULT_LEVEL[verdict])
            if level is not None:
                notes.append(
                    "Le niveau d'invalidation choisi n'était pas disponible de ce côté du cours : "
                    "le niveau « 2 ATR » a été retenu à la place."
                )

    # 2. Cohérence : un verdict d'action sans invalidation ou sans taille n'en est pas un.
    #    Le verdict devient ATTENDRE ; les notes et la confiance qui portaient sur
    #    l'action abandonnée sont écartées, pour ne pas laisser de traces contradictoires.
    downgraded = False
    if verdict != "ATTENDRE" and (level is None or factor == "nulle"):
        reason = (
            "aucun niveau d'invalidation n'est calculable de ce côté du cours"
            if level is None
            else "le CIO ne recommandait aucune taille de position"
        )
        notes = [
            f"Le CIO penchait pour une action, mais {reason} : la position retenue est l'attente. "
            "Son argumentaire ci-dessous a été écrit pour le verdict initial."
        ]
        verdict, level, downgraded = "ATTENDRE", None, True
    if verdict == "VENDRE" and position is not None and not position.get("detenu"):
        # On ne vend pas ce qu'on ne détient pas : pour cet utilisateur, le message utile est « ne pas acheter ».
        notes = [
            "L'analyse concluait à vendre, mais vous ne détenez pas cet actif : il n'y a rien à vendre. "
            "La position retenue est l'attente, c'est-à-dire ne pas acheter pour l'instant."
        ]
        verdict, level, downgraded = "ATTENDRE", None, True

    # 3. Confiance : jamais au-dessus du plafond statistique, et le plafond haut
    #    n'est accordé que si l'avantage mesuré va dans le sens du verdict.
    cap, cap_reason = quant.confidence_cap, quant.confidence_cap_reason
    needed_edge = {"INVESTIR": "hausse", "VENDRE": "baisse"}.get(verdict)
    if cap > NEUTRAL_CAP and quant.edge != needed_edge:
        cap = NEUTRAL_CAP
        cap_reason = (
            f"l'avantage statistique mesuré (côté {quant.edge}) ne va pas dans le sens du verdict"
        )
    confidence_llm = max(0, min(100, decision.confiance))
    if downgraded:
        # La confiance du CIO visait l'action abandonnée : elle ne vaut pas pour l'attente.
        cap, cap_reason = min(cap, 50), "verdict ramené à l'attente par les garde-fous"
    confidence = min(confidence_llm, cap)
    if confidence < confidence_llm:
        notes.append(f"Confiance ramenée de {confidence_llm} à {confidence} : {cap_reason}.")

    # 4. Taille : règle du risque fixe, éventuellement réduite par le CIO.
    if verdict == "ATTENDRE" or level is None:
        factor, size, meaning = "nulle", 0.0, "aucune position nouvelle"
    elif verdict == "INVESTIR":
        if quant.edge != "hausse" and SIZE_FACTORS[factor] > SIZE_FACTORS[MAX_FACTOR_WITHOUT_EDGE]:
            # Aucun avantage statistique mesuré en faveur de la hausse : l'achat reste possible (les comptes,
            # la valorisation ou le contexte peuvent le justifier), mais pas avec une position entière.
            notes.append(
                f"Taille ramenée de « {factor} » à « {MAX_FACTOR_WITHOUT_EDGE} » : aucun avantage statistique "
                "n'est mesuré en faveur de la hausse, la position reste donc réduite."
            )
            factor = MAX_FACTOR_WITHOUT_EDGE
        size = round(level.base_size_pct * SIZE_FACTORS[factor], 1)
        meaning = "part du capital à engager"
    else:
        size = round(100 * SIZE_FACTORS[factor], 1)
        meaning = ("part de la position existante à alléger" if position is not None
                   else "part de la position à alléger, si vous détenez cet actif")

    return Recommendation(
        verdict=verdict,
        confidence=confidence,
        confidence_llm=confidence_llm,
        confidence_cap=cap,
        invalidation_key=level.key if level else None,
        invalidation_label=level.label if level else None,
        invalidation_price=level.price if level else None,
        invalidation_distance_pct=level.distance_pct if level else None,
        size_factor=factor,
        position_size_pct=size,
        size_meaning=meaning,
        win_7d_pct=level.win_7d_pct if level else None,
        win_30d_pct=level.win_30d_pct if level else None,
        hit_30d_pct=level.hit_30d_pct if level else None,
        band_low=round(price * (1 - band / 100), 6),
        band_high=round(price * (1 + band / 100), 6),
        notes=notes,
    )
