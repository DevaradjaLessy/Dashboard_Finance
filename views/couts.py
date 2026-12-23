"""Page « Clés et dépenses » : ce que chaque clé de modèle a consommé, et les alertes de dépense."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import charts
import ui
import usage_log
from config import get_settings
from ui import show, theme

settings = get_settings()
ui.page_header(
    "Clés et dépenses",
    "Chaque appel à un modèle est enregistré avec ses jetons et son coût. Vous voyez ici ce que l'outil consomme sur "
    "chacune de vos deux clés, et vous êtes alerté à chaque palier de dépense franchi.",
    eyebrow="Piloter",
)

account = usage_log.openrouter_account(settings.openrouter_key_for("cio"))
rate = usage_log.eur_per_usd()
status = usage_log.spend_status(settings.db_path, settings, rate, account)
summary = usage_log.summary(settings.db_path)
openrouter, anthropic = summary["providers"]["openrouter"], summary["providers"]["anthropic"]
symbol = "€" if status["currency"] == "EUR" else "$"


def usd(value: float | None) -> str:
    return "—" if value is None else f"{value:,.2f} $".replace(",", " ").replace(".", ",")


for message in status["messages"]:
    st.warning(message)

budget = f" · plafond {status['budget']:.0f} €" if status["budget"] > 0 else " · aucun plafond"
ui.kpi_row([
    {"label": "Dépense du mois (les deux clés)", "value": f"{status['amount']:.2f} {symbol}".replace(".", ","),
     "tone": "warning" if status["level"] > 0 else None,
     "hint": f"prochaine alerte à {status['next_level']:.0f} {symbol}{budget}"},
    {"label": "OpenRouter — solde du compte", "value": usd((account or {}).get("balance")),
     "tone": "serious" if isinstance((account or {}).get("balance"), (int, float)) and account["balance"] < usage_log.LOW_BALANCE_USD else None,
     "hint": "lu en direct chez OpenRouter" if account and "balance" in account else "clé absente ou solde illisible"},
    {"label": "OpenRouter — dépensé par l'outil", "value": usd(openrouter["days_30"]),
     "hint": f"30 jours · {openrouter['calls']} appel(s) · aujourd'hui {usd(openrouter['today'])}"},
    {"label": "Anthropic — dépensé par l'outil", "value": usd(anthropic["days_30"]),
     "hint": f"30 jours, estimation · {anthropic['calls']} appel(s) · aujourd'hui {usd(anthropic['today'])}"},
])
st.caption(
    "OpenRouter renvoie le coût exact de chaque appel et le solde du compte. L'API Anthropic ne donne ni l'un ni l'autre "
    "à une clé ordinaire : son coût est estimé (jetons × tarif public) et son solde se consulte dans la console Anthropic. "
    "Seuls les appels faits par cet outil sont comptés, pas vos autres usages des mêmes clés."
    + ("" if rate else " Taux de change indisponible : montants en dollars.")
)

if len(summary["daily"]) >= 2:  # une courbe demande au moins deux jours
    days = pd.DataFrame(summary["daily"]).set_index("date")
    days.index = pd.to_datetime(days.index)
    show(charts.lines_figure(
        days.rename(columns={"openrouter": "OpenRouter", "anthropic": "Anthropic (estimation)"}).cumsum(),
        "Dépense cumulée sur 30 jours", "dollars", theme(),
    ))

if summary["models"]:
    ui.section("Par modèle et par rôle")
    st.dataframe(
        pd.DataFrame([{"Service": m["provider"], "Modèle": m["model"], "Rôle": m["role"], "Appels": m["calls"],
                       "Jetons lus": m["tokens_in"], "Jetons écrits": m["tokens_out"], "Coût ($)": m["cost_usd"]}
                      for m in summary["models"]]),
        hide_index=True, width="stretch",
    )
    ui.section("Derniers appels")
    st.dataframe(
        pd.DataFrame([{"Date (UTC)": r["created_at"].replace("T", " ")[:19], "Service": r["provider"], "Modèle": r["model"],
                       "Rôle": r["role"], "Jetons lus": r["input_tokens"], "Jetons écrits": r["output_tokens"],
                       "Coût ($)": r["cost_usd"], "Estimé": "oui" if r["estimated"] else "non"} for r in summary["recent"]]),
        hide_index=True, width="stretch",
    )
else:
    st.info("Aucun appel de modèle enregistré pour l'instant : le suivi commence à la première analyse rédigée.")

with st.expander("Régler les alertes et les limites"):
    st.markdown(
        f"""
- **Palier d'alerte** (`SPEND_ALERT_STEP_EUR`, actuellement {settings.spend_alert_step_eur:.0f} €) : une alerte à chaque multiple franchi dans le mois.
- **Plafond mensuel** (`MONTHLY_BUDGET_EUR`, actuellement {"aucun" if settings.monthly_budget_eur <= 0 else f"{settings.monthly_budget_eur:.0f} €"}) : au-delà, les analyses rédigées automatiques s'arrêtent jusqu'au mois suivant.
- **Délai entre deux analyses d'un même actif** (`ANALYSIS_EVERY_DAYS`, actuellement {settings.analysis_every_days} jour(s)) : passer à 7 divise la dépense automatique par cinq environ.

Ces réglages se font dans le fichier `.env` en local, et dans *Settings → Secrets and variables → Actions → Variables* sur GitHub.
Un plafond côté fournisseur reste la protection la plus sûre : limite de crédit sur la clé OpenRouter, limite de dépense dans la console Anthropic.
"""
    )
