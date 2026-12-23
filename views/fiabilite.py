"""Page « Fiabilité du moteur » : ce qui a été validé, et ce que les prévisions réelles donnent depuis."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

import forecast_journal
import forecasting
import ui
from config import get_settings

settings = get_settings()
ui.page_header(
    "Fiabilité du moteur",
    "Une prévision n'a de valeur que si on vérifie ensuite qu'elle était juste. Cette page montre ce que la "
    "validation a mesuré, puis ce que donnent les fourchettes réellement émises, une fois leur échéance passée.",
    eyebrow="Piloter",
)

RESULTS = Path(__file__).resolve().parent.parent / "research" / "results" / "moteur.json"
try:
    lab = json.loads(RESULTS.read_text(encoding="utf-8"))
except (OSError, ValueError):
    lab = {}

tab_live, tab_lab, tab_models = st.tabs(["Prévisions réelles", "Validation avant mise en service", "Modèles"])

# --------------------------------------------------------------------------- #
# Journal : ce qui s'est réellement passé
# --------------------------------------------------------------------------- #
with tab_live:
    lines = forecast_journal.calibration(settings.db_path)
    judged = [c for c in lines if c["n"]]
    drift = forecast_journal.drift_messages(settings.db_path)
    for message in drift:
        st.error(message)
    if not lines:
        st.info(
            "Aucune fourchette enregistrée pour l'instant. Le travail du soir en enregistre pour chaque actif suivi "
            "(`python main.py --journal` pour le faire à la main)."
        )
    else:
        waiting = sum(c["waiting"] for c in lines)
        ui.kpi_row([
            {"label": "Fourchettes jugées", "value": str(sum(c["n"] for c in lines)), "hint": "échéance passée"},
            {"label": "En attente d'échéance", "value": str(waiting), "hint": "jugées automatiquement le moment venu"},
            {"label": "Alertes de dérive", "value": str(len(drift)), "tone": "serious" if drift else "good",
             "hint": "écart durable aux 80 % annoncés"},
        ])
        st.dataframe(
            pd.DataFrame([{
                "Horizon": c["horizon"], "Jugées": c["n"], "En attente": c["waiting"],
                "Dans la fourchette (%)": c["coverage_pct"], "Sous la borne basse (%)": c["below_pct"],
                "Au-dessus (%)": c["above_pct"], "Prévisions indépendantes": c["n_independent"], "Verdict": c["verdict"],
            } for c in lines]),
            hide_index=True, width="stretch",
        )
        st.caption(
            "Attendu : 80 % dans la fourchette, environ 10 % de chaque côté. Des prévisions quotidiennes à trois mois se "
            "recouvrent presque entièrement : le verdict ne compte que des prévisions espacées d'au moins un horizon, et "
            f"reste « trop tôt » en dessous de {forecast_journal.MIN_INDEPENDENT}."
        )
        if not judged:
            st.info("Les premières échéances (une semaine) arrivent quelques jours après le premier enregistrement.")

# --------------------------------------------------------------------------- #
# Laboratoire : ce qui a justifié la mise en service
# --------------------------------------------------------------------------- #
with tab_lab:
    if not lab.get("fourchettes"):
        st.info("Résultats du laboratoire absents : lancez `python -m research.engine_lab`.")
    else:
        universe = lab.get("univers", {})
        st.caption(
            f"{universe.get('actifs', '?')} actifs, tests hors échantillon depuis {universe.get('premier_test', '?')} : "
            "à chaque date, la méthode ne voyait que le passé. Détail complet dans research/RAPPORT_MOTEUR.md."
        )
        short, long = "Idem, bornes par régime de volatilité", "Passé de l'actif + référence, retour vers la volatilité habituelle"
        rows = []
        for label, days in forecasting.HORIZONS.items():
            method = short if days < forecasting.CHAMPION["long_from_days"] else long
            r = next((x for x in lab["fourchettes"]["global"] if x["horizon"] == label and x["méthode"] == method), None)
            if r:
                rows.append({"Horizon": label, "Prévisions testées": r["n"], "Dans la fourchette (%)": r["couverture_pct"],
                             "Sous la borne basse (%)": r["sous_la_borne_basse_pct"], "Au-dessus (%)": r["au_dessus_pct"],
                             "Largeur moyenne (%)": r["largeur_moyenne_pct"]})
        ui.section("Fourchettes de cours à 80 %")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(
            "L'objectif était 78 à 82 % : il est approché, pas atteint partout. Le manque vient du haut de la fourchette ; "
            "la borne basse, celle qui compte pour le risque, se comporte comme annoncé."
        )
        if lab.get("var"):
            ui.section("Perte dépassée 1 jour sur 20 (portefeuille)")
            st.dataframe(
                pd.DataFrame([{"Portefeuille testé": r["portefeuille"], "Méthode": r["méthode"],
                               "Jours dépassés (%)": r["dépassements_pct"],
                               "Dépassement le lendemain d'un dépassement (%)": r["dépassement_après_dépassement_pct"]}
                              for r in lab["var"]]),
                hide_index=True, width="stretch",
            )
            st.caption("Attendu : 5 %. La mesure ajustée à la volatilité du moment est celle de l'onglet « Risque » du portefeuille.")
        if lab.get("sens"):
            ui.section("Sens du cours : pourquoi l'outil ne le prévoit pas")
            rows = [{"Question": key, "Modèle": r["modèle"], "Gain face au taux de base (%)": r["gain_vs_étalon_pct"],
                     "t": r["t"], "Significatif": "oui" if r["significatif"] else "non"}
                    for key, block in lab["sens"].items() for r in block if "étalon" not in r["modèle"]]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption(
                "Sur la question principale (le cours sera-t-il plus haut), aucun modèle ne bat le taux de base. "
                "La ligne « exploratoire » est une piste à confirmer, pas un résultat utilisé."
            )

# --------------------------------------------------------------------------- #
# Modèles en service et en observation
# --------------------------------------------------------------------------- #
with tab_models:
    rule_names = {"actif": "passé de l'actif seul", "reference": "passé de l'actif + référence multi-actifs",
                  "regime": "idem, par régime de volatilité"}
    vol_names = {"ewma": "volatilité du moment", "retour": "retour vers la volatilité habituelle"}

    def describe(spec: dict, role: str) -> dict:
        rule = rule_names[spec["rule"]]
        if "long_rule" in spec:
            rule += f" ; au-delà de {spec['long_from_days']} jours : {rule_names[spec['long_rule']]}"
        return {"Modèle": spec["name"], "Rôle": role, "Volatilité": vol_names[spec["vol"]], "Bornes": rule}

    st.dataframe(
        pd.DataFrame([describe(forecasting.CHAMPION, "champion (affiché)")]
                     + [describe(s, "challenger (observé, non affiché)") for s in forecasting.CHALLENGERS]),
        hide_index=True, width="stretch",
    )
    st.caption(
        "Les challengers sont enregistrés chaque soir à côté du champion, sans être affichés. Remplacer le champion "
        "est une décision à prendre au vu de cette page : rien ne le fait automatiquement."
    )
    challengers = forecast_journal.calibration(settings.db_path, role="challenger")
    if any(c["n"] for c in challengers):
        st.dataframe(
            pd.DataFrame([{"Modèle": c["model"], "Horizon": c["horizon"], "Jugées": c["n"],
                           "Dans la fourchette (%)": c["coverage_pct"], "Verdict": c["verdict"]} for c in challengers if c["n"]]),
            hide_index=True, width="stretch",
        )
