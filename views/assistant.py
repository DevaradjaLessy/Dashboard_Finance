"""Page Assistant : questions libres, réponses appuyées sur les données de l'outil."""

from __future__ import annotations

import streamlit as st

import assistant
from agents.llm_client import LLMError
from config import get_settings
from ui import page_header

settings = get_settings()

page_header(
    "Assistant",
    "Posez une question : l'assistant va chercher les chiffres dans l'outil (cours, comptes, portefeuille, "
    "actualités) avant de répondre.",
    "Décider",
)
st.caption(
    f"Modèle : `{settings.model_for('assistant')}`. Chaque question coûte un ou plusieurs appels au modèle. "
    "Si elle porte sur votre portefeuille, son contenu est transmis au modèle."
)

LABELS = {
    "analyser_actif": "analyse d'un actif", "comparer_actifs": "comparaison d'actifs",
    "consulter_portefeuille": "portefeuille", "simuler_choc_de_marche": "choc de marché",
    "lire_actualites": "actualités", "projeter_epargne": "projection d'épargne",
}
EXAMPLES = [
    "Compare NVDA et AMD.", "Mon portefeuille est-il trop concentré ?",
    "Que se passe-t-il si le marché baisse de 20 % ?", "Analyse MC.PA avant que j'investisse.",
]

history: list[dict] = st.session_state.setdefault("assistant_history", [])
if not history:
    st.markdown("Exemples : " + " · ".join(f"_{example}_" for example in EXAMPLES))

for exchange in history:
    with st.chat_message("user"):
        st.write(exchange["question"])
    with st.chat_message("assistant"):
        st.markdown(exchange["answer"])
        if exchange["tools"]:
            st.caption("Données consultées : " + ", ".join(LABELS.get(t, t) for t in exchange["tools"]) + ".")

question = st.chat_input("Votre question")
if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Recherche des données et rédaction…"):
                result = assistant.ask(
                    question, [(e["question"], e["answer"]) for e in history], settings
                )
            answer = result["answer"]
            st.markdown(answer)  # Streamlit n'interprète pas le HTML : un texte de modèle ne peut rien injecter
            if result["tools"]:
                st.caption("Données consultées : " + ", ".join(LABELS.get(t, t) for t in result["tools"]) + ".")
            else:
                st.caption("Aucune donnée de l'outil consultée : réponse générale, sans chiffre vérifié.")
            history.append({"question": question, "answer": answer, "tools": result["tools"]})
        except LLMError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Assistant interrompu par une erreur inattendue ({type(exc).__name__}) : {exc}")

if history and st.button("Effacer la conversation"):
    st.session_state["assistant_history"] = []
    st.rerun()
