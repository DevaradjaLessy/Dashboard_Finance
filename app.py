"""Tableau de bord interactif — point d'entrée.

Lancement :  streamlit run app.py

Chaque page vit dans le dossier `views/`. La fiche simple d'un actif est la page
d'accueil ; l'analyse détaillée (statistiques, rapport des agents) reste à un clic.
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="Copilote d'investissement", page_icon="📈", layout="wide")

PAGES = {
    "Décider": [
        st.Page("views/opportunites.py", title="Opportunités et alertes", icon="🔎", default=True),
        st.Page("views/analyse.py", title="Analyse détaillée d'un actif", icon="📈"),
        st.Page("views/fondamentaux.py", title="Fondamentaux", icon="📊"),
        st.Page("views/assistant.py", title="Assistant", icon="💬"),
    ],
    "Piloter": [
        st.Page("views/portefeuille.py", title="Portefeuille", icon="💼"),
        st.Page("views/etf_simulateur.py", title="ETF et simulateur", icon="🧮"),
    ],
}
st.navigation(PAGES).run()
