"""Tableau de bord interactif — point d'entrée.

Lancement :  streamlit run app.py

Chaque page vit dans le dossier `views/`. La fiche simple d'un actif est la page
d'accueil ; l'analyse détaillée (statistiques, rapport des agents) reste à un clic.
"""

from __future__ import annotations

import streamlit as st

import ui

st.set_page_config(page_title="Copilote d'investissement", page_icon="📈", layout="wide")
ui.apply_design()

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
        st.Page("views/fiabilite.py", title="Fiabilité du moteur", icon="🎯"),
        st.Page("views/couts.py", title="Clés et dépenses", icon="🔑"),
    ],
}
# Menu construit à la main (marque en haut, rubriques, page active mise en avant).
current = st.navigation(PAGES, position="hidden")
ui.sidebar_brand()
for section_name, pages in PAGES.items():
    st.sidebar.html(f'<div class="ci-nav-section">{section_name}</div>')
    for page in pages:
        if page.url_path == current.url_path:
            ui.sidebar_active_page(page.title, page.icon)
        else:
            st.sidebar.page_link(page, label=page.title, icon=page.icon)
st.sidebar.divider()
current.run()
