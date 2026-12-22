"""Petits utilitaires partagés par les pages Streamlit."""

from __future__ import annotations

import streamlit as st


def theme() -> str:
    """Thème clair ou sombre de Streamlit, pour choisir les couleurs des graphiques."""
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def show(fig) -> None:
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def money(value: float | None, currency: str = "") -> str:
    """Montant avec espaces pour les milliers : « 12 345 EUR »."""
    if value is None:
        return "—"
    return f"{value:,.0f}".replace(",", " ") + (f" {currency}" if currency else "")


def signed_money(value: float, currency: str = "") -> str:
    return f"{value:+,.0f}".replace(",", " ") + (f" {currency}" if currency else "")
