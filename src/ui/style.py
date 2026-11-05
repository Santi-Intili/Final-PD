"""Estilos y formatos compartidos por las páginas del panel."""

from __future__ import annotations

import streamlit as st

METRIC_CARD_STYLE = """
<style>
[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e6e5e0;
    border-radius: 12px;
    padding: 16px 20px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.10);
}
</style>
"""


def apply_card_style() -> None:
    st.markdown(METRIC_CARD_STYLE, unsafe_allow_html=True)


def format_count(value: float) -> str:
    return f"{value:,.0f}".replace(",", ".")


def format_percent(value: float) -> str:
    return f"{value * 100:.1f} %".replace(".", ",")


def format_views(value: float) -> str:
    """Abrevia en millones, escrito completo para evitar ambigüedades como "mil M"."""
    return f"{format_count(value / 1e6)} millones" if value >= 1e6 else format_count(value)
