"""Lecturas cacheadas. La interfaz solo consume tablas ya agregadas por el pipeline."""

from __future__ import annotations

import json

import polars as pl
import streamlit as st

from src.config import REPO_ROOT, load_config

TABLES = ("agg_rubro", "agg_rubro_mes", "agg_hashtags", "agg_horarios")

RUBRO_LABELS = {
    "belleza": "Belleza",
    "deportes": "Deportes",
    "educacion": "Educación",
    "finanzas": "Finanzas",
    "fitness": "Fitness",
    "gastronomia": "Gastronomía",
    "humor": "Humor",
    "moda": "Moda",
    "musica": "Música",
    "tecnologia": "Tecnología",
    "viajes": "Viajes",
    "videojuegos": "Videojuegos",
}


def tables_ready() -> bool:
    processed = load_config().processed
    return all((processed / f"{name}.parquet").is_file() for name in TABLES)


@st.cache_data(show_spinner=False)
def load_table(name: str) -> pl.DataFrame:
    frame = pl.read_parquet(load_config().processed / f"{name}.parquet")
    if "rubro" not in frame.columns:
        return frame
    # Transitorio: estas páginas todavía no filtran por idioma; usan los totales por rubro.
    return frame.filter((pl.col("idioma") == "todos") & (pl.col("rubro") != "todos")).with_columns(
        pl.col("rubro").replace_strict(RUBRO_LABELS).alias("rubro_label")
    )


@st.cache_data(show_spinner=False)
def load_report(name: str) -> dict:
    return json.loads((REPO_ROOT / "reports" / f"{name}.json").read_text(encoding="utf-8"))


def require_tables() -> None:
    """Detiene la página con instrucciones claras si el pipeline todavía no corrió."""
    if not tables_ready():
        st.warning("Todavía no hay datos procesados.")
        st.code("python -m src.pipeline.run --stage all", language="bash")
        st.stop()
