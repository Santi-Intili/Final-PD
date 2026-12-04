"""Lecturas cacheadas y filtros globales. La interfaz solo consume tablas chicas y artefactos.

Nunca se lee `videos.parquet`: todo sale de las tablas agregadas de `data/processed` y de
`artifacts/`. Las funciones cacheadas reciben la ruta como argumento, de modo que la caché
distingue entre instalaciones (y entre las pruebas, que usan carpetas temporales).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import joblib
import polars as pl
import streamlit as st

from src.config import REPO_ROOT, load_config

ALL = "todos"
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
    ALL: "Todos los rubros",
}
LANGUAGE_LABELS = {ALL: "Todos", "es": "Español", "en": "Inglés", "otro": "Otro o sin texto"}
MIN_VIDEOS_PER_MONTH = 500

COMMANDS = {
    "features": "uv run python -m src.pipeline.run --stage features",
    "topics": "uv run python -m src.pipeline.run --stage topics",
    "train": "uv run python -m src.pipeline.run --stage train\n"
    "uv run python -m src.pipeline.run --stage evaluate",
    "evaluate": "uv run python -m src.pipeline.run --stage evaluate",
}


def rubro_label(rubro: str) -> str:
    return RUBRO_LABELS.get(rubro, rubro.capitalize())


# Rutas


def processed_dir() -> Path:
    return load_config().processed


def trends_dir() -> Path:
    return load_config().artifacts / "trends"


def models_dir() -> Path:
    return load_config().artifacts / "models"


def tables_ready() -> bool:
    return all((processed_dir() / f"{name}.parquet").is_file() for name in TABLES)


def trends_ready() -> bool:
    return all(
        (trends_dir() / name).is_file()
        for name in ("topicos.parquet", "tendencias_semanales.parquet", "metrics_topics.json")
    )


def model_ready() -> bool:
    return all(
        (models_dir() / name).is_file()
        for name in ("modelo_final.joblib", "metadata.json", "metrics_model.json")
    )


# Lecturas cacheadas


@st.cache_data(show_spinner=False)
def _read_parquet(path: str) -> pl.DataFrame:
    return pl.read_parquet(path)


@st.cache_data(show_spinner=False)
def _read_json(path: str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def table(name: str) -> pl.DataFrame:
    """Tabla agregada de `data/processed`, con la etiqueta legible del rubro."""
    frame = _read_parquet(str(processed_dir() / f"{name}.parquet"))
    if "rubro" in frame.columns:
        frame = frame.with_columns(
            pl.col("rubro").replace_strict(RUBRO_LABELS, default=pl.col("rubro")).alias("rubro_label")
        )
    return frame


def trend_table(name: str) -> pl.DataFrame:
    return _read_parquet(str(trends_dir() / f"{name}.parquet"))


def trend_metrics() -> dict:
    return _read_json(str(trends_dir() / "metrics_topics.json"))


def model_table(name: str) -> pl.DataFrame:
    return _read_parquet(str(models_dir() / f"{name}.parquet"))


def model_json(name: str) -> dict:
    return _read_json(str(models_dir() / f"{name}.json"))


def model_table_exists(name: str) -> bool:
    return (models_dir() / f"{name}.parquet").is_file()


def report(name: str) -> dict | None:
    path = REPO_ROOT / "reports" / f"{name}.json"
    return _read_json(str(path)) if path.is_file() else None


@st.cache_resource(show_spinner="Cargando el modelo…")
def _load_model(path: str) -> Any:
    return joblib.load(path)


def final_model() -> Any:
    return _load_model(str(models_dir() / "modelo_final.joblib"))


# Filtros globales: viven en la barra lateral y se guardan en `st.session_state`.

RUBRO_KEY, LANGUAGE_KEY, PERIOD_KEY = "filtro_rubro", "filtro_idioma", "filtro_periodo"


@dataclass(frozen=True)
class Filters:
    rubro: str
    idioma: str
    start: date
    end: date

    @property
    def rubro_label(self) -> str:
        return rubro_label(self.rubro)

    @property
    def all_rubros(self) -> bool:
        return self.rubro == ALL


def available_months() -> list[date]:
    """Meses con suficientes videos para que las medianas sean estables."""
    if not tables_ready():
        return []
    monthly = table("agg_rubro_mes")
    months = (
        monthly.filter(
            (pl.col("rubro") == ALL)
            & (pl.col("idioma") == ALL)
            & (pl.col("videos") >= MIN_VIDEOS_PER_MONTH)
        )
        .sort("month")["month"]
        .to_list()
    )
    return [m.date() if isinstance(m, datetime) else m for m in months]


# Estado propio de las páginas que depende de los filtros; se borra al restablecerlos y cada
# página lo vuelve a asignar antes de dibujar su widget.
PAGE_KEYS = ("tend_rubro", "tend_semana")


def _defaults(months: list[date]) -> dict[str, Any]:
    values: dict[str, Any] = {RUBRO_KEY: ALL, LANGUAGE_KEY: ALL}
    if months:
        values[PERIOD_KEY] = (months[0], months[-1])
    return values


def reset_filters() -> None:
    """Asigna los valores por defecto. Borrar las claves no alcanza: el navegador conserva el valor
    que muestra cada widget y lo vuelve a enviar en la siguiente ejecución."""
    st.session_state.update(_defaults(available_months()))
    for key in PAGE_KEYS:
        st.session_state.pop(key, None)


def sidebar_filters() -> Filters:
    """Dibuja los filtros globales. Al cambiar de página conservan su valor.

    Los valores iniciales se cargan en `st.session_state` y no como argumentos de los widgets, para
    que el botón "Restablecer filtros" y las páginas puedan cambiarlos.
    """
    months = available_months()
    for key, value in _defaults(months).items():
        st.session_state.setdefault(key, value)
    sidebar = st.sidebar
    sidebar.markdown("### Filtros")
    rubros = [ALL, *sorted(k for k in RUBRO_LABELS if k != ALL)]
    rubro = sidebar.selectbox(
        "Rubro", rubros, format_func=rubro_label, key=RUBRO_KEY,
        help="Tema del video, deducido de sus hashtags.",
    )
    if months:
        start, end = st.session_state[PERIOD_KEY]
        if start not in months or end not in months:
            st.session_state[PERIOD_KEY] = (months[0], months[-1])
        # `value` define que es un rango; el valor efectivo es el de `st.session_state`.
        start, end = sidebar.select_slider(
            "Período de publicación",
            options=months,
            value=(months[0], months[-1]),
            format_func=lambda m: f"{m.month:02d}/{m.year}",
            key=PERIOD_KEY,
        )
    else:
        start = end = date.today()
    idioma = sidebar.segmented_control(
        "Idioma", list(LANGUAGE_LABELS), format_func=LANGUAGE_LABELS.get, key=LANGUAGE_KEY,
        help="Detectado a partir de la descripción y los hashtags.",
    ) or ALL
    sidebar.button(
        "Restablecer filtros", icon=":material/restart_alt:", on_click=reset_filters,
        width="stretch",
    )
    return Filters(rubro=rubro, idioma=idioma, start=start, end=end)


def current_filters() -> Filters:
    """Lee los filtros desde `st.session_state` (los dibuja `app.py` en cada página)."""
    months = available_months()
    start, end = st.session_state.get(PERIOD_KEY) or (
        (months[0], months[-1]) if months else (date.today(), date.today())
    )
    return Filters(
        rubro=st.session_state.get(RUBRO_KEY) or ALL,
        idioma=st.session_state.get(LANGUAGE_KEY) or ALL,
        start=start,
        end=end,
    )
