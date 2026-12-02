"""Variables del clasificador: solo información disponible antes de publicar (ARCHITECTURE §6.2).

La misma función prepara los videos del entrenamiento y el formulario del simulador, de modo
que ambos reciben exactamente el mismo tratamiento.
"""

from __future__ import annotations

import polars as pl

from src.features.text import model_text

# Métricas del propio video o derivadas de ellas: definen la etiqueta y no existen antes de
# publicar. Si alguna llega al modelo, hay fuga de información.
FORBIDDEN = frozenset(
    {
        "play_count",
        "digg_count",
        "comment_count",
        "share_count",
        "collect_count",
        "er",
        "vs",
        "eng",
        "log_views",
        "mu",
        "stats_time",
        "measured_at",
        "age_days",
        "vq_score",
        "viral",
    }
)

TEXT = "texto"
NUMERIC = (
    "log_duracion",
    "n_caracteres",
    "n_palabras",
    "n_hashtags",
    "n_menciones",
    "n_emojis",
    "n_preguntas",
    "musica_original",
    "verificado",
)
CATEGORICAL = ("rubro", "idioma", "hora", "dia")
HISTORY = ("hist_log_views", "hist_er", "hist_videos")
TARGET = "viral"

EMOJI_PATTERN = r"\p{Extended_Pictographic}"
MAX_DURATION_SECONDS = 600


def feature_columns(history: bool = False) -> list[str]:
    """Columnas que recibe el modelo, en orden. El historial del creador es opcional."""
    return [TEXT, *NUMERIC, *CATEGORICAL, *(HISTORY if history else ())]


def assert_no_leakage(columns: list[str]) -> None:
    """Falla si alguna columna prohibida llega al modelo."""
    if leaked := sorted(FORBIDDEN.intersection(columns)):
        raise ValueError(f"Fuga de información: el modelo no puede recibir {leaked}")


def with_content_features(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Agrega texto, forma del texto, formato y calendario (hora y día en UTC).

    Requiere `desc`, `hashtags`, `duration`, `music_original`, `user_verified` y `created_at`.
    """
    desc = pl.col("desc").fill_null("")
    return lf.with_columns(
        model_text().alias(TEXT),
        pl.col("duration").fill_null(0).clip(0, MAX_DURATION_SECONDS).log1p().alias("log_duracion"),
        desc.str.len_chars().alias("n_caracteres"),
        desc.str.count_matches(r"\S+").alias("n_palabras"),
        pl.col("hashtags").fill_null([]).list.len().alias("n_hashtags"),
        desc.str.count_matches(r"@\S+").alias("n_menciones"),
        desc.str.count_matches(EMOJI_PATTERN).alias("n_emojis"),
        desc.str.count_matches(r"[?¿]").alias("n_preguntas"),
        (pl.col("music_original") == "t").cast(pl.Int8).alias("musica_original"),
        (pl.col("user_verified") == "t").cast(pl.Int8).alias("verificado"),
        pl.col("created_at").dt.hour().cast(pl.Int8).alias("hora"),
        pl.col("created_at").dt.weekday().cast(pl.Int8).alias("dia"),
    )


def model_frame(lf: pl.LazyFrame, history: bool = False, keep: tuple[str, ...] = ()) -> pl.LazyFrame:
    """Selecciona solo las variables del modelo, más las columnas auxiliares de `keep`.

    Las auxiliares (etiqueta, partición, creador) se separan antes de entrenar.
    """
    columns = feature_columns(history)
    assert_no_leakage(columns)
    return lf.select(*columns, *(name for name in keep if name not in columns))
