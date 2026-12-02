"""Detección de idioma vectorizada: cuenta palabras frecuentes de cada idioma con expresiones.

No usa modelos externos ni recorre filas. Para cada video se cuentan, con una sola expresión
regular por idioma, las apariciones de palabras muy frecuentes y propias de ese idioma, sobre
`desc` más los hashtags. Gana el idioma con más coincidencias; si ninguno tiene coincidencias,
o hay empate, el video queda como "otro".

El resultado es una tabla aparte `id → idioma`, que luego se combina con los videos mediante un
`join` (ARCHITECTURE.md §3.6).
"""

from __future__ import annotations

import re

import polars as pl

SPANISH = "es"
ENGLISH = "en"
OTHER = "otro"
LANGUAGES = (SPANISH, ENGLISH, OTHER)

# Palabras frecuentes y propias de cada idioma. Se excluyen las que existen en ambos, como "no",
# "me" o "a", porque no ayudan a distinguirlos. Se suman algunas palabras de contenido típicas
# de TikTok, para que los textos cortos sin artículos también se puedan clasificar.
MARKERS: dict[str, tuple[str, ...]] = {
    SPANISH: (
        "de", "la", "que", "el", "en", "los", "las", "del", "se", "por", "un", "una", "con",
        "para", "es", "lo", "como", "más", "mas", "pero", "sus", "le", "ya", "este", "esta",
        "esto", "eso", "porque", "muy", "sin", "sobre", "también", "hay", "donde", "cuando",
        "mi", "mis", "yo", "tu", "te", "qué", "cómo", "y", "son", "fue", "ser", "hasta", "solo",
        "bien", "ahora", "hoy", "ella", "él", "nos", "todo", "todos", "nunca", "siempre",
        "gracias", "amor", "vida", "jaja", "jajaja", "jajajaja", "receta", "recetas", "fácil",
        "facil", "comida", "amigos", "parati", "paratii", "mejor", "aquí", "aqui", "así",
    ),
    ENGLISH: (
        "the", "and", "of", "to", "is", "it", "you", "that", "for", "my", "this", "with", "was",
        "on", "be", "are", "have", "i", "your", "what", "just", "so", "when", "all", "do", "not",
        "can", "get", "out", "if", "how", "we", "they", "at", "but", "from", "like", "about",
        "who", "will", "one", "its", "don't", "i'm", "it's", "he", "she", "her", "his", "our",
        "were", "been", "would", "there", "their", "love", "day", "time", "today", "new", "best",
        "good", "funny", "recipe", "recipes", "easy", "friends", "life", "why", "every",
    ),
}


def _pattern(words: tuple[str, ...]) -> str:
    return r"\b(?:" + "|".join(re.escape(word) for word in words) + r")\b"


def language_text(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Texto sobre el que se detecta el idioma: `desc` y los hashtags, en minúsculas."""
    return lf.with_columns(
        pl.concat_str(
            pl.col("desc").fill_null(""),
            pl.col("hashtags").fill_null([]).list.join(" "),
            separator=" ",
        )
        .str.to_lowercase()
        .alias("_texto_idioma")
    )


def with_language(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Agrega `idioma` ("es", "en" u "otro"). Requiere `desc` y `hashtags`."""
    hits = {
        language: pl.col("_texto_idioma").str.count_matches(_pattern(words))
        for language, words in MARKERS.items()
    }
    spanish, english = hits[SPANISH], hits[ENGLISH]
    return (
        lf.pipe(language_text)
        .with_columns(
            pl.when(spanish > english)
            .then(pl.lit(SPANISH))
            .when(english > spanish)
            .then(pl.lit(ENGLISH))
            .otherwise(pl.lit(OTHER))
            .alias("idioma")
        )
        .drop("_texto_idioma")
    )


def language_table(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Tabla aparte `id → idioma`, que luego se combina con los videos mediante un join."""
    return lf.select("id", "desc", "hashtags").pipe(with_language).select("id", "idioma")


def join_language(videos: pl.LazyFrame, languages: pl.LazyFrame) -> pl.LazyFrame:
    """Combina los videos con la tabla de idioma. Un video sin fila en la tabla queda "otro"."""
    return videos.join(languages, on="id", how="left").with_columns(
        pl.col("idioma").fill_null(OTHER)
    )
