"""Participación semanal de cada tópico y detección de emergentes (ARCHITECTURE.md §5.5).

Para el tópico c del rubro r en la semana t:

    s = n_{c,t} / n_{r,t}
    Z = (s - media de s en las 8 semanas previas) / (desvío de s en esas semanas + ε)

Un tópico es emergente cuando Z ≥ 2 y n ≥ 30. Todo se expresa con ventanas `.over()`.
"""

from __future__ import annotations

import polars as pl

KEYS = ("rubro", "topic")


def weekly_counts(assignments: pl.LazyFrame) -> pl.LazyFrame:
    """Videos por rubro, tópico y semana (lunes), a partir de `id, rubro, topic, created_at`."""
    return (
        assignments.with_columns(pl.col("created_at").dt.truncate("1w").alias("week"))
        .group_by("rubro", "topic", "week")
        .agg(pl.len().alias("n"))
    )


def weekly_share(counts: pl.LazyFrame, min_rubro_videos: int = 1) -> pl.LazyFrame:
    """Participación `s` de cada tópico en cada semana, con ceros en las semanas sin videos.

    La grilla combina, mediante un join por rubro, todas las semanas del rubro con todos sus
    tópicos. Así una semana sin videos de un tópico cuenta como participación cero, y no como
    dato faltante. Se descartan las semanas del rubro con menos de `min_rubro_videos` videos.
    """
    rubro_weeks = (
        counts.group_by("rubro", "week")
        .agg(pl.col("n").sum().alias("n_rubro"))
        .filter(pl.col("n_rubro") >= min_rubro_videos)
    )
    topics = counts.select(KEYS).unique()
    return (
        rubro_weeks.join(topics, on="rubro", how="inner")
        .join(counts, on=["rubro", "topic", "week"], how="left")
        .with_columns(pl.col("n").fill_null(0))
        .with_columns((pl.col("n") / pl.col("n_rubro")).alias("s"))
    )


def with_zscore(lf: pl.LazyFrame, window: int = 8, min_weeks: int = 4, eps: float = 0.005) -> pl.LazyFrame:
    """Agrega la media y el desvío de las `window` semanas previas, `z` y el crecimiento.

    `shift(1)` deja afuera la semana evaluada: solo se compara contra el pasado.
    """
    past = pl.col("s").shift(1)
    by_week = {"partition_by": list(KEYS), "order_by": "week"}
    return (
        lf.with_columns(
            past.rolling_mean(window, min_samples=min_weeks).over(**by_week).alias("s_media"),
            past.rolling_std(window, min_samples=min_weeks).over(**by_week).alias("s_desvio"),
        )
        .with_columns(
            ((pl.col("s") - pl.col("s_media")) / (pl.col("s_desvio") + eps)).alias("z"),
            (pl.col("s") - pl.col("s_media")).alias("crecimiento"),
        )
    )


def flag_emerging(lf: pl.LazyFrame, z_min: float = 2.0, n_min: int = 30) -> pl.LazyFrame:
    """Marca `emergente` cuando `z ≥ z_min` y el tópico tiene al menos `n_min` videos."""
    return lf.with_columns(
        ((pl.col("z") >= z_min) & (pl.col("n") >= n_min)).fill_null(False).alias("emergente")
    )


def topic_trends(
    assignments: pl.LazyFrame,
    window: int = 8,
    min_weeks: int = 4,
    eps: float = 0.005,
    z_min: float = 2.0,
    n_min: int = 30,
    min_rubro_videos: int = 1,
) -> pl.LazyFrame:
    """Plan completo: conteos, participación, Z y emergentes, ordenado por rubro y semana."""
    return (
        assignments.pipe(weekly_counts)
        .pipe(weekly_share, min_rubro_videos)
        .pipe(with_zscore, window, min_weeks, eps)
        .pipe(flag_emerging, z_min, n_min)
        .sort("rubro", "week", "topic")
    )
