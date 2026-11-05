"""Tablas agregadas que consume el panel. Cada función describe un plan; no ejecuta nada."""

from __future__ import annotations

import polars as pl


def rubro_month(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Indicadores por rubro y mes de publicación."""
    return (
        lf.group_by("rubro", "month")
        .agg(
            pl.len().alias("videos"),
            pl.col("user_id").n_unique().alias("creadores"),
            pl.col("play_count").sum().alias("vistas"),
            pl.col("play_count").median().alias("vistas_mediana"),
            pl.col("er").median().alias("er_mediana"),
            pl.col("er").quantile(0.25).alias("er_p25"),
            pl.col("er").quantile(0.75).alias("er_p75"),
            pl.col("duration").median().alias("duracion_mediana"),
        )
        .sort("month", "rubro")
    )


def rubro_summary(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Un renglón por rubro, ordenado por cantidad de videos."""
    return (
        lf.group_by("rubro")
        .agg(
            pl.len().alias("videos"),
            pl.col("user_id").n_unique().alias("creadores"),
            pl.col("play_count").sum().alias("vistas"),
            pl.col("play_count").median().alias("vistas_mediana"),
            pl.col("er").median().alias("er_mediana"),
            pl.col("duration").median().alias("duracion_mediana"),
        )
        .sort("videos", descending=True)
    )


def top_hashtags(lf: pl.LazyFrame, generic: list[str], n: int = 25) -> pl.LazyFrame:
    """Hashtags más frecuentes de cada rubro, sin los genéricos."""
    return (
        lf.select("rubro", "er", "hashtags")
        .explode("hashtags")
        .rename({"hashtags": "hashtag"})
        .filter(pl.col("hashtag").is_not_null() & ~pl.col("hashtag").is_in(generic))
        .group_by("rubro", "hashtag")
        .agg(pl.len().alias("videos"), pl.col("er").median().alias("er_mediana"))
        .sort("videos", "hashtag", descending=[True, False])
        .group_by("rubro", maintain_order=True)
        .head(n)
    )


def posting_hours(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Mediana de engagement por rubro, día de la semana y hora (UTC) de publicación."""
    return (
        lf.with_columns(
            pl.col("created_at").dt.weekday().alias("dia"),
            pl.col("created_at").dt.hour().alias("hora"),
        )
        .group_by("rubro", "dia", "hora")
        .agg(pl.len().alias("videos"), pl.col("er").median().alias("er_mediana"))
        .sort("rubro", "dia", "hora")
    )
