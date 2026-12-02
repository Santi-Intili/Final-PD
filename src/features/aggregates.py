"""Tablas agregadas que consume el panel. Cada función describe un plan; no ejecuta nada.

Las tablas se calculan para cada combinación de rubro e idioma, y también para sus totales,
marcados con `ALL` ("todos"). Así el panel filtra filas ya calculadas: las medianas no se pueden
recombinar a partir de los grupos, de modo que los totales se agregan aparte.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import combinations

import polars as pl

ALL = "todos"
DIMENSIONS = ("rubro", "idioma")


def _subsets(keys: Sequence[str]) -> Iterable[tuple[str, ...]]:
    return (subset for size in range(len(keys) + 1) for subset in combinations(keys, size))


def grouping_sets(
    lf: pl.LazyFrame,
    aggs: list[pl.Expr],
    by: Sequence[str] = (),
    dimensions: Sequence[str] = DIMENSIONS,
) -> pl.LazyFrame:
    """Agrega por `by` y por cada subconjunto de `dimensions`; las ausentes valen `ALL`.

    Equivale a `GROUPING SETS` de SQL: con rubro e idioma genera cuatro niveles (los dos, solo
    rubro, solo idioma y ninguno), unidos en una sola tabla con las mismas columnas.
    """
    levels = []
    for subset in _subsets(dimensions):
        keys = [*subset, *by]
        grouped = lf.group_by(keys).agg(aggs) if keys else lf.select(aggs)
        levels.append(
            grouped.with_columns(
                pl.lit(ALL, dtype=pl.String).alias(name) for name in dimensions if name not in subset
            ).select(*dimensions, *by, pl.exclude(*dimensions, *by))
        )
    return pl.concat(levels, how="vertical_relaxed")


def _indicators() -> list[pl.Expr]:
    return [
        pl.len().alias("videos"),
        pl.col("user_id").n_unique().alias("creadores"),
        pl.col("play_count").sum().alias("vistas"),
        pl.col("play_count").median().alias("vistas_mediana"),
        pl.col("er").median().alias("er_mediana"),
        pl.col("er").quantile(0.25).alias("er_p25"),
        pl.col("er").quantile(0.75).alias("er_p75"),
        pl.col("duration").median().alias("duracion_mediana"),
    ]


def rubro_month(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Indicadores por rubro, idioma y mes de publicación."""
    return grouping_sets(lf, _indicators(), by=["month"]).sort("month", "rubro", "idioma")


def rubro_summary(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Un renglón por rubro e idioma, ordenado por cantidad de videos."""
    return grouping_sets(lf, _indicators()).sort("videos", descending=True)


def top_hashtags(
    lf: pl.LazyFrame, generic: list[str], n: int = 25, generic_pattern: str | None = None
) -> pl.LazyFrame:
    """Hashtags más frecuentes de cada rubro e idioma, sin los genéricos ni sus variantes."""
    tags = (
        lf.select("rubro", "idioma", "er", "hashtags")
        .explode("hashtags")
        .rename({"hashtags": "hashtag"})
        .filter(pl.col("hashtag").is_not_null() & ~pl.col("hashtag").is_in(generic))
    )
    if generic_pattern:
        tags = tags.filter(~pl.col("hashtag").str.contains(generic_pattern))
    aggs = [pl.len().alias("videos"), pl.col("er").median().alias("er_mediana")]
    return (
        grouping_sets(tags, aggs, by=["hashtag"])
        .sort("videos", "hashtag", descending=[True, False])
        .group_by("rubro", "idioma", maintain_order=True)
        .head(n)
    )


def posting_hours(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Mediana de engagement por rubro, idioma, día de la semana y hora (UTC) de publicación."""
    aggs = [pl.len().alias("videos"), pl.col("er").median().alias("er_mediana")]
    return grouping_sets(
        lf.with_columns(
            pl.col("created_at").dt.weekday().alias("dia"),
            pl.col("created_at").dt.hour().alias("hora"),
        ),
        aggs,
        by=["dia", "hora"],
    ).sort("rubro", "idioma", "dia", "hora")


def language_summary(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Cantidad de videos por idioma, con su proporción. Sirve para el informe y la portada."""
    return (
        lf.group_by("idioma")
        .agg(pl.len().alias("videos"))
        .with_columns((pl.col("videos") / pl.col("videos").sum()).alias("proporcion"))
        .sort("videos", descending=True)
    )
