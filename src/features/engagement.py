"""Engagement Score y etiqueta de viralidad (ARCHITECTURE.md §4)."""

from __future__ import annotations

import polars as pl

GROUP = ("rubro", "month")


def _percentile(column: str) -> pl.Expr:
    return pl.col(column).rank("average").over(GROUP) / pl.len().over(GROUP)


def with_engagement_score(
    lf: pl.LazyFrame, weights: dict[str, float], k: float, alpha: float, q: float
) -> pl.LazyFrame:
    """Agrega `er` (tasa suavizada), `vs` (puntaje de 0 a 1) y `viral` (etiqueta).

    Los videos sin rubro se excluyen: el puntaje compara cada video con su rubro y mes.
    """
    interaction = pl.sum_horizontal(pl.col(name) * weight for name, weight in weights.items())
    return (
        lf.filter(pl.col("rubro").is_not_null())
        .with_columns(
            interaction.alias("eng"),
            pl.col("created_at").dt.truncate("1mo").alias("month"),
            pl.col("play_count").log1p().alias("log_views"),
        )
        .with_columns(
            (pl.col("eng").sum().over("rubro") / pl.col("play_count").sum().over("rubro")).alias("mu")
        )
        .with_columns(
            ((pl.col("eng") + k * pl.col("mu")) / (pl.col("play_count") + k)).alias("er"),
        )
        .with_columns(
            (alpha * _percentile("er") + (1 - alpha) * _percentile("log_views")).alias("vs"),
        )
        .with_columns(
            (pl.col("vs") >= pl.col("vs").quantile(q).over(GROUP)).cast(pl.Int8).alias("viral"),
        )
    )
