"""Limpieza declarativa: tipado de fechas, antigüedad y filtros de calidad."""

from __future__ import annotations

import polars as pl

from src.data.schema import FALSE_VALUE, TIMESTAMP_FORMAT


def with_dates(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Agrega `created_at`, `measured_at` (ambas en UTC) y `age_days`."""
    return lf.with_columns(
        pl.from_epoch("create_time", time_unit="s").dt.replace_time_zone("UTC").alias("created_at"),
        pl.col("stats_time")
        .str.to_datetime(TIMESTAMP_FORMAT, time_unit="us", time_zone="UTC", strict=False)
        .alias("measured_at"),
    ).with_columns(
        (pl.col("measured_at") - pl.col("created_at")).dt.total_days().alias("age_days"),
    )


def clean(lf: pl.LazyFrame, min_age_days: int = 30) -> pl.LazyFrame:
    """Excluye anuncios, videos sin vistas, repetidos y demasiado recientes.

    Una fecha ilegible deja `age_days` nulo, y esa fila se descarta. `is_ad` se compara por
    igualdad con "f" para que un valor inesperado excluya la fila en vez de colarse como video.
    """
    return (
        lf.pipe(with_dates)
        .filter(
            (pl.col("play_count") > 0)
            & (pl.col("is_ad") == FALSE_VALUE)
            & (pl.col("age_days") >= min_age_days)
        )
        .unique(subset="id", keep="any")
    )
