"""Prepara la tabla de horarios para responder cuándo conviene publicar."""

from __future__ import annotations

import polars as pl

ARGENTINA_UTC_OFFSET = -3
HOURS_PER_WEEK = 168


def to_local_time(frame: pl.DataFrame, utc_offset: int = ARGENTINA_UTC_OFFSET) -> pl.DataFrame:
    """Convierte `dia` (1 = lunes) y `hora` de UTC a la zona indicada, ajustando el día."""
    # Se pasa a Int32 antes de operar: con Int8, (dia - 1) * 24 + hora desborda por encima de 127.
    day, hour = pl.col("dia").cast(pl.Int32), pl.col("hora").cast(pl.Int32)
    week_hour = ((day - 1) * 24 + hour + utc_offset) % HOURS_PER_WEEK
    return frame.with_columns(
        (week_hour // 24 + 1).cast(pl.Int8).alias("dia"),
        (week_hour % 24).cast(pl.Int8).alias("hora"),
    )


def average_by(frame: pl.DataFrame, column: str, value: str = "er_mediana") -> pl.DataFrame:
    """Promedio de `value` por día u hora, ponderado por la cantidad de videos de cada franja."""
    return (
        frame.group_by(column)
        .agg(
            ((pl.col(value) * pl.col("videos")).sum() / pl.col("videos").sum()).alias(value),
            pl.col("videos").sum(),
        )
        .sort(column)
    )
