"""Perfil del dataset: describe qué medir. La materialización ocurre en `src/pipeline`."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from src.data.clean import with_dates
from src.data.schema import TRUE_VALUE


def size_on_disk_gb(files: list[Path]) -> float:
    return sum(file.stat().st_size for file in files) / 1e9


def overview_plan(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Una fila con registros, duplicados, rango de fechas y filas utilizables."""
    hashtags = pl.col("challenges").cast(pl.String).str.json_decode(pl.List(pl.String)).list.len()
    return lf.pipe(with_dates).select(
        pl.len().alias("registros"),
        pl.col("id").n_unique().alias("ids_unicos"),
        pl.col("user_id").n_unique().alias("creadores"),
        pl.col("created_at").min().alias("publicacion_min"),
        pl.col("created_at").max().alias("publicacion_max"),
        pl.col("measured_at").min().alias("captura_min"),
        pl.col("measured_at").max().alias("captura_max"),
        pl.col("measured_at").null_count().alias("fechas_ilegibles"),
        (pl.col("is_ad") == TRUE_VALUE).sum().alias("anuncios"),
        (pl.col("play_count") == 0).sum().alias("sin_vistas"),
        (pl.col("age_days") < 30).sum().alias("menos_30_dias"),
        (hashtags == 0).sum().alias("sin_hashtags"),
        (pl.col("desc").is_null() | (pl.col("desc").str.strip_chars() == ""))
        .sum()
        .alias("sin_texto"),
        pl.col("digg_count").min().alias("likes_min"),
        pl.col("digg_count").median().alias("likes_mediana"),
        pl.col("play_count").min().alias("vistas_min"),
        pl.col("play_count").median().alias("vistas_mediana"),
        pl.col("play_count").max().alias("vistas_max"),
    )


def nulls_plan(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Cantidad de nulos por columna, ordenada de mayor a menor."""
    return (
        lf.select(pl.all().null_count())
        .unpivot(variable_name="columna", value_name="nulos")
        .sort("nulos", descending=True)
    )
