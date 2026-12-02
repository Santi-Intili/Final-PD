"""Partición temporal y muestreo estratificado (ARCHITECTURE.md §6.3).

Los cortes se fijan por fecha de publicación: entrenamiento con el pasado, validación con el
período siguiente y prueba con el más reciente. Las funciones describen planes de Polars.
"""

from __future__ import annotations

from datetime import datetime

import polars as pl

TRAIN, VALIDATION, TEST = "train", "val", "test"


def cutoffs_plan(lf: pl.LazyFrame, train: float = 0.70, validation: float = 0.15) -> pl.LazyFrame:
    """Fechas de corte: cuantiles de `created_at` que dejan 70 %, 15 % y 15 % de los videos."""
    return lf.select(
        pl.col("created_at").quantile(train, "nearest").alias("inicio_validacion"),
        pl.col("created_at").quantile(train + validation, "nearest").alias("inicio_prueba"),
    )


def with_split(lf: pl.LazyFrame, validation_start: datetime, test_start: datetime) -> pl.LazyFrame:
    """Agrega `split`. Un video publicado justo en un corte pasa al conjunto posterior."""
    created = pl.col("created_at")
    return lf.with_columns(
        pl.when(created < validation_start)
        .then(pl.lit(TRAIN))
        .when(created < test_start)
        .then(pl.lit(VALIDATION))
        .otherwise(pl.lit(TEST))
        .alias("split")
    )


def stratified_sample(lf: pl.LazyFrame, n: int, by: list[str], seed: int) -> pl.LazyFrame:
    """Muestra de unas `n` filas que conserva la proporción de cada estrato de `by`.

    El orden aleatorio sale de un hash del `id` con semilla: no depende del orden de las filas,
    así que la muestra es reproducible aunque el motor lea los datos en otro orden.
    """
    fraction = pl.lit(n) / pl.len()
    rank = pl.col("id").hash(seed).rank("ordinal").over(by)
    quota = (pl.len().over(by) * fraction).ceil()
    return lf.filter((fraction >= 1) | (rank <= quota))
