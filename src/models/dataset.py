"""Arma los conjuntos del clasificador a partir de la tabla analítica.

Los planes son declarativos; los `collect` ocurren aquí, en `src/models`, con los filtros ya
aplicados para leer solo la partición y las columnas necesarias.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import polars as pl

from src.features.content import TARGET, feature_columns, model_frame, with_content_features
from src.features.creator import with_creator_history
from src.models.splits import TEST, TRAIN, VALIDATION, cutoffs_plan, stratified_sample, with_split

AUXILIARY = (TARGET, "split", "id", "user_id")
STRATA = ["rubro", TARGET]


def analytic_plan(videos: pl.LazyFrame, history: dict) -> pl.LazyFrame:
    """Videos con variables de contenido e historial del creador."""
    return videos.pipe(with_content_features).pipe(
        with_creator_history, history["window"], history["min_samples"]
    )


def cutoffs(plan: pl.LazyFrame, split: dict) -> tuple[datetime, datetime]:
    return cutoffs_plan(plan, split["train"], split["validation"]).collect().row(0)


def split_frame(
    plan: pl.LazyFrame,
    bounds: tuple[datetime, datetime],
    name: str,
    sample: int | None = None,
    seed: int = 0,
) -> pl.DataFrame:
    """Una partición con todas las variables (incluido el historial) y las auxiliares."""
    part = plan.pipe(with_split, *bounds).filter(pl.col("split") == name)
    if sample:
        part = part.pipe(stratified_sample, sample, STRATA, seed)
    return part.pipe(model_frame, True, AUXILIARY).collect().sort("id")


def features(frame: pl.DataFrame, history: bool = False) -> pl.DataFrame:
    """Solo las columnas que recibe el modelo."""
    return frame.select(feature_columns(history))


def target(frame: pl.DataFrame) -> np.ndarray:
    return frame[TARGET].to_numpy()


def train_creators(plan: pl.LazyFrame, bounds: tuple[datetime, datetime]) -> pl.DataFrame:
    """Creadores con algún video en el período de entrenamiento completo."""
    return (
        plan.pipe(with_split, *bounds)
        .filter(pl.col("split") == TRAIN)
        .select("user_id")
        .unique()
        .collect()
    )


__all__ = [
    "TEST",
    "TRAIN",
    "VALIDATION",
    "analytic_plan",
    "cutoffs",
    "features",
    "split_frame",
    "target",
    "train_creators",
]
