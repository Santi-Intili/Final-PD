"""Lectura diferida del dataset crudo."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from src.data.schema import COLUMNS, missing_columns


def parquet_files(raw_dir: Path) -> list[Path]:
    return sorted(raw_dir.rglob("*.parquet"))


def scan_raw(raw_dir: Path) -> pl.LazyFrame:
    """Describe la lectura de los Parquet crudos y valida el esquema, sin leer filas."""
    if not parquet_files(raw_dir):
        raise FileNotFoundError(f"No hay archivos Parquet en {raw_dir}. Descarga el dataset.")
    lf = pl.scan_parquet(f"{raw_dir.as_posix()}/**/*.parquet")
    if problems := missing_columns(lf.collect_schema()):
        raise ValueError(f"El esquema del dataset no coincide: {problems}")
    return lf


def select_columns(lf: pl.LazyFrame) -> pl.LazyFrame:
    return lf.select(list(COLUMNS))
