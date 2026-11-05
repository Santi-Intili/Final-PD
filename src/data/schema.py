"""Esquema real de TikTok-10M, verificado sobre los archivos Parquet.

Formatos que difieren de lo que sugiere la ficha del dataset:
- `is_ad`, `user_verified` y `music_original` son texto con valores "t" y "f".
- `stats_time` trae zona horaria abreviada ("+02") y fracción de segundo variable.
- `challenges` es un arreglo JSON almacenado como Binary.
"""

from __future__ import annotations

import polars as pl

TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S%.f%#z"
TRUE_VALUE = "t"
FALSE_VALUE = "f"

COLUMNS: dict[str, type[pl.DataType] | pl.DataType] = {
    "id": pl.Int64,
    "user_id": pl.Int64,
    "create_time": pl.Int64,
    "stats_time": pl.String,
    "desc": pl.String,
    "challenges": pl.Binary,
    "is_ad": pl.String,
    "user_verified": pl.String,
    "music_original": pl.String,
    "duration": pl.Int64,
    "play_count": pl.Int64,
    "digg_count": pl.Int64,
    "comment_count": pl.Int64,
    "share_count": pl.Int64,
    "collect_count": pl.Int64,
}


def missing_columns(schema: pl.Schema) -> dict[str, str]:
    """Devuelve las columnas ausentes o de otro tipo, con el problema encontrado."""
    problems: dict[str, str] = {}
    for name, dtype in COLUMNS.items():
        if name not in schema:
            problems[name] = "ausente"
        elif schema[name] != dtype:
            problems[name] = f"tipo {schema[name]}, se esperaba {dtype}"
    return problems
