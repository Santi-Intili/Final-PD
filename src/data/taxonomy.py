"""Asignación de rubro: hashtags del video combinados con la taxonomía mediante un join."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import yaml


def load_taxonomy(path: Path) -> pl.LazyFrame:
    """Lee `rubro: [hashtags]` y lo convierte en una tabla `hashtag → rubro`."""
    rubros: dict[str, list[str]] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return pl.LazyFrame(
        [{"hashtag": tag.lower(), "rubro": rubro} for rubro, tags in rubros.items() for tag in tags]
    )


def with_hashtags(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Decodifica `challenges` (JSON en Binary) a una lista de hashtags normalizados y únicos."""
    return lf.with_columns(
        pl.col("challenges")
        .cast(pl.String)
        .str.json_decode(pl.List(pl.String))
        .list.eval(pl.element().str.to_lowercase().str.strip_chars())
        .list.unique()
        .alias("hashtags")
    )


def assign_rubro(lf: pl.LazyFrame, taxonomy: pl.LazyFrame) -> pl.LazyFrame:
    """Agrega `rubro`: el de más hashtags coincidentes; `null` si ninguno coincide.

    Los empates se resuelven por orden alfabético, para que el resultado sea determinista.
    """
    winners = (
        lf.select("id", "hashtags")
        .explode("hashtags")
        .join(taxonomy, left_on="hashtags", right_on="hashtag", how="inner")
        .group_by("id", "rubro")
        .agg(pl.len().alias("matches"))
        .group_by("id")
        .agg(pl.col("rubro").sort_by("matches", "rubro", descending=[True, False]).first())
    )
    return lf.join(winners, on="id", how="left")
