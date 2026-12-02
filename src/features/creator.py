"""Historial del creador sin fuga temporal (ARCHITECTURE.md §6.2).

`shift(1)` hace que cada video vea solo los videos anteriores de su creador: sus propias
métricas nunca entran en su historial.
"""

from __future__ import annotations

import polars as pl


def with_creator_history(lf: pl.LazyFrame, window: int = 20, min_samples: int = 3) -> pl.LazyFrame:
    """Agrega `hist_log_views` y `hist_er` (medias móviles previas) y `hist_videos`.

    `hist_videos` cuenta los videos anteriores del creador dentro del dataset. Las medias quedan
    nulas cuando hay menos de `min_samples` videos previos; el modelo las imputa.
    """
    by_creator = {"partition_by": "user_id", "order_by": "created_at"}
    return lf.with_columns(
        *(
            pl.col(name)
            .shift(1)
            .rolling_mean(window_size=window, min_samples=min_samples)
            .over(**by_creator)
            .alias(f"hist_{name}")
            for name in ("log_views", "er")
        ),
        (pl.int_range(pl.len()).over(**by_creator)).cast(pl.Int32).alias("hist_videos"),
    )
