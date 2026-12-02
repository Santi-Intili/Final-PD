"""Instalación sintética del proyecto para probar el panel sin los datos reales.

Se generan unos miles de videos crudos con el mismo esquema que TikTok-10M y se ejecutan las
etapas reales del pipeline (`features`, `topics`, `train`, `evaluate`) con parámetros chicos.
Así las tablas y artefactos que lee la interfaz tienen exactamente las mismas columnas que en
producción, sin mantener a mano un esquema paralelo.
"""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from src.config import Config, load_config
from src.data.clean import clean
from src.data.ingest import select_columns
from src.data.schema import COLUMNS
from src.data.taxonomy import assign_rubro, load_taxonomy, with_hashtags

MEASURED = 1_750_154_203  # 2025-06-17 09:56:43 UTC, igual que en tests/conftest.py
STATS_TIME = "2025-06-17 11:56:43.046686+02"
DAY = 86_400

# Dos rubros con tres temas cada uno: palabras propias, un hashtag semilla y uno del tema.
TOPICS = {
    "gastronomia": {
        "recipe": (["birria", "tacos", "salsa", "tortilla", "beef", "consome"], "tacos"),
        "food": (["pasta", "sauce", "garlic", "parmesan", "creamy", "noodles"], "pasta"),
        "dessert": (["cake", "chocolate", "frosting", "vanilla", "sprinkles", "oven"], "cake"),
    },
    "fitness": {
        "gym": (["squat", "deadlift", "barbell", "legs", "glutes", "plates"], "legday"),
        "running": (["marathon", "pace", "miles", "sneakers", "trail", "sprint"], "cardio"),
        "yoga": (["stretch", "breath", "mat", "flow", "balance", "calm"], "mobility"),
    },
}
FILLER_EN = ["this", "is", "the", "best", "you", "need", "to", "try", "with", "my"]
FILLER_ES = ["esta", "es", "la", "mejor", "que", "tienes", "para", "con", "los", "del"]


def raw_videos(n: int = 6000, seed: int = 7) -> pl.DataFrame:
    """Videos crudos repartidos en ~40 semanas, con un tema que crece al final del período."""
    rng = np.random.default_rng(seed)
    topics = [(rubro, seed_tag, words, tag) for rubro, items in TOPICS.items() for seed_tag, (words, tag) in items.items()]
    which = rng.integers(0, len(topics), n)
    days_ago = rng.integers(35, 320, n)
    # El tema 0 (birria) se concentra en las últimas semanas: debería salir como emergente.
    late = (which == 0) & (rng.random(n) < 0.7)
    days_ago = np.where(late, rng.integers(35, 60, n), days_ago)
    spanish = rng.random(n) < 0.3
    rows_desc, rows_tags = [], []
    for index, choice in enumerate(which):
        _, seed_tag, words, tag = topics[choice]
        filler = FILLER_ES if spanish[index] else FILLER_EN
        text = rng.choice(words, 4).tolist() + rng.choice(filler, 4).tolist()
        rows_desc.append(" ".join(text))
        rows_tags.append(json.dumps([seed_tag, tag, "fyp"]).encode())
    quality = rng.normal(0, 1, n) + np.where(which % 3 == 0, 0.8, 0.0)
    plays = np.exp(rng.normal(8, 1.5, n)).astype(np.int64) + 1
    likes = (plays * np.clip(0.06 + 0.03 * quality, 0.001, None)).astype(np.int64)
    return pl.DataFrame(
        {
            "id": np.arange(1, n + 1, dtype=np.int64),
            "user_id": rng.integers(1, 400, n).astype(np.int64),
            "create_time": (MEASURED - days_ago * DAY - rng.integers(0, DAY, n)).astype(np.int64),
            "stats_time": [STATS_TIME] * n,
            "desc": rows_desc,
            "challenges": rows_tags,
            "is_ad": ["f"] * n,
            "user_verified": np.where(rng.random(n) < 0.1, "t", "f").tolist(),
            "music_original": np.where(rng.random(n) < 0.4, "t", "f").tolist(),
            "duration": rng.integers(5, 180, n).astype(np.int64),
            "play_count": plays,
            "digg_count": likes,
            "comment_count": likes // 20,
            "share_count": likes // 30,
            "collect_count": likes // 25,
        },
        schema_overrides=COLUMNS,
    )


def _small(params: dict) -> dict:
    """Los mismos parámetros del proyecto, achicados para que las etapas tarden segundos."""
    params = copy.deepcopy(params)
    params["n_jobs"] = 1
    params["topics"].update(
        fit_sample=2000,
        silhouette_sample=500,
        k_grid=[3, 4],
        lsa_components=8,
        tfidf={"max_features": 2000, "min_df": 2, "max_df": 0.5},
        kmeans={"batch_size": 256, "n_init": 2},
        assign_batch=1000,
    )
    params["trends"].update(min_videos=5, min_rubro_week=10)
    virality = params["virality"]
    virality.update(train_sample=3000, forest_sample=1500, bootstrap=5, permutation_sample=300)
    virality["text"].update(max_features=2000, min_df=2)
    virality["logreg"].update(C_grid=[1.0])
    virality["forest"].update(svd_components=8, n_estimators=10)
    return params


def build_home(home: Path) -> Config:
    """Genera la instalación completa en `home`. Requiere `FINAL_PD_HOME` apuntando ahí."""
    from src.pipeline import run  # Importa Polars con la configuración de hilos del pipeline.

    config = load_config()
    config = replace(config, params=_small(config.params))
    config.interim.mkdir(parents=True, exist_ok=True)
    (
        raw_videos()
        .lazy()
        .pipe(select_columns)
        .pipe(clean, config.params["clean"]["min_age_days"])
        .pipe(with_hashtags)
        .pipe(assign_rubro, load_taxonomy(config.rubros_path))
        .sink_parquet(config.interim / "videos_rubro.parquet")
    )
    original_reports = run.REPORTS
    run.REPORTS = home / "reports"  # No pisar los reportes reales del repositorio.
    try:
        for stage in ("features", "topics", "train", "evaluate"):
            run.STAGES[stage](config)
    finally:
        run.REPORTS = original_reports
    return config
