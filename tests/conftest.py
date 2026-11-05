"""Datos sintéticos que imitan los formatos reales de TikTok-10M."""

import json

import polars as pl
import pytest

ONE_DAY = 86_400
MEASURED_EPOCH = 1_750_154_203  # 2025-06-17 09:56:43 UTC
STATS_TIME = "2025-06-17 11:56:43.046686+02"


def video(**overrides) -> dict:
    row = {
        "id": 1,
        "user_id": 10,
        "create_time": MEASURED_EPOCH - 60 * ONE_DAY,
        "stats_time": STATS_TIME,
        "desc": "receta facil #food",
        "challenges": json.dumps(["food"]).encode(),
        "is_ad": "f",
        "user_verified": "f",
        "music_original": "t",
        "duration": 30,
        "play_count": 1000,
        "digg_count": 100,
        "comment_count": 10,
        "share_count": 5,
        "collect_count": 5,
    }
    return row | overrides


@pytest.fixture
def make_videos():
    def _make(*rows: dict) -> pl.LazyFrame:
        return pl.LazyFrame(list(rows), schema_overrides={"challenges": pl.Binary})

    return _make
