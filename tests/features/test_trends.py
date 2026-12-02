from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from src.features.trends import topic_trends, weekly_share, with_zscore

MONDAY = datetime(2025, 1, 6, tzinfo=UTC)


def assignments(per_week: list[dict[int, int]], rubro: str = "humor") -> pl.LazyFrame:
    """Una fila por video: `per_week[i][topic]` videos del tópico en la semana i."""
    rows = [
        {"id": 0, "rubro": rubro, "topic": topic, "created_at": MONDAY + timedelta(weeks=week, hours=1)}
        for week, counts in enumerate(per_week)
        for topic, n in counts.items()
        for _ in range(n)
    ]
    return pl.LazyFrame(rows).with_columns(pl.int_range(pl.len()).alias("id"))


def test_share_counts_absent_topics_as_zero():
    counts = assignments([{0: 3, 1: 1}, {0: 2}]).pipe(
        lambda lf: lf.with_columns(week=pl.col("created_at").dt.truncate("1w"))
        .group_by("rubro", "topic", "week")
        .agg(pl.len().alias("n"))
    )
    share = weekly_share(counts).collect().sort("week", "topic")
    assert share["n"].to_list() == [3, 1, 2, 0]
    assert share["s"].to_list() == pytest.approx([0.75, 0.25, 1.0, 0.0])


def test_zscore_matches_hand_calculation():
    # Participaciones previas 0.1, 0.2, 0.1, 0.2 → media 0.15 y desvío muestral 0.0577.
    lf = pl.LazyFrame(
        {
            "rubro": ["r"] * 5,
            "topic": [0] * 5,
            "week": [MONDAY + timedelta(weeks=i) for i in range(5)],
            "s": [0.1, 0.2, 0.1, 0.2, 0.5],
        }
    )
    result = with_zscore(lf, window=8, min_weeks=4, eps=0.0).collect()
    last = result.row(4, named=True)
    std = pl.Series([0.1, 0.2, 0.1, 0.2]).std()
    assert last["s_media"] == pytest.approx(0.15)
    assert last["z"] == pytest.approx((0.5 - 0.15) / std)
    assert last["crecimiento"] == pytest.approx(0.35)
    # Las semanas sin suficiente historia no tienen Z.
    assert result["z"][:4].is_null().all()


def test_zscore_uses_only_previous_weeks():
    lf = pl.LazyFrame(
        {
            "rubro": ["r"] * 6,
            "topic": [0] * 6,
            "week": [MONDAY + timedelta(weeks=i) for i in range(6)],
            "s": [0.1, 0.2, 0.1, 0.2, 0.5, 0.1],
        }
    )
    changed = lf.with_columns(pl.when(pl.int_range(pl.len()) == 5).then(0.9).otherwise("s").alias("s"))
    before = with_zscore(lf, eps=0.0).collect()["s_media"][5]
    after = with_zscore(changed, eps=0.0).collect()["s_media"][5]
    assert before == after


def test_emerging_requires_high_z_and_enough_videos():
    stable = [{0: 50, 1: 50}] * 8
    jump = stable + [{0: 50, 1: 150}]
    small = [{0: 500, 1: 5}] * 8 + [{0: 500, 1: 25}]
    result = topic_trends(assignments(jump), n_min=30).collect()
    last_week = result.filter(pl.col("week") == result["week"].max())
    assert last_week.filter(pl.col("topic") == 1)["emergente"].item() is True
    assert last_week.filter(pl.col("topic") == 0)["emergente"].item() is False

    tiny = topic_trends(assignments(small), n_min=30).collect()
    assert not tiny["emergente"].any()


def test_weeks_with_few_rubro_videos_are_skipped():
    result = topic_trends(assignments([{0: 5}, {0: 200}]), min_rubro_videos=100).collect()
    assert result.height == 1
