from datetime import UTC, datetime

import polars as pl

from src.data.clean import clean, with_dates
from src.data.schema import COLUMNS, missing_columns
from tests.conftest import MEASURED_EPOCH, ONE_DAY, video


def ids(lf: pl.LazyFrame) -> set[int]:
    return set(lf.collect()["id"])


def test_real_timestamp_format_is_parsed(make_videos):
    row = with_dates(make_videos(video())).collect().row(0, named=True)
    assert row["measured_at"] == datetime(2025, 6, 17, 9, 56, 43, 46686, tzinfo=UTC)
    assert row["age_days"] == 60


def test_keeps_regular_video(make_videos):
    assert ids(clean(make_videos(video()))) == {1}


def test_drops_ads_marked_with_t(make_videos):
    assert ids(clean(make_videos(video(id=1), video(id=2, is_ad="t")))) == {1}


def test_unknown_is_ad_value_is_not_kept(make_videos):
    assert ids(clean(make_videos(video(id=1, is_ad=None), video(id=2, is_ad="?")))) == set()


def test_drops_videos_without_views(make_videos):
    assert ids(clean(make_videos(video(play_count=0)))) == set()


def test_age_threshold_is_inclusive(make_videos):
    videos = make_videos(
        video(id=1, create_time=MEASURED_EPOCH - 30 * ONE_DAY),
        video(id=2, create_time=MEASURED_EPOCH - 29 * ONE_DAY),
    )
    assert ids(clean(videos, min_age_days=30)) == {1}


def test_unreadable_date_drops_the_row(make_videos):
    assert ids(clean(make_videos(video(stats_time="no es una fecha")))) == set()


def test_removes_duplicate_ids(make_videos):
    assert clean(make_videos(video(), video())).collect().height == 1


def test_clean_does_not_alter_its_input(make_videos):
    lf = make_videos(video(is_ad="t"))
    clean(lf).collect()
    assert lf.collect().height == 1


def test_schema_check_reports_problems():
    schema = pl.Schema({name: dtype for name, dtype in COLUMNS.items() if name != "desc"})
    schema["id"] = pl.String
    problems = missing_columns(schema)
    assert problems["desc"] == "ausente"
    assert "String" in problems["id"]
