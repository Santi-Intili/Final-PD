import polars as pl
import pytest

from src.ui.schedule import average_by, to_local_time
from src.ui.style import format_views


def test_local_time_moves_to_the_previous_day_and_wraps_the_week():
    frame = pl.DataFrame({"dia": [7, 1, 3], "hora": [5, 1, 12]})
    local = to_local_time(frame, utc_offset=-3)
    assert local["dia"].to_list() == [7, 7, 3]
    assert local["hora"].to_list() == [2, 22, 9]


def test_average_is_weighted_by_videos():
    frame = pl.DataFrame({"dia": [1, 1], "er_mediana": [0.10, 0.20], "videos": [30, 10]})
    row = average_by(frame, "dia").row(0, named=True)
    assert row["er_mediana"] == pytest.approx(0.125)
    assert row["videos"] == 40


@pytest.mark.parametrize(
    ("views", "expected"),
    [(83_861_177_216, "83.861 millones"), (2_500_000, "2 millones"), (999_999, "999.999")],
)
def test_views_are_written_without_ambiguous_abbreviations(views, expected):
    assert format_views(views) == expected
