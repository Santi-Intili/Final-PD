from datetime import date

import polars as pl

from src.ui import charts


def test_ranked_bars_puts_the_largest_on_top_and_highlights():
    frame = pl.DataFrame({"name": ["a", "b", "c"], "value": [1, 3, 2]})
    bar = charts.ranked_bars(frame, "name", "value", "Valor", highlight="b").data[0]
    assert list(bar.y) == ["a", "c", "b"]
    assert list(bar.marker.color) == [charts.BLUE_SOFT, charts.BLUE_SOFT, charts.BLUE]


def test_rubro_vs_all_compares_with_the_median_of_every_rubro():
    frame = pl.DataFrame(
        {
            "rubro_label": ["Humor", "Moda", "Viajes"],
            "month": [date(2025, 1, 1)] * 3,
            "value": [1.0, 2.0, 9.0],
        }
    )
    others, selected = charts.rubro_vs_all(frame, "Humor", "value", "Valor", ".1f").data
    assert list(others.y) == [2.0]
    assert list(selected.y) == [1.0]


def test_heatmap_leaves_slots_without_data_empty():
    frame = pl.DataFrame({"dia": [1], "hora": [5], "value": [0.2]})
    grid = charts.schedule_heatmap(frame, "value", "Valor").data[0].z
    assert grid[0][5] == 0.2
    assert grid[6][23] is None


def test_ordered_columns_keep_their_order_and_highlight_the_best():
    bar = charts.ordered_columns(["Lun", "Mar"], [0.1, 0.2], "Valor", highlight="Mar").data[0]
    assert list(bar.x) == ["Lun", "Mar"]
    assert list(bar.marker.color) == [charts.BLUE_SOFT, charts.BLUE]
