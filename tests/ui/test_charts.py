import polars as pl
import pytest

from src.ui import charts


def test_ranked_bars_puts_the_largest_on_top_and_highlights():
    frame = pl.DataFrame({"name": ["a", "b", "c"], "value": [1, 3, 2]})
    bar = charts.ranked_bars(frame, "name", "value", "Valor", highlight="b").data[0]
    assert list(bar.y) == ["a", "c", "b"]
    assert list(bar.marker.color) == [charts.BLUE_SOFT, charts.BLUE_SOFT, charts.BLUE]


def test_heatmap_leaves_slots_without_data_empty():
    frame = pl.DataFrame({"dia": [1], "hora": [5], "value": [0.2]})
    grid = charts.schedule_heatmap(frame, "value", "Valor").data[0].z
    assert grid[0][5] == 0.2
    assert grid[6][23] is None


def test_template_uses_argentine_separators():
    assert charts.TEMPLATE.layout.separators == ",."


def test_gauge_only_labels_interior_ticks():
    axis = charts.gauge(0.38, 0.10, charts.GOOD).data[0].gauge.axis
    assert axis.range[1] == pytest.approx(60.8)
    assert list(axis.tickvals) == [10, 20, 30, 40, 50]


def test_confusion_heatmap_keeps_the_four_cells():
    fig = charts.confusion_heatmap({"vn": 50, "fp": 10, "fn": 5, "vp": 15})
    assert [list(row) for row in fig.data[0].z] == [[50, 10], [5, 15]]


def test_diverging_bars_color_by_sign():
    frame = pl.DataFrame({"termino": ["a", "b"], "coef": [-1.0, 2.0]})
    bar = charts.diverging_bars(frame, "termino", "coef", "Peso").data[0]
    assert len(set(bar.marker.color)) == 2
