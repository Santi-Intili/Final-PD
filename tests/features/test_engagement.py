import polars as pl
import pytest

from src.data.clean import with_dates
from src.features.aggregates import grouping_sets, rubro_month, rubro_summary, top_hashtags
from src.features.engagement import with_engagement_score
from tests.conftest import video

WEIGHTS = {"digg_count": 1, "comment_count": 2, "share_count": 3, "collect_count": 3}


def score(lf: pl.LazyFrame, k: float = 1000, alpha: float = 0.5, q: float = 0.9) -> pl.DataFrame:
    return lf.pipe(with_dates).pipe(with_engagement_score, WEIGHTS, k, alpha, q).collect()


def with_rubro(make_videos, rows: list[dict], rubro: str | None = "fitness") -> pl.LazyFrame:
    return make_videos(*rows).with_columns(pl.lit(rubro, dtype=pl.String).alias("rubro"))


def test_rate_matches_hand_calculation(make_videos):
    rows = [
        video(id=1, play_count=1000, digg_count=100, comment_count=10, share_count=0, collect_count=0),
        video(id=2, play_count=3000, digg_count=60, comment_count=0, share_count=10, collect_count=0),
    ]
    result = score(with_rubro(make_videos, rows), k=1000).sort("id")
    # E = 120 y 90, de modo que mu = 210 / 4000 = 0.0525
    assert result["mu"].to_list() == pytest.approx([0.0525, 0.0525])
    assert result["er"].to_list() == pytest.approx([(120 + 52.5) / 2000, (90 + 52.5) / 4000])


def test_smoothing_pulls_tiny_samples_towards_the_rubro_mean(make_videos):
    rows = [
        video(id=1, play_count=10, digg_count=5, comment_count=0, share_count=0, collect_count=0),
        video(
            id=2,
            play_count=1_000_000,
            digg_count=100_000,
            comment_count=0,
            share_count=0,
            collect_count=0,
        ),
    ]
    result = score(with_rubro(make_videos, rows)).sort("id")
    # Su tasa cruda es 5 / 10 = 0.5, pero casi no hay evidencia: queda cerca de la media.
    assert result["er"][0] == pytest.approx(result["mu"][0], abs=0.005)
    assert result["er"][0] < 0.11


def test_score_combines_both_percentiles(make_videos):
    rows = [
        video(id=1, play_count=100, digg_count=90),
        video(id=2, play_count=1000, digg_count=10),
    ]
    result = score(with_rubro(make_videos, rows), k=1, alpha=0.5).sort("id")
    # Cada video gana en una dimensión: (1/2 + 2/2) / 2 = 0.75 para ambos.
    assert result["vs"].to_list() == pytest.approx([0.75, 0.75])


def test_score_is_in_range_and_about_ten_percent_is_viral(make_videos):
    rows = [video(id=i, play_count=1000 + i * 37, digg_count=i * 3 % 400) for i in range(1000)]
    result = score(with_rubro(make_videos, rows))
    assert result["vs"].min() > 0
    assert result["vs"].max() <= 1
    assert result["viral"].mean() == pytest.approx(0.10, abs=0.01)


def test_videos_without_rubro_are_excluded(make_videos):
    assert score(with_rubro(make_videos, [video()], rubro=None)).height == 0


def test_aggregates_count_and_rank(make_videos):
    rows = [
        video(id=1, user_id=1, play_count=100),
        video(id=2, user_id=1, play_count=300),
        video(id=3, user_id=2, play_count=500),
    ]
    scored = score(with_rubro(make_videos, rows)).lazy().with_columns(idioma=pl.lit("es"))
    summary = rubro_summary(scored).collect()
    # Cuatro niveles: rubro e idioma, solo rubro, solo idioma y el total; todos iguales aquí.
    assert set(summary.select("rubro", "idioma").rows()) == {
        ("fitness", "es"),
        ("fitness", "todos"),
        ("todos", "es"),
        ("todos", "todos"),
    }
    total = summary.filter((pl.col("rubro") == "todos") & (pl.col("idioma") == "todos"))
    assert total.select("videos", "creadores", "vistas").row(0) == (3, 2, 900)
    assert rubro_month(scored).collect()["vistas_mediana"].to_list() == [300] * 4


def test_grouping_sets_compute_totals_apart():
    lf = pl.LazyFrame(
        {
            "rubro": ["humor", "humor", "moda"],
            "idioma": ["es", "en", "es"],
            "x": [1.0, 3.0, 10.0],
        }
    )
    result = grouping_sets(lf, [pl.col("x").median().alias("m"), pl.len().alias("n")]).collect()
    lookup = {(r, i): (m, n) for r, i, m, n in result.iter_rows()}
    assert lookup[("humor", "todos")] == (2.0, 2)
    assert lookup[("todos", "es")] == (5.5, 2)
    assert lookup[("todos", "todos")] == (3.0, 3)
    assert len(lookup) == 3 + 2 + 2 + 1


def test_top_hashtags_drops_generic_and_sorts():
    lf = pl.LazyFrame(
        {
            "rubro": ["humor", "humor", "humor"],
            "idioma": ["es", "es", "es"],
            "er": [0.1, 0.2, 0.3],
            "hashtags": [["fyp", "gato"], ["gato", "perro"], ["gato"]],
        }
    )
    result = top_hashtags(lf, generic=["fyp"]).collect()
    selected = result.filter((pl.col("rubro") == "humor") & (pl.col("idioma") == "es"))
    assert selected["hashtag"].to_list() == ["gato", "perro"]
    assert selected["videos"].to_list() == [3, 1]
    assert result.filter(pl.col("rubro") == "todos").height == 4
