import json
from pathlib import Path

import polars as pl
import pytest
import yaml

from src.data.taxonomy import assign_rubro, load_taxonomy, with_hashtags
from tests.conftest import video

RUBROS = Path(__file__).parents[2] / "config" / "rubros.yaml"
TAXONOMY = pl.LazyFrame(
    {
        "hashtag": ["food", "recipe", "gym", "fitness", "travel"],
        "rubro": ["gastronomia", "gastronomia", "fitness", "fitness", "viajes"],
    }
)


def tags(*names: str) -> bytes:
    return json.dumps(list(names)).encode()


def rubro_of(make_videos, *names: str) -> str | None:
    videos = make_videos(video(challenges=tags(*names))).pipe(with_hashtags)
    return assign_rubro(videos, TAXONOMY).collect()["rubro"][0]


def test_hashtags_are_decoded_and_normalized(make_videos):
    result = make_videos(video(challenges=tags("Food", " food ", "GYM")))
    assert sorted(with_hashtags(result).collect()["hashtags"][0]) == ["food", "gym"]


def test_rubro_with_most_matches_wins(make_videos):
    assert rubro_of(make_videos, "gym", "food", "recipe") == "gastronomia"


def test_tie_is_broken_alphabetically(make_videos):
    assert rubro_of(make_videos, "travel", "gym") == "fitness"
    assert rubro_of(make_videos, "gym", "travel") == "fitness"


def test_repeated_hashtag_counts_once(make_videos):
    assert rubro_of(make_videos, "gym", "GYM", "gym", "food", "recipe") == "gastronomia"


@pytest.mark.parametrize("names", [(), ("cats",)])
def test_no_match_gives_null_and_keeps_the_row(make_videos, names):
    assert rubro_of(make_videos, *names) is None


def test_no_rows_are_duplicated(make_videos):
    videos = make_videos(
        video(id=1, challenges=tags("food", "gym")),
        video(id=2, challenges=tags("cats")),
    ).pipe(with_hashtags)
    assert assign_rubro(videos, TAXONOMY).collect().height == 2


def test_each_hashtag_belongs_to_one_rubro():
    taxonomy = load_taxonomy(RUBROS).collect()
    repeated = taxonomy.filter(pl.col("hashtag").is_duplicated())["hashtag"].unique().to_list()
    assert repeated == []


def test_taxonomy_has_the_twelve_designed_rubros():
    assert len(yaml.safe_load(RUBROS.read_text(encoding="utf-8"))) == 12
