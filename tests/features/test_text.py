from datetime import UTC, datetime

import polars as pl

from src.features.text import model_text, seed_table, topic_documents, with_topic_tokens

SEEDS = seed_table(
    pl.LazyFrame({"hashtag": ["food", "recipe", "gym"], "rubro": ["gastro", "gastro", "fitness"]})
)
GENERIC = ["fyp", "viral"]


def frame(desc: str | None, hashtags: list[str], rubro: str = "gastro") -> pl.LazyFrame:
    return pl.LazyFrame(
        {
            "id": [1],
            "rubro": [rubro],
            "created_at": [datetime(2025, 1, 1, tzinfo=UTC)],
            "desc": [desc],
            "hashtags": [hashtags],
        },
        schema_overrides={"hashtags": pl.List(pl.String)},
    )


def tokens(desc: str | None, hashtags: list[str], rubro: str = "gastro") -> list[str]:
    result = with_topic_tokens(frame(desc, hashtags, rubro), GENERIC, SEEDS).collect()
    return sorted(result["tokens"][0].to_list())


def test_lowercases_and_drops_urls_mentions_and_stopwords():
    desc = "The BEST Tacos in town https://x.co/abc @chef_juan"
    assert tokens(desc, []) == ["best", "tacos", "town"]


def test_hashtags_come_from_their_list_without_generic_ones():
    assert tokens("tacos #fyp #tacos", ["fyp", "tacos", "birria", "fypシ゚viral"]) == [
        "birria",
        "tacos",
    ]


def test_only_seeds_of_the_own_rubro_are_removed():
    assert tokens("", ["food", "gym", "birria"], rubro="gastro") == ["birria", "gym"]
    assert tokens("", ["food", "gym", "birria"], rubro="fitness") == ["birria", "food"]


def test_contractions_do_not_leave_fragments():
    assert tokens("we're trying what's new", []) == ["trying"]


def test_spanish_stopwords_are_removed():
    assert tokens("La mejor receta de tacos para la cena", []) == ["cena", "mejor", "receta", "tacos"]


def test_documents_with_few_useful_tokens_are_dropped():
    lf = pl.concat(
        [
            frame("tacos al pastor", ["birria"]).with_columns(id=pl.lit(1)),
            frame("the best #fyp", ["fyp", "food"]).with_columns(id=pl.lit(2)),
            frame(None, []).with_columns(id=pl.lit(3)),
        ]
    )
    docs = topic_documents(lf, GENERIC, SEEDS, min_tokens=3).collect()
    assert docs["id"].to_list() == [1]
    assert docs["texto"][0] == "birria pastor tacos"


def test_model_text_keeps_every_hashtag_and_drops_urls():
    lf = frame("Mirá esto https://x.co @ana #fyp", ["fyp", "tacos"])
    assert lf.select(model_text()).collect().item() == "mirá esto fyp tacos"
