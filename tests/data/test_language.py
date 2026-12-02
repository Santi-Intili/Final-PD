import polars as pl
import pytest

from src.data.language import join_language, language_table, with_language


def detect(desc: str | None, hashtags: list[str] | None = None) -> str:
    lf = pl.LazyFrame(
        {"id": [1], "desc": [desc], "hashtags": [hashtags or []]},
        schema={"id": pl.Int64, "desc": pl.String, "hashtags": pl.List(pl.String)},
    )
    return with_language(lf).collect()["idioma"].item()


@pytest.mark.parametrize(
    "desc",
    [
        "La mejor receta para la cena de hoy",
        "Cuando tu mamá te dice que no hay comida en casa 😂",
        "Qué opinan de esto?",
    ],
)
def test_spanish_texts(desc):
    assert detect(desc) == "es"


@pytest.mark.parametrize(
    "desc",
    [
        "This is the best recipe for a quick dinner",
        "When your mom says there is food at home 😂",
        "What do you think about it?",
    ],
)
def test_english_texts(desc):
    assert detect(desc) == "en"


@pytest.mark.parametrize("desc", [None, "", "🔥🔥🔥", "오늘의 브이로그", "#fyp #xyzbca"])
def test_without_evidence_is_other(desc):
    assert detect(desc) == "otro"


def test_case_and_accents_do_not_matter():
    assert detect("ESTO ES LO QUE PASA CUANDO") == "es"


def test_hashtags_count_as_text():
    assert detect("😂😂", ["parati", "humor"]) == "es"
    assert detect("😂😂", ["funny", "recipe"]) == "en"


def test_words_inside_other_words_do_not_match():
    # "the" dentro de "theater" o "de" dentro de "dentist" no son palabras sueltas.
    assert detect("theater dentist") == "otro"


def test_tie_is_other():
    assert detect("the de") == "otro"


def test_language_table_has_one_row_per_id_and_joins_back():
    videos = pl.LazyFrame(
        {
            "id": [1, 2, 3],
            "desc": ["the best day", "el mejor día", None],
            "hashtags": [[], [], None],
            "play_count": [10, 20, 30],
        },
        schema_overrides={"hashtags": pl.List(pl.String)},
    )
    table = language_table(videos)
    assert table.collect_schema().names() == ["id", "idioma"]
    joined = join_language(videos, table.filter(pl.col("id") != 3)).collect().sort("id")
    assert joined["idioma"].to_list() == ["en", "es", "otro"]
    assert joined.height == 3
