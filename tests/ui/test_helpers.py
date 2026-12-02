"""Formato argentino, conclusiones automáticas y lógica del simulador (sin Streamlit)."""

from datetime import UTC, date, datetime

import numpy as np
import polars as pl
import pytest

from src.config import load_config
from src.data.taxonomy import load_taxonomy
from src.ui import insights, simulator
from src.ui.style import (
    expr_count,
    expr_percent,
    format_change,
    format_count,
    format_decimal,
    format_month,
    format_percent,
    format_pp,
)

# Formato argentino: punto para miles y coma para decimales.


@pytest.mark.parametrize(
    ("value", "expected"), [(1_447_906, "1.447.906"), (0, "0"), (None, "–"), (999.6, "1.000")]
)
def test_counts_use_dots_for_thousands(value, expected):
    assert format_count(value) == expected


def test_decimals_and_percentages_use_commas():
    assert format_decimal(1234.567) == "1.234,57"
    assert format_percent(0.0863) == "8,6 %"
    assert format_pp(-0.016).endswith("1,6 pp") and not format_pp(-0.016).startswith("+")
    assert format_pp(0.011) == "+1,1 pp"


def test_change_against_a_reference():
    assert format_change(1.1, 1.0) == "+10 % vs. promedio"
    assert format_change(None, 1.0) is None


def test_month_names_are_in_spanish():
    assert format_month(date(2025, 5, 1)) == "may 2025"


def test_polars_expressions_match_the_python_formatters():
    frame = pl.DataFrame({"n": [1_447_906, 12, None], "p": [0.0863, 0.5, None]})
    out = frame.select(expr_count(pl.col("n")).alias("n"), expr_percent(pl.col("p")).alias("p"))
    assert out["n"].to_list() == ["1.447.906", "12", "–"]
    assert out["p"].to_list() == ["8,6 %", "50,0 %", "–"]


# Conclusiones automáticas


def months(values: list[float]) -> pl.DataFrame:
    return pl.DataFrame({"month": [date(2025, m, 1) for m in range(1, len(values) + 1)], "videos": [float(v) for v in values]})


def test_monthly_growth_compares_the_last_two_months():
    text = insights.monthly_growth(months([100, 110]), "Humor")
    assert "**Humor** creció **10 %**" in text and "feb 2025 frente a ene 2025" in text


def test_monthly_growth_needs_two_months_and_reports_stability():
    assert insights.monthly_growth(months([100]), "Humor") is None
    assert "se mantuvo estable" in insights.monthly_growth(months([100, 100.5]), "Humor")


def test_versus_average():
    assert "1,3×" in insights.versus_average("Fitness", 0.13, 0.10, "interacción típica")
    assert "en línea" in insights.versus_average("Fitness", 0.101, 0.10, "interacción típica")
    assert insights.versus_average("Fitness", None, 0.10, "interacción típica") is None


def test_best_slot_and_its_text():
    slots = pl.DataFrame({"dia": [1, 6], "hora": [4, 19], "er_mediana": [0.093, 0.08]})
    assert insights.best_slot(slots) == (1, 4, 0.093)
    text = insights.best_slot_text("Humor", (1, 4, 0.093), 0.0863)
    assert "lunes a las 04 h" in text and "9,3 %" in text


def test_emerging_text_with_and_without_topics():
    assert "no hay temas emergentes" in insights.emerging_text("Moda", pl.DataFrame())
    topics = pl.DataFrame({"etiqueta": ["eras · tour", "otro"], "z": [18.5, 2.1], "s_media": [0.01, 0.02], "s": [0.2, 0.03]})
    text = insights.emerging_text("Música", topics)
    assert "**eras · tour**" in text and "1 tema más" in text


# Simulador


def test_hashtags_are_parsed_without_duplicates():
    assert simulator.parse_hashtags("#Receta, tacos  #receta;#FYP") == ["receta", "tacos", "fyp"]


def test_rubro_is_detected_with_the_pipeline_taxonomy():
    taxonomy = load_taxonomy(load_config().rubros_path)
    assert simulator.detect_rubro(["recetas", "tacos"], taxonomy) == "gastronomia"
    assert simulator.detect_rubro([], taxonomy) is None


def test_argentine_time_is_converted_to_utc():
    # Lunes 22 h en Argentina (UTC−3) es martes 1 h en UTC.
    assert simulator.created_at(1, 22) == datetime(2025, 3, 4, 1, tzinfo=UTC)


@pytest.mark.parametrize(("probability", "kind"), [(0.16, "alto"), (0.10, "medio"), (0.05, "bajo")])
def test_traffic_light_is_relative_to_the_rubro_base(probability, kind):
    assert simulator.level(probability, 0.10)[0] == kind


def test_simulation_makes_one_batch_and_recommends_a_better_hour(monkeypatch):
    calls = []

    def fake_predict(model, drafts):
        calls.append(len(drafts))
        return np.array([0.05 + d.hour / 1000 + 0.01 * len(d.hashtags) for d in drafts])

    monkeypatch.setattr(simulator, "predict", fake_predict)
    draft = simulator.Draft("receta", ("tacos",), "gastronomia", 30, 1, 2, False, False)
    result = simulator.simulate(model=None, draft=draft)
    assert len(calls) == 1
    assert len(result.hours) == 24 and result.hours[23] > result.hours[0]
    assert result.probability == pytest.approx(0.05 + 0.002 + 0.01)
    assert any("23 h" in tip for tip in result.recommendations)
    hashtag = next(f for f in result.factors if "#tacos" in f.text)
    assert hashtag.effect == pytest.approx(0.01)
    assert simulator.describe_factor(hashtag) == "El hashtag **#tacos** suma 1,0 pp"


def test_examples_are_complete_drafts():
    fields = {"desc", "hashtags", "duration", "day", "hour"}
    assert len(simulator.EXAMPLES) >= 2
    for example in simulator.EXAMPLES.values():
        assert fields <= set(example)
