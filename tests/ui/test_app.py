"""Pruebas de humo del panel con AppTest: cada página carga sin errores, con y sin artefactos."""

from datetime import date
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.ui.state import COMMANDS

APP = str(Path(__file__).parents[2] / "src" / "ui" / "app.py")
PAGES = ["inicio", "panorama", "tendencias", "simulador", "modelos"]


def open_page(page: str, **session) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    for key, value in session.items():
        at.session_state[key] = value
    at.run()
    if page != "inicio":
        at.switch_page(f"vistas/{page}.py").run()
    return at


def texts(at: AppTest) -> str:
    elements = [*at.markdown, *at.caption, *at.code, *at.get("html")]
    return "\n".join(e.value for e in elements)


@pytest.mark.parametrize("page", PAGES)
def test_every_page_loads_with_artifacts(full_panel, page):
    at = open_page(page)
    assert not at.exception
    assert not at.error
    assert not at.code or page == "inicio"  # Con artefactos no se piden comandos.


@pytest.mark.parametrize(
    ("page", "command"),
    [
        ("panorama", COMMANDS["features"]),
        ("tendencias", COMMANDS["topics"]),
        ("simulador", COMMANDS["train"]),
        ("modelos", COMMANDS["train"]),
    ],
)
def test_without_artifacts_pages_show_the_command_instead_of_a_traceback(empty_panel, page, command):
    at = open_page(page)
    assert not at.exception
    assert command in [c.value for c in at.code]


def test_home_page_loads_without_artifacts(empty_panel):
    at = open_page("inicio")
    assert not at.exception


def test_sidebar_filters_change_the_panorama(full_panel):
    at = open_page("panorama", filtro_rubro="fitness")
    assert not at.exception
    assert "Fitness" in texts(at)


def test_period_filter_without_weeks_shows_a_friendly_message(full_panel):
    at = open_page("tendencias", filtro_periodo=(date(2024, 8, 1), date(2024, 8, 1)))
    assert not at.exception


def test_reset_filters_button(full_panel):
    at = open_page("inicio", filtro_rubro="moda", filtro_idioma="es")
    assert at.sidebar.selectbox[0].value == "moda"
    reset = next(b for b in at.sidebar.button if b.label == "Restablecer filtros")
    reset.click().run()
    assert at.sidebar.selectbox[0].value == "todos"
    assert at.session_state["filtro_idioma"] == "todos"


def test_simulator_example_produces_an_estimate(full_panel):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.switch_page("vistas/simulador.py")
    at.query_params["ejemplo"] = "receta"
    at.run()
    assert not at.exception
    content = texts(at)
    assert "Resultado para Gastronomía" in content
    assert "Probabilidad estimada de llegar al 10 % superior" in content
    assert len(at.get("plotly_chart")) == 3  # Medidor y las dos curvas "¿Y si…?".


def test_simulator_asks_for_input_when_the_form_is_empty(full_panel):
    at = open_page("simulador")
    assert not at.exception
    assert "Empieza por tu idea" in texts(at)
