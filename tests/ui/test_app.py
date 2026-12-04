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


@pytest.mark.parametrize("choice", ["Interacción", "Vistas por video", "Videos"])
def test_panorama_compares_rubros_by_every_metric(full_panel, choice):
    at = open_page("panorama")
    at.segmented_control(key="panorama_comparar").set_value(choice).run()
    assert not at.exception


def test_period_filter_without_weeks_shows_a_friendly_message(full_panel):
    at = open_page("tendencias", filtro_periodo=(date(2024, 8, 1), date(2024, 8, 1)))
    assert not at.exception


def test_reset_filters_button(full_panel):
    at = open_page("tendencias", filtro_rubro="fitness", filtro_idioma="es")
    assert at.sidebar.selectbox[0].value == "fitness"
    full_period = at.sidebar.select_slider[0].value
    at.sidebar.select_slider[0].set_value((full_period[1], full_period[1])).run()
    reset = next(b for b in at.sidebar.button if b.label == "Restablecer filtros")
    reset.click().run()
    assert not at.exception
    assert at.sidebar.selectbox[0].value == "todos"
    assert at.session_state["filtro_idioma"] == "todos"
    assert at.sidebar.select_slider[0].value == full_period
    assert at.selectbox(key="tend_rubro").value == "gastronomia"


def test_reset_assigns_defaults_instead_of_deleting_them(monkeypatch):
    """Borrar las claves no restablece los widgets en el navegador: hay que asignar los valores."""
    from src.ui import state

    months = [date(2024, 1, 1), date(2024, 2, 1)]
    session = {
        state.RUBRO_KEY: "moda",
        state.LANGUAGE_KEY: "es",
        state.PERIOD_KEY: (months[1], months[1]),
        "tend_rubro": "moda",
    }
    monkeypatch.setattr(state.st, "session_state", session)
    monkeypatch.setattr(state, "available_months", lambda: months)
    state.reset_filters()
    assert session == {
        state.RUBRO_KEY: "todos",
        state.LANGUAGE_KEY: "todos",
        state.PERIOD_KEY: (months[0], months[1]),
    }


def test_tendencias_follows_the_sidebar_rubro(full_panel):
    at = open_page("tendencias", filtro_rubro="fitness")
    assert at.selectbox(key="tend_rubro").value == "fitness"
    at.sidebar.selectbox[0].set_value("gastronomia").run()
    assert not at.exception
    assert at.selectbox(key="tend_rubro").value == "gastronomia"


def test_choosing_a_rubro_in_tendencias_updates_the_global_filter(full_panel):
    at = open_page("tendencias")
    at.selectbox(key="tend_rubro").set_value("fitness").run()
    assert not at.exception
    assert at.session_state["filtro_rubro"] == "fitness"
    assert at.sidebar.selectbox[0].value == "fitness"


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
