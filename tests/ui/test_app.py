"""Pruebas de humo: el panel no debe romperse aunque el pipeline no haya corrido."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

UI = Path(__file__).parents[2] / "src" / "ui"


@pytest.mark.parametrize("script", ["app.py", "pages/1_Panorama.py"])
def test_page_explains_what_to_do_without_data(monkeypatch, tmp_path, script):
    monkeypatch.setenv("FINAL_PD_HOME", str(tmp_path))
    page = AppTest.from_file(str(UI / script), default_timeout=30).run()
    assert not page.exception
    assert "Todavía no hay datos procesados." in page.warning[0].value
