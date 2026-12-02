"""Instalaciones para las pruebas del panel: una completa (sintética) y una vacía."""

import os
from pathlib import Path

import pytest

from src.config import HOME_VARIABLE
from tests.ui.synthetic import build_home


@pytest.fixture(scope="session")
def synthetic_home(tmp_path_factory) -> Path:
    """Corre el pipeline real sobre videos sintéticos, una sola vez por sesión (unos 5 s)."""
    home = tmp_path_factory.mktemp("instalacion")
    previous = os.environ.get(HOME_VARIABLE)
    os.environ[HOME_VARIABLE] = str(home)
    try:
        build_home(home)
    finally:
        if previous is None:
            os.environ.pop(HOME_VARIABLE)
        else:
            os.environ[HOME_VARIABLE] = previous
    return home


@pytest.fixture
def full_panel(synthetic_home, monkeypatch) -> Path:
    monkeypatch.setenv(HOME_VARIABLE, str(synthetic_home))
    return synthetic_home


@pytest.fixture
def empty_panel(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv(HOME_VARIABLE, str(tmp_path))
    return tmp_path
