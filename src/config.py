"""Carga la configuración del pipeline y resuelve las rutas de cada máquina."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
HOME_VARIABLE = "FINAL_PD_HOME"


def _home_from_dotenv(dotenv: Path) -> str | None:
    if not dotenv.is_file():
        return None
    for line in dotenv.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key.strip() == HOME_VARIABLE:
            return value.strip().strip("\"'") or None
    return None


def resolve_home(repo_root: Path = REPO_ROOT) -> Path:
    """Prioridad: variable de entorno, archivo .env y, por último, la raíz del repositorio."""
    home = os.environ.get(HOME_VARIABLE) or _home_from_dotenv(repo_root / ".env")
    return Path(home) if home else repo_root


@dataclass(frozen=True)
class Config:
    raw: Path
    interim: Path
    processed: Path
    artifacts: Path
    params: dict[str, Any]

    @property
    def rubros_path(self) -> Path:
        return REPO_ROOT / "config" / "rubros.yaml"


def load_config(path: Path = REPO_ROOT / "config" / "pipeline.yaml") -> Config:
    params = yaml.safe_load(path.read_text(encoding="utf-8"))
    home = resolve_home()
    paths = {name: home / relative for name, relative in params["paths"].items()}
    return Config(**paths, params=params)
