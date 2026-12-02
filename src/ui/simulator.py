"""Lógica del simulador, sin Streamlit: arma la fila del formulario y consulta el modelo.

El formulario se convierte en un `LazyFrame` con las mismas columnas crudas que el dataset y
pasa por las mismas funciones de Polars que el entrenamiento (`with_language`,
`with_content_features`, `model_frame`). Después, el `Pipeline` guardado aplica exactamente el
mismo preprocesamiento de scikit-learn. Los factores y el "¿Y si…?" se calculan cambiando una
sola variable por vez y volviendo a consultar el modelo, en un único lote.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from src.data.language import with_language
from src.data.taxonomy import assign_rubro
from src.features.content import model_frame, with_content_features
from src.ui.style import DAY_NAMES, format_hour, format_percent, format_pp

ARGENTINA_UTC_OFFSET = timedelta(hours=-3)
REFERENCE_MONDAY = date(2025, 3, 3)  # Una semana del período de prueba; solo importan día y hora.
DURATIONS = list(range(5, 185, 5))
MIN_GAIN = 0.003  # Diferencias menores a 0,3 pp no se recomiendan: son ruido.


@dataclass(frozen=True)
class Draft:
    """Lo que el creador completa en el formulario. `day` va de 1 (lunes) a 7; hora argentina."""

    desc: str
    hashtags: tuple[str, ...]
    rubro: str
    duration: int
    day: int
    hour: int
    music_original: bool
    verified: bool


def parse_hashtags(text: str) -> list[str]:
    """"#Receta, tacos  #fyp" → ["receta", "tacos", "fyp"], sin repetir y en orden."""
    tags = [t.lower() for t in re.split(r"[\s,;]+", text.replace("#", " ")) if t.strip()]
    return list(dict.fromkeys(tags))


def detect_rubro(hashtags: list[str], taxonomy: pl.LazyFrame) -> str | None:
    """Rubro según la taxonomía, con la misma regla que el pipeline (`assign_rubro`)."""
    if not hashtags:
        return None
    row = pl.LazyFrame({"id": [0], "hashtags": [hashtags]}, schema={"id": pl.Int64, "hashtags": pl.List(pl.String)})
    return assign_rubro(row, taxonomy).collect()["rubro"].item()


def created_at(day: int, hour: int) -> datetime:
    """Fecha de referencia en UTC para un día de la semana y una hora argentinos."""
    local = datetime.combine(REFERENCE_MONDAY + timedelta(days=day - 1), datetime.min.time()) + timedelta(hours=hour)
    return (local - ARGENTINA_UTC_OFFSET).replace(tzinfo=UTC)


def raw_frame(drafts: list[Draft]) -> pl.LazyFrame:
    """Filas con las columnas crudas del dataset, más el idioma detectado del texto."""
    return pl.LazyFrame(
        {
            "desc": [d.desc for d in drafts],
            "hashtags": [list(d.hashtags) for d in drafts],
            "duration": [d.duration for d in drafts],
            "music_original": ["t" if d.music_original else "f" for d in drafts],
            "user_verified": ["t" if d.verified else "f" for d in drafts],
            "created_at": [created_at(d.day, d.hour) for d in drafts],
            "rubro": [d.rubro for d in drafts],
        },
        schema={
            "desc": pl.String,
            "hashtags": pl.List(pl.String),
            "duration": pl.Int64,
            "music_original": pl.String,
            "user_verified": pl.String,
            "created_at": pl.Datetime("us", "UTC"),
            "rubro": pl.String,
        },
    ).pipe(with_language)


def features(drafts: list[Draft]) -> pl.DataFrame:
    return raw_frame(drafts).pipe(with_content_features).pipe(model_frame).collect()


def predict(model: Any, drafts: list[Draft]) -> np.ndarray:
    return model.predict_proba(features(drafts))[:, 1]


def language_of(draft: Draft) -> str:
    return raw_frame([draft]).select("idioma").collect().item()


@dataclass(frozen=True)
class Factor:
    text: str
    effect: float  # Probabilidad actual menos la probabilidad sin el factor.


@dataclass(frozen=True)
class Simulation:
    probability: float
    hours: list[float]  # Probabilidad para cada hora argentina, de 0 a 23.
    durations: list[float]  # Probabilidad para cada valor de DURATIONS.
    days: list[float]  # Probabilidad para cada día, de lunes a domingo.
    factors: list[Factor]
    recommendations: list[str]


def _variants(draft: Draft) -> dict[str, list[Draft]]:
    """Todas las variantes que se consultan al modelo, agrupadas por propósito."""
    return {
        "actual": [draft],
        "horas": [replace(draft, hour=h) for h in range(24)],
        "duraciones": [replace(draft, duration=d) for d in DURATIONS],
        "dias": [replace(draft, day=d) for d in range(1, 8)],
        "sin_hashtag": [
            replace(draft, hashtags=tuple(t for t in draft.hashtags if t != tag)) for tag in draft.hashtags
        ],
        "sin_descripcion": [replace(draft, desc="")] if draft.desc.strip() else [],
        "musica": [replace(draft, music_original=not draft.music_original)],
        "verificada": [replace(draft, verified=not draft.verified)],
    }


def simulate(model: Any, draft: Draft, typical_duration: float = 30) -> Simulation:
    """Probabilidad, curvas "¿Y si…?", factores y recomendaciones, con una sola predicción en lote."""
    groups = _variants(draft)
    batch = [d for drafts in groups.values() for d in drafts]
    proba = iter(predict(model, batch).tolist())
    result = {name: [next(proba) for _ in drafts] for name, drafts in groups.items()}
    p = result["actual"][0]

    factors = [
        Factor(f"El hashtag **#{tag}**", p - without)
        for tag, without in zip(draft.hashtags, result["sin_hashtag"], strict=True)
    ]
    if result["sin_descripcion"]:
        factors.append(Factor("Tu **descripción**", p - result["sin_descripcion"][0]))
    factors += [
        Factor(f"Publicar a las **{format_hour(draft.hour)}**", p - float(np.mean(result["horas"]))),
        Factor(f"Publicar el **{_day_name(draft.day).lower()}**", p - float(np.mean(result["dias"]))),
        Factor(
            f"La duración de **{draft.duration} s**",
            p - float(np.interp(typical_duration, DURATIONS, result["duraciones"])),
        ),
        Factor(
            "Usar **música original**" if draft.music_original else "Usar **música de otros**",
            p - result["musica"][0],
        ),
        Factor(
            "Tener la **cuenta verificada**" if draft.verified else "Tener la **cuenta sin verificar**",
            p - result["verificada"][0],
        ),
    ]
    factors.sort(key=lambda f: f.effect, reverse=True)
    return Simulation(
        probability=p,
        hours=result["horas"],
        durations=result["duraciones"],
        days=result["dias"],
        factors=factors,
        recommendations=_recommendations(draft, p, result),
    )


def _day_name(day: int) -> str:
    return DAY_NAMES[day - 1]


def _recommendations(draft: Draft, p: float, result: dict[str, list[float]]) -> list[str]:
    tips: list[tuple[float, str]] = []
    best_hour = int(np.argmax(result["horas"]))
    if result["horas"][best_hour] - p >= MIN_GAIN:
        tips.append(
            (
                result["horas"][best_hour] - p,
                (
                    f"Publicar a las **{best_hour} h** sube la estimación a "
                    f"**{format_percent(result['horas'][best_hour])}**."
                ),
            )
        )
    best_day = int(np.argmax(result["dias"]))
    if result["dias"][best_day] - p >= MIN_GAIN:
        tips.append(
            (
                result["dias"][best_day] - p,
                (
                    f"Publicar el **{_day_name(best_day + 1).lower()}** sube la estimación a "
                    f"**{format_percent(result['dias'][best_day])}**."
                ),
            )
        )
    best_duration = int(np.argmax(result["duraciones"]))
    if result["duraciones"][best_duration] - p >= MIN_GAIN:
        tips.append(
            (
                result["duraciones"][best_duration] - p,
                (
                    f"Un video de **{DURATIONS[best_duration]} s** sube la estimación a "
                    f"**{format_percent(result['duraciones'][best_duration])}**."
                ),
            )
        )
    if result["musica"][0] - p >= MIN_GAIN:
        change = "con música original" if not draft.music_original else "con música de otros"
        tips.append(
            (result["musica"][0] - p, f"Publicarlo **{change}** la lleva a **{format_percent(result['musica'][0])}**.")
        )
    for tag, without in zip(draft.hashtags, result["sin_hashtag"], strict=True):
        if without - p >= MIN_GAIN:
            tips.append((without - p, f"Quitar **#{tag}** sube la estimación a **{format_percent(without)}**."))
    return [text for _, text in sorted(tips, reverse=True)[:4]]


def level(probability: float, base: float) -> tuple[str, str]:
    """Semáforo relativo a la base del rubro: ("alto" | "medio" | "bajo", texto)."""
    ratio = probability / base if base else 1.0
    if ratio >= 1.5:
        return "alto", "Potencial alto"
    if ratio >= 0.8:
        return "medio", "Potencial medio"
    return "bajo", "Potencial bajo"


def describe_factor(factor: Factor) -> str:
    verb = "suma" if factor.effect > 0 else "resta"
    return f"{factor.text} {verb} {format_pp(abs(factor.effect), signed=False)}"


EXAMPLES: dict[str, dict] = {
    "🌮 Receta casera": {
        "desc": "Birria casera en 10 minutos 🌮🔥 ¿La probaste alguna vez? Guardala para el finde",
        "hashtags": "birria recetas comidamexicana tacos recetasfaciles",
        "duration": 45,
        "day": 6,
        "hour": 19,
        "music_original": False,
        "verified": False,
    },
    "💪 Rutina en casa": {
        "desc": "3 exercises to grow your glutes at home 💪 save this for your next workout!",
        "hashtags": "fitness gymtok workout glutes homeworkout",
        "duration": 25,
        "day": 1,
        "hour": 18,
        "music_original": True,
        "verified": False,
    },
    "📱 Truco de iPhone": {
        "desc": "iPhone hidden features you didn't know about 🤯 part 3",
        "hashtags": "iphone iphonetricks tech ios apple",
        "duration": 40,
        "day": 4,
        "hour": 21,
        "music_original": True,
        "verified": True,
    },
}
