"""Conclusiones automáticas en lenguaje natural, a partir de tablas chicas. Sin Streamlit."""

from __future__ import annotations

import polars as pl

from src.ui.style import DAY_NAMES, format_month, format_percent, format_ratio


def monthly_growth(frame: pl.DataFrame, label: str, value: str = "videos", noun: str = "videos") -> str | None:
    """Compara el último mes completo con el anterior: "Gastronomía creció 12 % en videos…"."""
    ordered = frame.sort("month").filter(pl.col(value).is_not_null())
    if ordered.height < 2:
        return None
    previous, last = ordered.row(-2, named=True), ordered.row(-1, named=True)
    if not previous[value]:
        return None
    change = last[value] / previous[value] - 1
    if abs(change) < 0.01:
        return (
            f"**{label}** se mantuvo estable en {noun} entre {format_month(previous['month'])} "
            f"y {format_month(last['month'])}."
        )
    verb = "creció" if change > 0 else "cayó"
    return (
        f"**{label}** {verb} **{format_percent(abs(change), 0)}** en {noun} en "
        f"{format_month(last['month'])} frente a {format_month(previous['month'])}."
    )


def versus_average(label: str, value: float | None, average: float | None, noun: str) -> str | None:
    """"La interacción típica de Fitness es 1,3× la del promedio de los rubros"."""
    if not value or not average:
        return None
    ratio = value / average
    if 0.95 <= ratio <= 1.05:
        return f"La {noun} de **{label}** está en línea con el promedio de todos los rubros."
    comparison = "mayor" if ratio > 1 else "menor"
    return (
        f"La {noun} de **{label}** es **{format_ratio(ratio)}** la del promedio de todos los "
        f"rubros: {comparison} que la media."
    )


def best_slot(slots: pl.DataFrame, value: str = "er_mediana") -> tuple[int, int, float] | None:
    """Mejor combinación de día y hora: (día 1-7, hora, valor)."""
    if slots.is_empty():
        return None
    row = slots.sort(value, descending=True).row(0, named=True)
    return row["dia"], row["hora"], row[value]


def best_slot_text(label: str, slot: tuple[int, int, float], typical: float) -> str:
    day, hour, value = slot
    ratio = value / typical if typical else None
    extra = f", {format_ratio(ratio)} la interacción típica del rubro" if ratio else ""
    return (
        f"En **{label}**, los videos publicados los **{DAY_NAMES[day - 1].lower()} a las "
        f"{hour:02d} h** (Argentina) lograron la mejor interacción: **{format_percent(value)}**"
        f"{extra}. Es un patrón histórico, no una garantía."
    )


def emerging_text(rubro: str, topics: pl.DataFrame) -> str:
    """Resumen de los temas emergentes de una semana (ya filtrados)."""
    if topics.is_empty():
        return f"Esta semana no hay temas emergentes en **{rubro}**: la conversación se mantuvo estable."
    top = topics.sort("z", descending=True).row(0, named=True)
    others = topics.height - 1
    tail = f" y {others} tema{'s' if others > 1 else ''} más" if others else ""
    return (
        f"🔥 **{top['etiqueta']}** es el tema que más creció en {rubro}: pasó de "
        f"{format_percent(top['s_media'])} a **{format_percent(top['s'])}** de los videos del rubro{tail}."
    )
