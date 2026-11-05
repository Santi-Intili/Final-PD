"""Funciones puras que convierten tablas agregadas en figuras de Plotly."""

from __future__ import annotations

import plotly.graph_objects as go
import polars as pl

BLUE = "#2a78d6"
BLUE_SOFT = "#b7d3f6"
GRAY = "#8a8983"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e6e5e0"
SURFACE = "#fcfcfb"
SEQUENTIAL = ["#eaf2fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#104281"]
WEEKDAYS = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]


def _layout(fig: go.Figure, height: int) -> go.Figure:
    return fig.update_layout(
        height=height,
        margin={"l": 8, "r": 16, "t": 12, "b": 8},
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={"color": TEXT_SECONDARY, "size": 13},
        hoverlabel={"bgcolor": "white", "font_color": TEXT},
    )


def ranked_bars(
    frame: pl.DataFrame,
    label: str,
    value: str,
    value_name: str,
    number_format: str = ",.0f",
    highlight: str | None = None,
) -> go.Figure:
    """Barras horizontales ordenadas, de un solo tono; resalta la categoría elegida."""
    ordered = frame.sort(value)
    labels = ordered[label].to_list()
    colors = [BLUE if highlight in (None, name) else BLUE_SOFT for name in labels]
    fig = go.Figure(
        go.Bar(
            x=ordered[value].to_list(),
            y=labels,
            orientation="h",
            marker={"color": colors, "cornerradius": 4},
            hovertemplate=f"<b>%{{y}}</b><br>{value_name}: %{{x:{number_format}}}<extra></extra>",
        )
    )
    fig.update_xaxes(title=value_name, gridcolor=GRID, zeroline=False, tickformat=number_format)
    fig.update_yaxes(showgrid=False, ticksuffix="  ")
    return _layout(fig, height=max(260, 34 * len(labels) + 70)).update_layout(bargap=0.3)


def rubro_vs_all(
    frame: pl.DataFrame, rubro: str, value: str, value_name: str, number_format: str
) -> go.Figure:
    """Evolución mensual del rubro frente a la mediana de todos los rubros."""
    selected = frame.filter(pl.col("rubro_label") == rubro).sort("month")
    others = frame.group_by("month").agg(pl.col(value).median()).sort("month")
    fig = go.Figure()
    for data, name, color, width in (
        (others, "Todos los rubros", GRAY, 2),
        (selected, rubro, BLUE, 3),
    ):
        fig.add_scatter(
            x=data["month"].to_list(),
            y=data[value].to_list(),
            name=name,
            mode="lines",
            line={"color": color, "width": width},
            hovertemplate=f"{name}: %{{y:{number_format}}}<extra></extra>",
        )
    fig.update_xaxes(showgrid=False, tickformat="%b %Y", hoverformat="%B %Y")
    fig.update_yaxes(title=value_name, gridcolor=GRID, zeroline=False, tickformat=number_format)
    return _layout(fig, height=340).update_layout(
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.08, "x": 0},
    )


def ordered_columns(
    labels: list[str], values: list[float | None], title: str, highlight: str
) -> go.Figure:
    """Columnas en su orden natural, como días u horas, con la mejor resaltada."""
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker={
                "color": [BLUE if label == highlight else BLUE_SOFT for label in labels],
                "cornerradius": 4,
            },
            hovertemplate="<b>%{x}</b><br>Interacción: %{y:.1%}<extra></extra>",
        )
    )
    fig.update_xaxes(showgrid=False, type="category")
    fig.update_yaxes(title=title, gridcolor=GRID, zeroline=False, tickformat=".0%", rangemode="tozero")
    return _layout(fig, height=300).update_layout(bargap=0.3)


def schedule_heatmap(frame: pl.DataFrame, value: str, value_name: str) -> go.Figure:
    """Mapa día-hora de una métrica, con los días en filas y las horas en columnas."""
    grid = [
        [
            next(iter(frame.filter((pl.col("dia") == day) & (pl.col("hora") == hour))[value]), None)
            for hour in range(24)
        ]
        for day in range(1, 8)
    ]
    fig = go.Figure(
        go.Heatmap(
            z=grid,
            x=[f"{hour:02d}" for hour in range(24)],
            y=WEEKDAYS,
            colorscale=SEQUENTIAL,
            xgap=2,
            ygap=2,
            colorbar={"title": value_name, "thickness": 10, "outlinewidth": 0},
            hovertemplate=f"%{{y}} %{{x}}:00<br>{value_name}: %{{z:.2%}}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Hora de publicación (Argentina)", showgrid=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, ticksuffix="  ")
    return _layout(fig, height=320)
