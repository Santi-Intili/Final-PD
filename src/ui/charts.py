"""Plantilla única de Plotly y funciones puras que convierten tablas chicas en figuras.

- Paleta categórica de 8 tonos validada para daltonismo, asignada en orden fijo. Nunca se
  muestran más de cinco series de color a la vez; las comparaciones entre los 12 rubros usan un
  solo tono y resaltan el rubro elegido.
- `separators=",."` hace que Plotly escriba coma decimal y punto de miles en ejes y tooltips.
- Las fechas se escriben con números o con nombres de mes en español, nunca en inglés.
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import polars as pl

from src.ui.style import DAY_NAMES, MONTHS, format_month

# Paleta categórica (orden fijo, validada para daltonismo en pares adyacentes).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE = PALETTE[0]
BLUE_SOFT = "#b6d5f8"
GRAY = "#9c9b96"
GRAY_SOFT = "#d9d7d0"
TEXT = "#191919"
TEXT_SECONDARY = "#5f5e5a"
GRID = "#ebe9e3"
SURFACE = "#ffffff"
SEQUENTIAL = ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#0f4a96"]
GOOD, WARNING, CRITICAL = "#0aac23", "#fbb315", "#dc3c3d"
WEEKDAYS = [name[:3] for name in DAY_NAMES]

# Color de identidad de cada rubro: siempre acompaña a su nombre (punto, línea o barra rotulada),
# nunca es la única pista. Los cuatro últimos repiten tono en un paso más oscuro.
RUBRO_COLORS = {
    "belleza": "#ee7fac",
    "deportes": "#008a17",
    "educacion": "#6a4ce2",
    "finanzas": "#00b894",
    "fitness": "#f47230",
    "gastronomia": "#f2a600",
    "humor": "#257de0",
    "moda": "#ec4647",
    "musica": "#9a3d6c",
    "tecnologia": "#0f4a96",
    "viajes": "#00796a",
    "videojuegos": "#a3410f",
}

TEMPLATE = go.layout.Template(
    layout=go.Layout(
        font={"family": "Inter, sans-serif", "color": TEXT_SECONDARY, "size": 13},
        separators=",.",
        colorway=PALETTE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 8, "r": 16, "t": 16, "b": 8},
        hoverlabel={"bgcolor": "white", "bordercolor": GRID, "font": {"color": TEXT, "size": 13}},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0, "title": None},
        xaxis={"gridcolor": GRID, "zeroline": False, "linecolor": GRID, "ticks": "", "title": None},
        yaxis={"gridcolor": GRID, "zeroline": False, "linecolor": GRID, "ticks": "", "title": None},
        bargap=0.3,
        hovermode="closest",
    )
)
pio.templates["panel"] = TEMPLATE
pio.templates.default = "panel"

CONFIG = {"displayModeBar": False, "locale": "es"}


def _figure(height: int) -> go.Figure:
    return go.Figure(layout={"template": TEMPLATE, "height": height})


def rubro_color(rubro: str) -> str:
    return RUBRO_COLORS.get(rubro, BLUE)


def month_ticks(months: list) -> dict:
    """Marcas del eje de meses en español (Plotly escribiría los nombres en inglés)."""
    step = max(1, len(months) // 8)
    shown = months[::step]
    return {"tickvals": shown, "ticktext": [format_month(m) for m in shown]}


def ranked_bars(
    frame: pl.DataFrame,
    label: str,
    value: str,
    value_name: str,
    number_format: str = ",.0f",
    highlight: str | None = None,
    highlight_color: str = BLUE,
) -> go.Figure:
    """Barras horizontales ordenadas, de un solo tono; resalta la categoría elegida."""
    ordered = frame.sort(value)
    labels = ordered[label].to_list()
    colors = [highlight_color if highlight in (None, name) else BLUE_SOFT for name in labels]
    fig = _figure(max(240, 32 * len(labels) + 60))
    fig.add_bar(
        x=ordered[value].to_list(),
        y=labels,
        orientation="h",
        marker={"color": colors, "cornerradius": 4},
        hovertemplate=f"<b>%{{y}}</b><br>{value_name}: %{{x:{number_format}}}<extra></extra>",
    )
    fig.update_xaxes(tickformat=number_format)
    fig.update_yaxes(showgrid=False, ticksuffix="  ")
    return fig


def compare_lines(
    frame: pl.DataFrame,
    x: str,
    series: list[tuple[str, str, str]],
    value_name: str,
    number_format: str,
    height: int = 330,
) -> go.Figure:
    """Líneas de evolución mensual. `series` = [(columna, nombre, color)]; la primera, destacada."""
    fig = _figure(height)
    months = frame[x].to_list()
    for i, (column, name, color) in enumerate(series):
        fig.add_scatter(
            x=months,
            y=frame[column].to_list(),
            name=name,
            mode="lines",
            line={"color": color, "width": 3 if i == 0 else 2, "dash": "solid" if i == 0 else "dot"},
            hovertemplate=f"{name}: %{{y:{number_format}}}<extra></extra>",
            customdata=[format_month(m) for m in months],
        )
    fig.update_xaxes(showgrid=False, **month_ticks(months))
    fig.update_yaxes(tickformat=number_format, rangemode="tozero")
    fig.update_layout(hovermode="x unified", showlegend=len(series) > 1)
    fig.update_traces(xhoverformat="%m/%Y")
    return fig


def schedule_heatmap(frame: pl.DataFrame, value: str, value_name: str, best: tuple[int, int] | None = None) -> go.Figure:
    """Mapa día × hora de una métrica (días en filas, horas en columnas). Celdas sin datos, vacías."""
    lookup = {(d, h): v for d, h, v in frame.select("dia", "hora", value).iter_rows()}
    grid = [[lookup.get((day, hour)) for hour in range(24)] for day in range(1, 8)]
    fig = _figure(330)
    fig.add_heatmap(
        z=grid,
        x=[f"{hour:02d}" for hour in range(24)],
        y=WEEKDAYS,
        colorscale=[[i / (len(SEQUENTIAL) - 1), c] for i, c in enumerate(SEQUENTIAL)],
        xgap=2,
        ygap=2,
        colorbar={"title": {"text": value_name, "side": "right"}, "thickness": 10, "outlinewidth": 0, "tickformat": ".1%"},
        hovertemplate=f"%{{y}} %{{x}}:00 h<br>{value_name}: %{{z:.2%}}<extra></extra>",
        hoverongaps=False,
    )
    if best:
        day, hour = best
        fig.add_scatter(
            x=[f"{hour:02d}"],
            y=[WEEKDAYS[day - 1]],
            mode="markers",
            marker={"symbol": "star", "size": 16, "color": "white", "line": {"color": TEXT, "width": 1.5}},
            hoverinfo="skip",
            showlegend=False,
        )
    fig.update_xaxes(title="Hora de publicación (Argentina)", showgrid=False, type="category")
    fig.update_yaxes(autorange="reversed", showgrid=False, ticksuffix="  ", type="category")
    return fig


def share_lines(frame: pl.DataFrame, labels: dict[int, str], week_marker=None) -> go.Figure:
    """Participación semanal de los tópicos elegidos (máximo cinco, colores en orden fijo)."""
    fig = _figure(360)
    for i, (topic, label) in enumerate(labels.items()):
        part = frame.filter(pl.col("topic") == topic).sort("week")
        weeks = part["week"].to_list()
        fig.add_scatter(
            x=weeks,
            y=part["s"].to_list(),
            name=label,
            mode="lines",
            line={"color": PALETTE[i % len(PALETTE)], "width": 2},
            customdata=[[w.strftime("%d/%m/%Y"), n] for w, n in zip(weeks, part["n"].to_list(), strict=True)],
            hovertemplate=f"<b>{label}</b><br>Semana del %{{customdata[0]}}<br>"
            "Participación: %{y:.1%}<br>Videos: %{customdata[1]:,.0f}<extra></extra>",
        )
    if week_marker is not None:
        fig.add_vline(x=week_marker, line={"color": GRAY, "width": 1, "dash": "dash"})
    fig.update_yaxes(tickformat=".0%", rangemode="tozero", title="Participación en el rubro")
    fig.update_xaxes(showgrid=False, tickformat="%m/%Y")
    return fig


def gauge(probability: float, base: float, color: str) -> go.Figure:
    """Medidor de la probabilidad estimada, con la base del rubro marcada."""
    top = max(0.5, min(1.0, probability * 1.6), base * 3)
    fig = _figure(250)
    fig.add_indicator(
        mode="gauge+number",
        value=probability * 100,
        number={"suffix": " %", "valueformat": ".1f", "font": {"size": 44, "color": TEXT}},
        gauge={
            # Solo marcas interiores: Plotly recorta las etiquetas de los extremos del arco.
            "axis": {
                "range": [0, top * 100],
                "tickvals": list(range(10, int(top * 100), 10)),
                "ticksuffix": " %",
                "tickcolor": GRID,
                "tickformat": ".0f",
            },
            "bar": {"color": color, "thickness": 0.32},
            "bgcolor": "#f1f0ec",
            "borderwidth": 0,
            "threshold": {"line": {"color": TEXT, "width": 3}, "thickness": 0.85, "value": base * 100},
        },
    )
    fig.update_layout(margin={"l": 24, "r": 24, "t": 24, "b": 0})
    return fig


def whatif_line(
    x: list, y: list[float], current, base: float, x_title: str, tick_text: list[str] | None = None
) -> go.Figure:
    """Cómo cambia la probabilidad al mover una sola variable, con el valor actual marcado."""
    fig = _figure(280)
    fig.add_hline(
        y=base,
        line={"color": GRAY, "width": 1, "dash": "dot"},
        annotation_text="Promedio del rubro",
        annotation_position="top left",
        annotation_font={"color": TEXT_SECONDARY, "size": 11},
    )
    labels = tick_text or [str(v) for v in x]
    fig.add_scatter(
        x=x,
        y=y,
        mode="lines+markers",
        line={"color": BLUE, "width": 2},
        marker={"size": 6, "color": BLUE},
        customdata=labels,
        hovertemplate=f"{x_title}: %{{customdata}}<br>Probabilidad: %{{y:.1%}}<extra></extra>",
        showlegend=False,
    )
    if current in x:
        index = x.index(current)
        fig.add_scatter(
            x=[current],
            y=[y[index]],
            mode="markers",
            marker={"size": 13, "color": PALETTE[1], "line": {"color": "white", "width": 2}},
            hovertemplate="Tu elección: %{y:.1%}<extra></extra>",
            showlegend=False,
        )
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    fig.update_xaxes(title=x_title, showgrid=False)
    if tick_text:
        step = max(1, len(x) // 12)
        fig.update_xaxes(tickvals=x[::step], ticktext=tick_text[::step])
    return fig


def model_curves(frame: pl.DataFrame, x: str, y: str, x_title: str, y_title: str, reference=None) -> go.Figure:
    """Curvas ROC o PR de varios modelos (como máximo cinco), con la referencia del azar."""
    fig = _figure(380)
    if reference is not None:
        fig.add_scatter(
            x=reference[0],
            y=reference[1],
            name="Azar",
            mode="lines",
            line={"color": GRAY, "width": 1.5, "dash": "dash"},
            hoverinfo="skip",
        )
    for i, (name, part) in enumerate(frame.group_by("modelo", maintain_order=True)):
        fig.add_scatter(
            x=part[x].to_list(),
            y=part[y].to_list(),
            name=name[0],
            mode="lines",
            line={"color": PALETTE[i % len(PALETTE)], "width": 2.5 if "final" in name[0].lower() else 2},
            hovertemplate=f"<b>{name[0]}</b><br>{x_title}: %{{x:.1%}}<br>{y_title}: %{{y:.1%}}<extra></extra>",
        )
    fig.update_xaxes(title=x_title, tickformat=".0%", range=[0, 1])
    fig.update_yaxes(title=y_title, tickformat=".0%", range=[0, 1.02])
    return fig


def calibration_plot(frame: pl.DataFrame) -> go.Figure:
    """Probabilidad predicha frente a la frecuencia real, por decil."""
    fig = _figure(360)
    top = float(max(frame["prob_predicha"].max(), frame["frecuencia_real"].max())) * 1.1
    fig.add_scatter(
        x=[0, top], y=[0, top], name="Calibración perfecta", mode="lines",
        line={"color": GRAY, "dash": "dash", "width": 1.5}, hoverinfo="skip",
    )
    fig.add_scatter(
        x=frame["prob_predicha"].to_list(),
        y=frame["frecuencia_real"].to_list(),
        name="Modelo final",
        mode="lines+markers",
        line={"color": BLUE, "width": 2},
        marker={"size": 9, "color": BLUE, "line": {"color": "white", "width": 2}},
        hovertemplate="Predicho: %{x:.1%}<br>Real: %{y:.1%}<extra></extra>",
    )
    fig.update_xaxes(title="Probabilidad estimada", tickformat=".0%", range=[0, top])
    fig.update_yaxes(title="Proporción real de virales", tickformat=".0%", range=[0, top])
    return fig


def confusion_heatmap(confusion: dict[str, int]) -> go.Figure:
    """Matriz de confusión 2×2 con conteos y porcentajes del total."""
    total = sum(confusion.values())
    cells = [[confusion["vn"], confusion["fp"]], [confusion["fn"], confusion["vp"]]]
    text = [[f"{v:,.0f}".replace(",", ".") + f"<br>({v / total:.1%})".replace(".", ",") for v in row] for row in cells]
    fig = _figure(320)
    fig.add_heatmap(
        z=cells,
        x=["Predijo: no viral", "Predijo: viral"],
        y=["Real: no viral", "Real: viral"],
        text=text,
        texttemplate="%{text}",
        textfont={"size": 15},
        colorscale=[[0, SEQUENTIAL[0]], [1, SEQUENTIAL[4]]],
        showscale=False,
        xgap=3,
        ygap=3,
        hovertemplate="%{y} · %{x}<br>Videos: %{z:,.0f}<extra></extra>",
    )
    fig.update_yaxes(autorange="reversed", showgrid=False, type="category")
    fig.update_xaxes(showgrid=False, side="top", type="category")
    return fig


def diverging_bars(frame: pl.DataFrame, label: str, value: str, value_name: str) -> go.Figure:
    """Barras con signo: azul suma, rojo resta. El signo también va en la etiqueta."""
    ordered = frame.sort(value)
    values = ordered[value].to_list()
    fig = _figure(max(240, 28 * len(values) + 60))
    fig.add_bar(
        x=values,
        y=ordered[label].to_list(),
        orientation="h",
        marker={"color": [BLUE if v >= 0 else PALETTE[7] for v in values], "cornerradius": 4},
        hovertemplate=f"<b>%{{y}}</b><br>{value_name}: %{{x:+.2f}}<extra></extra>",
    )
    fig.add_vline(x=0, line={"color": TEXT_SECONDARY, "width": 1})
    fig.update_yaxes(showgrid=False, ticksuffix="  ", type="category")
    fig.update_xaxes(title=value_name)
    return fig


def month_name(index: int) -> str:
    return MONTHS[index - 1]
