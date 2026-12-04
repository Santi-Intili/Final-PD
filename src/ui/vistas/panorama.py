"""Panorama de un rubro: indicadores, evolución, mejor horario, hashtags y comparación."""

import polars as pl
import streamlit as st

from src.ui import charts, insights, state
from src.ui.charts import WEEKDAYS
from src.ui.schedule import to_local_time
from src.ui.style import (
    empty_state,
    format_change,
    format_count,
    format_percent,
    insight,
    kpi,
    page_header,
    section,
)

MIN_VIDEOS_PER_SLOT = 30
ALL = state.ALL

filters = state.current_filters()
page_header(
    f"Panorama · {filters.rubro_label}",
    "Cómo le va al rubro elegido frente al resto: cuántos videos se publican, cuánto alcance "
    "logran, cuánta interacción generan y cuándo conviene publicar.",
    eyebrow="Panorama",
)

if not state.tables_ready():
    empty_state(
        "Todavía no hay datos procesados",
        "El panorama se arma con tablas que resume el pipeline.",
        state.COMMANDS["features"],
    )
    st.stop()


def weighted(frame: pl.DataFrame, column: str) -> float | None:
    """Promedio de medianas mensuales, ponderado por la cantidad de videos de cada mes."""
    total = frame["videos"].sum()
    return (frame[column] * frame["videos"]).sum() / total if total else None


with st.spinner("Cargando indicadores…"):
    monthly = state.table("agg_rubro_mes").filter(
        (pl.col("idioma") == filters.idioma)
        & pl.col("month").dt.date().is_between(filters.start, filters.end)
    )
selected = monthly.filter(pl.col("rubro") == filters.rubro).sort("month")
everyone = monthly.filter(pl.col("rubro") == ALL).sort("month")

if selected.is_empty() or selected["videos"].sum() == 0:
    empty_state(
        "No hay videos para esta combinación de filtros",
        "Prueba con otro idioma, otro rubro o un período más amplio. También puedes usar "
        "**Restablecer filtros** en la barra lateral.",
        icon="🔎",
    )
    st.stop()

videos = selected["videos"].sum()
interaction, interaction_all = weighted(selected, "er_mediana"), weighted(everyone, "er_mediana")
views, views_all = weighted(selected, "vistas_mediana"), weighted(everyone, "vistas_mediana")
compare = not filters.all_rubros

columns = st.columns(4)
kpi(
    columns[0],
    "Videos analizados",
    format_count(videos),
    f"{format_percent(videos / everyone['videos'].sum())} del total" if compare else None,
    help="Videos del rubro, el idioma y el período elegidos.",
    delta_color="off",
)
kpi(
    columns[1],
    "Interacción típica",
    format_percent(interaction, 2),
    format_change(interaction, interaction_all) if compare else None,
    help="Mediana de interacciones ponderadas por vista: likes ×1, comentarios ×2, compartidos y "
    "guardados ×3. Mide cuánto responde la audiencia a lo que ve.",
)
kpi(
    columns[2],
    "Vistas por video",
    format_count(views),
    format_change(views, views_all) if compare else None,
    help="Mediana de vistas por video: la mitad de los videos tiene más y la otra mitad, menos.",
)
total_views = selected["vistas"].sum()
kpi(
    columns[3],
    "Vistas totales (millones)" if total_views >= 1e6 else "Vistas totales",
    format_count(total_views / 1e6) if total_views >= 1e6 else format_count(total_views),
    help="Suma de vistas de todos los videos del filtro.",
)

if text := insights.monthly_growth(
    selected.filter(pl.col("videos") >= 100), filters.rubro_label, "er_mediana", "interacción típica"
):
    insight(text, icon="📈")
if compare and (
    text := insights.versus_average(filters.rubro_label, interaction, interaction_all, "interacción típica")
):
    insight(text, icon="⚖️")

# Evolución mensual
section("Evolución mensual", "Cada punto es un mes de publicación.")
METRICS = {
    "Interacción": ("er_mediana", "Interacción típica", ".1%"),
    "Vistas por video": ("vistas_mediana", "Vistas por video", ",.0f"),
    "Videos": ("videos", "Videos publicados", ",.0f"),
}
choice = st.segmented_control("Métrica", list(METRICS), default="Interacción", key="panorama_metrica")
column, name, number_format = METRICS[choice or "Interacción"]
color = charts.rubro_color(filters.rubro) if compare else charts.BLUE
trend = selected.select("month", pl.col(column).alias("rubro")).join(
    everyone.select("month", pl.col(column).alias("todos")), on="month", how="left"
)
series = [("rubro", filters.rubro_label, color)]
if compare and column != "videos":
    series.append(("todos", "Todos los rubros", charts.GRAY))
st.plotly_chart(
    charts.compare_lines(trend, "month", series, name, number_format),
    width="stretch",
    config=charts.CONFIG,
)

# Cuándo publicar
section(
    "¿Cuándo publicar?",
    "Interacción típica según el día y la hora de publicación, en hora argentina. "
    "Las celdas vacías tienen menos de 30 videos.",
)
slots = (
    state.table("agg_horarios")
    .filter(
        (pl.col("rubro") == filters.rubro)
        & (pl.col("idioma") == filters.idioma)
        & (pl.col("videos") >= MIN_VIDEOS_PER_SLOT)
    )
    .pipe(to_local_time)
)
if slots.is_empty():
    st.info("Este filtro no tiene suficientes videos por franja horaria.", icon=":material/info:")
else:
    best = insights.best_slot(slots)
    left, right = st.columns([3, 1])
    left.plotly_chart(
        charts.schedule_heatmap(slots, "er_mediana", "Interacción", best[:2]),
        width="stretch",
        config=charts.CONFIG,
    )
    with right:
        kpi(st, "Mejor día y hora", f"{WEEKDAYS[best[0] - 1]} · {best[1]} h", help="Franja con mayor interacción típica (marcada con ★).")
        by_hour = slots.group_by("hora").agg(
            ((pl.col("er_mediana") * pl.col("videos")).sum() / pl.col("videos").sum()).alias("er")
        ).sort("er", descending=True)
        kpi(st, "Mejor hora en general", f"{by_hour['hora'][0]} h", help="Promediando todos los días de la semana.")
    insight(insights.best_slot_text(filters.rubro_label, best, interaction or 0), icon="⏰")

# Hashtags
section("Hashtags más usados", "Sin hashtags genéricos como #fyp o #viral. Considera todo el período.")
tags = (
    state.table("agg_hashtags")
    .filter((pl.col("rubro") == filters.rubro) & (pl.col("idioma") == filters.idioma))
    .sort("videos", descending=True)
    .head(12)
    .with_columns(("#" + pl.col("hashtag")).alias("hashtag"))
)
if tags.is_empty():
    st.info("No hay hashtags para este filtro.", icon=":material/info:")
else:
    st.plotly_chart(
        charts.ranked_bars(tags, "hashtag", "videos", "Videos", highlight_color=color),
        width="stretch",
        config=charts.CONFIG,
    )

# Comparación entre rubros
section("Comparación entre rubros", "Mismo idioma y período; el rubro elegido aparece resaltado.")
COMPARE = {
    "Interacción": ("er_mediana", "Interacción típica", ".1%"),
    "Vistas por video": ("vistas_mediana", "Vistas por video", ",.0f"),
    "Videos": ("videos", "Videos", ",.0f"),
}
compare_choice = st.segmented_control("Comparar por", list(COMPARE), default="Interacción", key="panorama_comparar")
value, value_name, value_format = COMPARE[compare_choice or "Interacción"]
by_rubro = (
    monthly.filter(pl.col("rubro") != ALL)
    .group_by("rubro", "rubro_label")
    .agg(
        pl.col("videos").sum().alias("total"),
        ((pl.col(value) * pl.col("videos")).sum() / pl.col("videos").sum()).alias("ponderado"),
    )
    .with_columns(pl.when(pl.lit(value == "videos")).then("total").otherwise("ponderado").alias("valor"))
    .filter(pl.col("total") > 0)
)
st.plotly_chart(
    charts.ranked_bars(
        by_rubro,
        "rubro_label",
        "valor",
        value_name,
        value_format,
        highlight=filters.rubro_label if compare else None,
        highlight_color=color,
    ),
    width="stretch",
    config=charts.CONFIG,
)

with st.expander("Ver la tabla por rubro"):
    st.dataframe(
        # Al comparar por videos, el valor es el mismo total: no se repite la columna.
        by_rubro.sort("total", descending=True).select(
            pl.col("rubro_label").alias("Rubro"),
            pl.col("total").alias("Videos"),
            *([] if value == "videos" else [pl.col("valor").alias(value_name)]),
        ),
        hide_index=True,
        width="stretch",
    )
