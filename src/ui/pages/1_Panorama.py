"""Panorama de un rubro: evolución, hashtags y mejores horarios."""

import polars as pl
import streamlit as st

from src.ui import charts
from src.ui.schedule import average_by, to_local_time
from src.ui.state import load_table, require_tables
from src.ui.style import apply_card_style, format_count, format_percent, format_views

MIN_VIDEOS_PER_MONTH = 100
MIN_VIDEOS_PER_SLOT = 30
DAY_NAMES = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]

st.set_page_config(page_title="Panorama", layout="wide")
apply_card_style()
st.title("Panorama por rubro")

require_tables()

summary = load_table("agg_rubro")
monthly = load_table("agg_rubro_mes")
hashtags = load_table("agg_hashtags")
schedule = load_table("agg_horarios")

months = (
    monthly.group_by("month")
    .agg(pl.col("videos").sum())
    .filter(pl.col("videos") >= MIN_VIDEOS_PER_MONTH)
    .sort("month")["month"]
    .to_list()
)

rubro_column, period_column = st.columns([1, 2])
rubro = rubro_column.selectbox("Rubro", summary["rubro_label"].to_list())
start, end = period_column.select_slider(
    "Período de publicación",
    options=months,
    value=(months[0], months[-1]),
    format_func=lambda month: month.strftime("%m/%Y"),
)

period = monthly.filter(pl.col("month").is_between(start, end))
selected = period.filter(pl.col("rubro_label") == rubro)

if selected.is_empty():
    st.warning("No hay videos de este rubro en el período elegido. Prueba con otro rango.")
    st.stop()

videos = selected["videos"].sum()
typical_interaction = (selected["er_mediana"] * selected["videos"]).sum() / videos

first, second, third = st.columns(3)
first.metric("Videos", format_count(videos))
second.metric("Vistas totales", format_views(selected["vistas"].sum()))
third.metric("Interacción típica", format_percent(typical_interaction))

st.subheader("Evolución mensual")
DEFAULT_METRIC = "Interacción"
METRICS = {
    DEFAULT_METRIC: ("er_mediana", "Interacción por vista", ".1%"),
    "Vistas": ("vistas_mediana", "Vistas por video", ",.0f"),
    "Videos": ("videos", "Videos publicados", ",.0f"),
}
option = st.segmented_control("Métrica", list(METRICS), default=DEFAULT_METRIC)
value, name, number_format = METRICS[option or DEFAULT_METRIC]
st.plotly_chart(charts.rubro_vs_all(period, rubro, value, name, number_format), width="stretch")

st.subheader("Hashtags más usados")
tags = (
    hashtags.filter(pl.col("rubro_label") == rubro)
    .sort("videos", descending=True)
    .head(10)
    .with_columns(("#" + pl.col("hashtag")).alias("hashtag"))
)
st.plotly_chart(charts.ranked_bars(tags, "hashtag", "videos", "Videos"), width="stretch")

st.subheader("Cuándo publicar")
slots = schedule.filter(
    (pl.col("rubro_label") == rubro) & (pl.col("videos") >= MIN_VIDEOS_PER_SLOT)
).pipe(to_local_time)

if slots.is_empty():
    st.info("Este rubro no tiene suficientes videos por franja horaria.")
    st.stop()

by_day = average_by(slots, "dia")
by_hour = average_by(slots, "hora")
best_day = by_day.sort("er_mediana", descending=True).row(0, named=True)
best_hour = by_hour.sort("er_mediana", descending=True).row(0, named=True)
day_gap = best_day["er_mediana"] - by_day["er_mediana"].min()

day_card, hour_card = st.columns(2)
day_card.metric(
    "Mejor día",
    DAY_NAMES[best_day["dia"] - 1],
    f"{format_percent(best_day['er_mediana'])} de interacción",
    delta_color="off",
)
hour_card.metric(
    "Mejor hora (Argentina)",
    f"{best_hour['hora']:02d}:00",
    f"{format_percent(best_hour['er_mediana'])} de interacción",
    delta_color="off",
)

day_column, hour_column = st.columns(2)
day_column.plotly_chart(
    charts.ordered_columns(
        charts.WEEKDAYS,
        [
            next(iter(by_day.filter(pl.col("dia") == day)["er_mediana"]), None)
            for day in range(1, 8)
        ],
        "Interacción por día",
        highlight=charts.WEEKDAYS[best_day["dia"] - 1],
    ),
    width="stretch",
)
hour_labels = [f"{hour:02d}" for hour in range(24)]
hour_column.plotly_chart(
    charts.ordered_columns(
        hour_labels,
        [
            next(iter(by_hour.filter(pl.col("hora") == hour)["er_mediana"]), None)
            for hour in range(24)
        ],
        "Interacción por hora (Argentina)",
        highlight=f"{best_hour['hora']:02d}",
    ),
    width="stretch",
)

st.info(
    f"En {rubro}, publicar el **{DAY_NAMES[best_day['dia'] - 1].lower()} cerca de las "
    f"{best_hour['hora']:02d}:00** coincide con más interacción. El mejor y el peor día se "
    f"diferencian por {format_percent(day_gap).removesuffix(' %')} puntos. "
    "Es un patrón histórico, no una garantía."
)

with st.expander("Ver el detalle por día y hora"):
    st.plotly_chart(
        charts.schedule_heatmap(slots, "er_mediana", "Interacción"),
        width="stretch",
    )

st.caption("Hashtags y horarios consideran todo el período del dataset, no solo el elegido.")
