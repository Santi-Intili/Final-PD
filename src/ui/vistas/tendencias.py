"""Tendencias: temas emergentes por rubro y semana, con términos clave y ejemplos reales."""

import html
from datetime import timedelta

import polars as pl
import streamlit as st

from src.ui import charts, insights, state
from src.ui.style import (
    badge,
    chips,
    empty_state,
    expr_count,
    expr_decimal,
    expr_percent,
    expr_pp,
    format_count,
    format_date,
    format_percent,
    insight,
    kpi,
    page_header,
    section,
)

MAX_SERIES = 5
filters = state.current_filters()

page_header(
    "Tendencias",
    "Qué temas están ganando terreno dentro de cada rubro. La IA agrupa los videos por los "
    "términos que usan y mide, semana a semana, qué parte del rubro ocupa cada tema.",
    eyebrow="Tendencias",
)

if not state.trends_ready():
    empty_state(
        "Todavía no se calcularon los temas",
        "Las tendencias se generan con la etapa de tópicos del pipeline (tarda unos 3 minutos).",
        state.COMMANDS["topics"],
    )
    st.stop()

with st.expander("¿Qué significa que un tema sea **emergente**? 🔥"):
    st.markdown(
        "Cada semana medimos qué **porcentaje de los videos del rubro** habla de cada tema y lo "
        "comparamos con las **8 semanas anteriores**. Si el porcentaje de esta semana está muy por "
        "encima de lo habitual (al menos 2 desvíos, lo que llamamos **Z ≥ 2**) y el tema reunió "
        "**30 videos o más**, lo marcamos como emergente.\n\n"
        "Usamos porcentajes y no cantidades para que un aumento general de videos no parezca una "
        "tendencia. Los temas se calculan sobre todos los idiomas."
    )

topics = state.trend_table("topicos")
weekly = state.trend_table("tendencias_semanales").join(
    topics.select("rubro", "topic", "etiqueta", "variado"), on=["rubro", "topic"], how="left"
).with_columns(pl.col("emergente") & ~pl.col("variado"))

rubros = sorted(topics["rubro"].unique().to_list())
# El rubro de esta página es el filtro global: si cambia en la barra lateral, cambia aquí, y elegirlo
# aquí lo cambia en todo el panel. Con "Todos los rubros" se conserva la última elección de la página.
rubro_key = "tend_rubro"
if filters.rubro in rubros:
    st.session_state[rubro_key] = filters.rubro
elif st.session_state.get(rubro_key) not in rubros:
    st.session_state[rubro_key] = "gastronomia" if "gastronomia" in rubros else rubros[0]


def sync_rubro() -> None:
    st.session_state[state.RUBRO_KEY] = st.session_state[rubro_key]


left, right = st.columns([1, 2])
rubro = left.selectbox(
    "Rubro", rubros, format_func=state.rubro_label, key=rubro_key, on_change=sync_rubro,
    help="Es el mismo filtro de la barra lateral; los temas siempre se calculan dentro de un rubro.",
)
label = state.rubro_label(rubro)

rubro_weekly = weekly.filter(pl.col("rubro") == rubro)
weeks = sorted(
    w
    for w in rubro_weekly["week"].unique().to_list()
    if filters.start <= w.date() <= filters.end + timedelta(days=31)
)
if not weeks:
    empty_state(
        "No hay semanas analizadas en este período",
        "Amplía el período en la barra lateral o usa **Restablecer filtros**.",
        icon="🔎",
    )
    st.stop()

emerging_weeks = (
    rubro_weekly.filter(pl.col("emergente") & pl.col("week").is_in(weeks))
    .group_by("week")
    .agg(pl.len().alias("temas"))
    .sort("week", descending=True)
    .head(6)
)
# Por defecto se abre la semana más reciente que tiene temas emergentes.
week_key = "tend_semana"
if st.session_state.get(week_key) not in weeks:
    st.session_state[week_key] = emerging_weeks["week"][0] if emerging_weeks.height else weeks[-1]
week = right.select_slider(
    "Semana (desde el lunes)", options=weeks, format_func=format_date, key=week_key
)
if not emerging_weeks.is_empty():

    def jump() -> None:
        if chosen := st.session_state.get("tend_atajo"):
            st.session_state[week_key] = chosen
        st.session_state["tend_atajo"] = None

    right.pills(
        "Semanas recientes con temas emergentes",
        emerging_weeks["week"].to_list(),
        format_func=lambda w: f"🔥 {format_date(w)}",
        key="tend_atajo",
        on_change=jump,
    )

current = rubro_weekly.filter(pl.col("week") == week).join(
    topics.select("rubro", "topic", "terminos", "ejemplos"), on=["rubro", "topic"], how="left"
)
emerging = current.filter(pl.col("emergente"))
n_rubro = current["n_rubro"].max() or 0
biggest = current.filter(~pl.col("variado")).sort("s", descending=True)

columns = st.columns(4)
kpi(columns[0], "Temas en el rubro", format_count(topics.filter(pl.col("rubro") == rubro).height), help="Grupos de videos con términos parecidos, descubiertos con TF-IDF y k-means.")
kpi(columns[1], "Emergentes", format_count(emerging.height), help="Temas con Z ≥ 2 y al menos 30 videos.")
kpi(columns[2], "Videos del rubro", format_count(n_rubro), help="Videos del rubro publicados en la semana elegida.")
kpi(
    columns[3],
    "Tema más grande",
    format_percent(biggest["s"][0]) if biggest.height else "–",
    biggest["etiqueta"][0] if biggest.height else None,
    help="Participación del tema con más videos en la semana.",
    delta_color="off",
)

insight(insights.emerging_text(label, emerging), icon="📣")

# Ranking de la semana
section("Ranking de la semana", "Ordenado por crecimiento frente a las 8 semanas previas (Z).")
ranking = current.sort(pl.col("z").fill_null(-99), descending=True)
st.dataframe(
    ranking.select(
        pl.when(pl.col("emergente")).then(pl.lit("🔥")).otherwise(pl.lit("")).alias(" "),
        pl.col("etiqueta").alias("Tema"),
        expr_percent(pl.col("s")).alias("Participación"),
        expr_pp(pl.col("crecimiento")).alias("Cambio"),
        expr_decimal(pl.col("z"), 1).alias("Z"),
        expr_count(pl.col("n")).alias("Videos"),
    ),
    hide_index=True,
    width="stretch",
    column_config={
        " ": st.column_config.TextColumn(width="small"),
        "Cambio": st.column_config.TextColumn(help="Diferencia con la participación media de las 8 semanas previas."),
        "Z": st.column_config.TextColumn(help="Cuántos desvíos por encima de lo habitual está el tema. Emergente: Z ≥ 2."),
    },
    height=min(38 * (ranking.height + 1) + 4, 460),
)

# Tarjetas de los temas destacados
section("Temas destacados", "Términos clave y ejemplos reales de descripciones.")
featured = pl.concat([emerging.sort("z", descending=True), ranking.filter(~pl.col("emergente") & ~pl.col("variado"))]).head(3)
for column, row in zip(st.columns(3), featured.iter_rows(named=True), strict=False):
    with column.container(border=True):
        tag = badge("🔥 Emergente") if row["emergente"] else badge("Estable", "neutral")
        st.html(f"<h4 style='margin:0 0 .3rem 0'>{html.escape(row['etiqueta'])}{tag}</h4>")
        st.caption(
            f"{format_percent(row['s'])} del rubro esta semana "
            f"(antes {format_percent(row['s_media'])}) · {format_count(row['n'])} videos"
        )
        chips(row["terminos"][:8], strong=3)
        for example in row["ejemplos"][:2]:
            st.html(f'<div class="example">“{html.escape(example)}”</div>')

# Evolución de la participación
section("Evolución de la participación", f"Elige hasta {MAX_SERIES} temas. La línea punteada marca la semana elegida.")
options = topics.filter((pl.col("rubro") == rubro) & ~pl.col("variado")).sort("topic")
labels = dict(zip(options["topic"].to_list(), options["etiqueta"].to_list(), strict=True))
default_topics = [t for t in featured.filter(~pl.col("variado"))["topic"].to_list() if t in labels][:3]
chosen = st.multiselect(
    "Temas",
    list(labels),
    default=default_topics,
    format_func=labels.get,
    max_selections=MAX_SERIES,
    key=f"tend_temas_{rubro}",
)
if chosen:
    series = rubro_weekly.filter(pl.col("topic").is_in(chosen) & pl.col("week").is_in(weeks))
    st.plotly_chart(
        charts.share_lines(series, {t: labels[t] for t in chosen}, week),
        width="stretch",
        config=charts.CONFIG,
    )
else:
    st.info("Elige al menos un tema para ver su evolución.", icon=":material/info:")

st.caption(
    "Las tendencias describen el dataset TikTok-10M, centrado en contenido popular de Estados "
    "Unidos; no representan a toda la plataforma."
)
