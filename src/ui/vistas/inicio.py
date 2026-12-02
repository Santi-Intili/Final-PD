"""Portada: qué hace el sistema, cifras del dataset y accesos a cada página."""

import polars as pl
import streamlit as st

from src.ui import state
from src.ui.style import format_count, format_percent, kpi, page_header

page_header(
    "Detector de tendencias virales por rubro",
    "Analiza millones de videos de TikTok para mostrarte **qué funciona en tu rubro, qué temas "
    "están creciendo y qué potencial tiene tu próxima publicación** antes de subirla.",
    eyebrow="Inicio",
)

profile = state.report("perfil_dataset") or {}
coverage = state.report("cobertura_rubros") or {}
topics_metrics = state.trend_metrics() if state.trends_ready() else {}
topics_total = sum(item["k"] for item in topics_metrics.get("rubros", {}).values())

columns = st.columns(4)
kpi(
    columns[0],
    "Videos en el dataset",
    format_count(profile.get("registros")),
    help="Registros de TikTok-10M, antes de limpiar.",
)
kpi(
    columns[1],
    "Videos analizados",
    format_count(coverage.get("videos_con_rubro")),
    help="Videos limpios (sin anuncios y con al menos 30 días) que tienen un rubro asignado.",
)
kpi(
    columns[2],
    "Creadores",
    format_count(coverage.get("creadores_con_rubro")),
    help="Cuentas distintas entre los videos analizados.",
)
kpi(
    columns[3],
    "Temas detectados",
    format_count(topics_total) if topics_total else "–",
    help="Temas descubiertos con IA dentro de los 12 rubros.",
)

st.write("")
st.subheader("¿Qué quieres hacer?", anchor=False)

CARDS = [
    (
        "vistas/panorama.py",
        "📊",
        "Panorama",
        "Mira cómo le va a tu rubro: vistas, interacción, hashtags y el mejor horario para publicar.",
        "Ver el panorama",
    ),
    (
        "vistas/tendencias.py",
        "🔥",
        "Tendencias",
        "Descubre qué temas están creciendo cada semana dentro de tu rubro, con ejemplos reales.",
        "Ver tendencias",
    ),
    (
        "vistas/simulador.py",
        "🧪",
        "Simulador",
        "Prueba tu idea antes de publicarla: estimamos su potencial y te decimos qué la mejora.",
        "Probar una idea",
    ),
    (
        "vistas/modelos.py",
        "🧠",
        "Modelos",
        "Revisa qué tan bien predice la IA, cómo se evaluó y cuáles son sus límites.",
        "Ver los modelos",
    ),
]
for row in (CARDS[:2], CARDS[2:]):
    for column, (page, icon, title, text, cta) in zip(st.columns(2), row, strict=True):
        with column.container(border=True):
            st.html(f'<div class="nav-card"><div class="icon">{icon}</div><h3>{title}</h3><p>{text}</p></div>')
            st.page_link(page, label=cta, icon=":material/arrow_forward:")

st.write("")
st.subheader("Cómo funciona", anchor=False)
STEPS = [
    ("Reunimos los datos", "10 millones de videos de TikTok, limpiados y procesados con Polars."),
    ("Asignamos un rubro", "Cada video recibe un rubro según sus hashtags: #receta → Gastronomía."),
    ("Medimos y agrupamos", "Comparamos cada video con su rubro y mes, y la IA agrupa los temas."),
    ("Te mostramos qué funciona", "Tendencias semanales y un simulador que estima el potencial."),
]
for i, (column, (title, text)) in enumerate(zip(st.columns(4), STEPS, strict=True), start=1):
    column.html(f'<div class="step"><div class="num">{i}</div><h4>{title}</h4><p>{text}</p></div>')

if not state.tables_ready():
    st.write("")
    st.info(
        "Todavía no hay datos procesados. Ejecuta "
        f"`{state.COMMANDS['features']}` para generar las tablas del panel.",
        icon=":material/info:",
    )
elif languages := coverage.get("idiomas_con_rubro"):
    total = sum(languages.values())
    shares = pl.DataFrame({"idioma": list(languages), "videos": list(languages.values())})
    spanish = shares.filter(pl.col("idioma") == "es")["videos"].sum() / total
    english = shares.filter(pl.col("idioma") == "en")["videos"].sum() / total
    st.caption(
        f"El {format_percent(spanish, 0)} de los videos analizados está en español y el "
        f"{format_percent(english, 0)}, en inglés. "
        "Usa los filtros de la barra lateral para enfocarte en un rubro, un período o un idioma."
    )
