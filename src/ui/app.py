"""Entrada del panel: resumen general y comparación entre rubros."""

import polars as pl
import streamlit as st

from src.ui import charts
from src.ui.state import load_report, load_table, require_tables
from src.ui.style import apply_card_style

st.set_page_config(page_title="Tendencias por rubro", layout="wide")
apply_card_style()
st.title("Detector de tendencias por rubro")

require_tables()

profile = load_report("perfil_dataset")
coverage = load_report("cobertura_rubros")
rubros = load_table("agg_rubro")

raw, clean, classified, creators = st.columns(4)
raw.metric("Videos en el dataset", f"{profile['registros']:,}".replace(",", "."))
clean.metric("Tras la limpieza", f"{coverage['videos_limpios']:,}".replace(",", "."))
classified.metric(
    "Con rubro asignado",
    f"{coverage['videos_con_rubro']:,}".replace(",", "."),
    f"{coverage['cobertura']:.0%} de los videos limpios",
    delta_color="off",
)
creators.metric("Creadores analizados", f"{coverage['creadores_con_rubro']:,}".replace(",", "."))

DEFAULT_METRIC = "Interacciones"
METRICS = {
    "Cantidad de videos": ("videos", ",.0f", "Cantidad de videos"),
    "Vistas por video (mediana)": ("vistas_mediana", ",.0f", "Vistas por video (mediana)"),
    DEFAULT_METRIC: ("er_mediana", ".1%", "Interacciones por vista (mediana)"),
}

st.subheader("Comparación entre rubros")
choice = st.segmented_control("Comparar por", list(METRICS), default=DEFAULT_METRIC)
value, number_format, axis_title = METRICS[choice or DEFAULT_METRIC]

st.plotly_chart(
    charts.ranked_bars(rubros, "rubro_label", value, axis_title, number_format),
    width="stretch",
)

best = rubros.sort("er_mediana", descending=True).row(0, named=True)
st.info(
    f"**{best['rubro_label']}** lidera en interacciones: la mitad de sus videos supera "
    f"{best['er_mediana'] * 100:.1f} % de interacción ponderada por vista.".replace(".", ",", 1)
)

with st.expander("Ver la tabla"):
    st.dataframe(
        rubros.select(
            pl.col("rubro_label").alias("Rubro"),
            pl.col("videos").alias("Videos"),
            pl.col("creadores").alias("Creadores"),
            pl.col("vistas_mediana").alias("Vistas (mediana)"),
            (pl.col("er_mediana") * 100).round(2).alias("Retención (%)"),
            pl.col("duracion_mediana").alias("Duración video (s)"),
        ),
        hide_index=True,
        width="stretch",
    )

st.caption("Fuente: The-data-company/TikTok-10M")
