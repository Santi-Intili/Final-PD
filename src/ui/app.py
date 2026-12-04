"""Entrada del panel: navegación, estilo y filtros globales de la barra lateral.

Uso: uv run streamlit run src/ui/app.py
"""

import sys
from pathlib import Path

# Streamlit ejecuta este archivo como script: se agrega la raíz para poder importar `src`.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Plotly importa pandas recién al dibujar el primer gráfico. Si en ese momento Streamlit
# interrumpe la ejecución (un clic rápido, otra pestaña), otro hilo ve pandas a medio cargar
# y falla con "partially initialized module 'pandas'". Importarlo acá lo deja listo antes.
import pandas  # noqa: F401
import streamlit as st

from src.ui.state import sidebar_filters
from src.ui.style import apply_style

# No se llama "pages": Streamlit autodescubriría esa carpeta y competiría con st.navigation.
PAGES = Path(__file__).parent / "vistas"

st.set_page_config(
    page_title="Detector de tendencias por rubro",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_style()

pages = [
    st.Page(PAGES / "inicio.py", title="Inicio", icon=":material/home:", default=True),
    st.Page(PAGES / "panorama.py", title="Panorama", icon=":material/insights:"),
    st.Page(PAGES / "tendencias.py", title="Tendencias", icon=":material/local_fire_department:"),
    st.Page(PAGES / "simulador.py", title="Simulador", icon=":material/science:"),
    st.Page(PAGES / "modelos.py", title="Modelos", icon=":material/model_training:"),
]
navigation = st.navigation(pages, position="sidebar")

st.sidebar.markdown("**📈 Tendencias por rubro**")
sidebar_filters()
st.sidebar.caption(
    "Datos: TikTok-10M (Hugging Face). Las tendencias describen este conjunto de datos, no a "
    "toda la plataforma."
)

navigation.run()
