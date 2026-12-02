"""Simulador: estima el potencial de una idea de video antes de publicarla."""

import polars as pl
import streamlit as st

from src.config import load_config
from src.data.taxonomy import load_taxonomy
from src.ui import charts, state
from src.ui.simulator import (
    DURATIONS,
    EXAMPLES,
    Draft,
    describe_factor,
    detect_rubro,
    language_of,
    level,
    parse_hashtags,
    simulate,
)
from src.ui.style import (
    DAY_NAMES,
    empty_state,
    format_percent,
    format_ratio,
    insight,
    page_header,
    section,
)

AUTO = "auto"
DEFAULTS = {
    "sim_desc": "",
    "sim_tags": "",
    "sim_pills": [],
    "sim_rubro": AUTO,
    "sim_duration": 30,
    "sim_day": 5,
    "sim_hour": 19,
    "sim_music": True,
    "sim_verified": False,
}
LEVEL_ICONS = {"alto": "🟢", "medio": "🟡", "bajo": "🔴"}
LEVEL_COLORS = {"alto": charts.GOOD, "medio": charts.WARNING, "bajo": charts.CRITICAL}

filters = state.current_filters()
page_header(
    "Simulador de potencial",
    "Describe tu próximo video y te mostramos la **probabilidad estimada de que quede entre el "
    "10 % con mejor desempeño de su rubro**, qué la empuja hacia arriba o hacia abajo y qué "
    "podrías cambiar.",
    eyebrow="Simulador",
)

if not state.model_ready():
    empty_state(
        "Todavía no hay un modelo entrenado",
        "El simulador usa el clasificador que se entrena y evalúa con el pipeline (unos 8 minutos).",
        state.COMMANDS["train"],
    )
    st.stop()

for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def load_example(name: str) -> None:
    example = EXAMPLES[name]
    st.session_state.update(
        {
            "sim_desc": example["desc"],
            "sim_tags": " ".join(f"#{t}" for t in example["hashtags"].split()),
            "sim_pills": [],
            "sim_rubro": AUTO,
            "sim_duration": example["duration"],
            "sim_day": example["day"],
            "sim_hour": example["hour"],
            "sim_music": example["music_original"],
            "sim_verified": example["verified"],
        }
    )


def clear_form() -> None:
    st.session_state.update(DEFAULTS)


# `?ejemplo=receta` (o rutina, iphone) abre el simulador con un ejemplo cargado: útil en la demo.
EXAMPLE_KEYS = dict(zip(("receta", "rutina", "iphone"), EXAMPLES, strict=True))
if (requested := st.query_params.get("ejemplo")) and requested.lower() in EXAMPLE_KEYS:
    load_example(EXAMPLE_KEYS[requested.lower()])
    del st.query_params["ejemplo"]


@st.cache_data(show_spinner=False)
def taxonomy_table(path: str) -> pl.DataFrame:
    return load_taxonomy(load_config().rubros_path).collect()


with st.container(horizontal=True, vertical_alignment="center"):
    st.markdown("**¿Sin ideas? Carga un ejemplo:**")
    for name in EXAMPLES:
        st.button(name, on_click=load_example, args=(name,), key=f"ejemplo_{name}")
    st.button("Limpiar", icon=":material/backspace:", on_click=clear_form, type="tertiary")

model = state.final_model()
rubro_rates = (
    dict(state.model_table("metricas_rubro").select("rubro", "prob_media").iter_rows())
    if state.model_table_exists("metricas_rubro")
    else {}
)
rubros = sorted(k for k in state.RUBRO_LABELS if k != state.ALL)
taxonomy = taxonomy_table(str(load_config().rubros_path)).lazy()

form, result = st.columns([5, 6], gap="large")

with form, st.container(border=True):
    st.markdown("#### Tu video")
    st.text_area(
        "Descripción",
        key="sim_desc",
        placeholder="Ej.: Birria casera en 10 minutos 🌮 ¿La probaste?",
        height=100,
    )
    st.text_input(
        "Hashtags",
        key="sim_tags",
        placeholder="#receta #tacos #comidamexicana",
        help="Sepáralos con espacios o comas. El símbolo # es opcional.",
    )
    typed = parse_hashtags(st.session_state["sim_tags"])
    detected = detect_rubro([*typed, *st.session_state["sim_pills"]], taxonomy)
    suggestion_rubro = (
        st.session_state["sim_rubro"]
        if st.session_state["sim_rubro"] != AUTO
        else detected or (filters.rubro if not filters.all_rubros else None)
    )
    if suggestion_rubro and state.tables_ready():
        popular = (
            state.table("agg_hashtags")
            .filter((pl.col("rubro") == suggestion_rubro) & (pl.col("idioma") == state.ALL))
            .sort("videos", descending=True)
            .filter(~pl.col("hashtag").is_in(typed))
            .head(10)["hashtag"]
            .to_list()
        )
        st.session_state["sim_pills"] = [t for t in st.session_state["sim_pills"] if t in popular]
        if popular:
            st.pills(
                f"Populares en {state.rubro_label(suggestion_rubro)} (toca para sumar)",
                popular,
                selection_mode="multi",
                format_func=lambda t: f"#{t}",
                key="sim_pills",
            )
    hashtags = list(dict.fromkeys([*typed, *st.session_state["sim_pills"]]))

    auto_label = f"Automático: {state.rubro_label(detected)}" if detected else "Automático (sin detectar)"
    st.selectbox(
        "Rubro",
        [AUTO, *rubros],
        key="sim_rubro",
        format_func=lambda r: auto_label if r == AUTO else state.rubro_label(r),
        help="Se deduce de tus hashtags con la misma taxonomía del análisis. Puedes cambiarlo.",
    )
    st.slider("Duración (segundos)", 5, 180, key="sim_duration", step=5)
    day_column, hour_column = st.columns(2)
    day_column.selectbox("Día de publicación", list(range(1, 8)), key="sim_day", format_func=lambda d: DAY_NAMES[d - 1])
    hour_column.slider("Hora (Argentina)", 0, 23, key="sim_hour", format="%d h")
    music_column, verified_column = st.columns(2)
    music_column.toggle("Música original", key="sim_music", help="Audio creado por ti, en lugar de una canción popular.")
    verified_column.toggle("Cuenta verificada", key="sim_verified")

choice = st.session_state["sim_rubro"]
rubro = choice if choice != AUTO else detected or (filters.rubro if not filters.all_rubros else None)

with result:
    if not st.session_state["sim_desc"].strip() and not hashtags:
        empty_state(
            "Empieza por tu idea",
            "Escribe una descripción y algunos hashtags, o toca uno de los ejemplos de arriba. "
            "La estimación se actualiza sola con cada cambio.",
            icon="✍️",
        )
        st.stop()
    if rubro is None:
        st.warning(
            "No pudimos deducir el rubro de tus hashtags. Elige uno en el campo **Rubro**.",
            icon=":material/category:",
        )
        st.stop()

    draft = Draft(
        desc=st.session_state["sim_desc"],
        hashtags=tuple(hashtags),
        rubro=rubro,
        duration=st.session_state["sim_duration"],
        day=st.session_state["sim_day"],
        hour=st.session_state["sim_hour"],
        music_original=st.session_state["sim_music"],
        verified=st.session_state["sim_verified"],
    )
    typical = (
        state.table("agg_rubro")
        .filter((pl.col("rubro") == rubro) & (pl.col("idioma") == state.ALL))["duracion_mediana"]
        .to_list()
        if state.tables_ready()
        else []
    )
    with st.spinner("Calculando…"):
        simulation = simulate(model, draft, typical[0] if typical else 30)
    base = rubro_rates.get(rubro) or state.model_json("metadata").get("prevalencia_validacion", 0.1)
    probability = simulation.probability
    kind, text = level(probability, base)
    ratio = probability / base

    with st.container(border=True):
        st.markdown(f"#### Resultado para {state.rubro_label(rubro)}")
        st.plotly_chart(
            charts.gauge(probability, base, LEVEL_COLORS[kind]), width="stretch", config=charts.CONFIG
        )
        comparison = (
            f"**{format_ratio(ratio)}** la probabilidad de un video promedio de {state.rubro_label(rubro)}"
            if ratio >= 1
            else f"**{format_percent(1 - ratio, 0)} menos** que un video promedio de {state.rubro_label(rubro)}"
        )
        st.html(f'<div class="semaforo {kind}">{LEVEL_ICONS[kind]} {text}</div>')
        st.markdown(
            f"Probabilidad estimada de llegar al 10 % superior: **{format_percent(probability)}**, "
            f"{comparison} ({format_percent(base)}). La línea negra del medidor marca ese promedio."
        )
        st.caption(f"Idioma detectado: {state.LANGUAGE_LABELS.get(language_of(draft), 'otro')}.")

    section("Qué influye en tu estimación", "Cada factor se mide quitándolo o cambiándolo y volviendo a estimar.")
    up, down = st.columns(2)
    positives = [f for f in simulation.factors if f.effect > 0.0005][:4]
    negatives = [f for f in reversed(simulation.factors) if f.effect < -0.0005][:4]
    with up.container(border=True):
        st.markdown("**⬆️ Lo que suma**")
        for factor in positives or []:
            st.markdown(f"- {describe_factor(factor)}")
        if not positives:
            st.caption("Ningún factor suma de forma apreciable.")
    with down.container(border=True):
        st.markdown("**⬇️ Lo que resta**")
        for factor in negatives:
            st.markdown(f"- {describe_factor(factor)}")
        if not negatives:
            st.caption("Ningún factor resta de forma apreciable.")

section("¿Y si…?", "Cómo cambiaría la estimación moviendo una sola cosa y dejando el resto igual.")
hours_column, durations_column = st.columns(2)
hours_column.plotly_chart(
    charts.whatif_line(list(range(24)), simulation.hours, draft.hour, base, "Hora de publicación (Argentina)", [f"{h} h" for h in range(24)]),
    width="stretch",
    config=charts.CONFIG,
)
durations_column.plotly_chart(
    charts.whatif_line(DURATIONS, simulation.durations, draft.duration, base, "Duración (segundos)", [f"{d} s" for d in DURATIONS]),
    width="stretch",
    config=charts.CONFIG,
)
if simulation.recommendations:
    insight("**Recomendaciones:** " + " ".join(simulation.recommendations), icon="🎯")
else:
    insight("Tu combinación ya está cerca de lo mejor que el modelo encuentra para este rubro.", icon="✅")

st.caption(
    "ℹ️ Es una estimación basada en patrones históricos del dataset TikTok-10M y no garantiza "
    "alcance. El modelo no conoce tu cuenta, tus seguidores ni el contenido visual del video."
)
