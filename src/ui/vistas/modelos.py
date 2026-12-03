"""Modelos: qué tan bien predice la IA, explicado en lenguaje simple, con el detalle técnico aparte."""

from datetime import datetime

import polars as pl
import streamlit as st

from src.ui import charts, state
from src.ui.style import (
    empty_state,
    expr_count,
    expr_decimal,
    expr_percent,
    format_count,
    format_date,
    format_decimal,
    format_percent,
    format_ratio,
    insight,
    kpi,
    page_header,
    section,
)

# La logística sin calibrar ordena igual que el modelo final: se omite para no duplicar la curva.
HIDDEN_CURVES = ["Azar (prevalencia)", "Regresión logística"]

filters = state.current_filters()
page_header(
    "Modelos",
    "¿Qué tan bien predice el simulador? Lo probamos con videos que el modelo **nunca vio** "
    "y lo comparamos con elegir al azar.",
    eyebrow="Modelos",
)

if not state.model_ready():
    empty_state(
        "Todavía no hay modelos evaluados",
        "Las métricas se generan al entrenar y evaluar el clasificador.",
        state.COMMANDS["train"],
    )
    st.stop()

metrics = state.model_json("metrics_model")
metadata = state.model_json("metadata")
prevalence = metrics["prevalencia"]
precision = metrics["precision"]
recall = metrics["recall"]
confusion = metrics["confusion"]
test_from = format_date(datetime.fromisoformat(metrics["periodo_prueba"]["desde"]))


def one_in(rate: float) -> str:
    """0,174 → "1 de cada 6"."""
    return f"1 de cada {round(1 / rate)}" if rate else "–"


# 1. Comparación contra el azar

section(
    "¿Predice mejor que el azar?",
    f"Entrenamos con videos más viejos y probamos con los {format_count(metrics['n'])} más nuevos "
    f"(desde el {test_from}), como rendir un examen con preguntas que no viste.",
)
columns = st.columns(3)
kpi(
    columns[0],
    "Al azar acierta",
    format_percent(prevalence, 0),
    one_in(prevalence),
    help="Si marcás videos sin criterio, solo acertás la proporción de virales: el 10 %.",
    delta_color="off",
)
kpi(
    columns[1],
    "El modelo acierta",
    format_percent(precision, 0),
    one_in(precision),
    help="De los videos que el modelo marca como prometedores, cuántos fueron virales de verdad.",
    delta_color="off",
)
kpi(
    columns[2],
    "Mejora",
    format_ratio(precision / prevalence if prevalence else None),
    "que el azar",
    help="Cuántas veces más acierta el modelo que la elección al azar.",
    delta_color="off",
)
insight(
    f"El modelo acierta **{format_ratio(precision / prevalence if prevalence else None)} más que el "
    "azar**, pero lejos de ser perfecto. Es una ayuda "
    "para comparar ideas antes de publicar, no un oráculo.",
    icon="🎯",
)

# 2. Matriz de confusión en palabras

section("¿Qué detecta y en qué se equivoca?")
left, right = st.columns([3, 2])
left.plotly_chart(charts.confusion_heatmap(confusion), width="stretch", config=charts.CONFIG)
with right:
    st.markdown(
        f"- ✅ **De cada 10 videos virales, detecta {round(recall * 10)}.**\n"
        f"- ⚠️ **A cambio, se equivoca seguido:** marca como prometedores "
        f"{format_count(confusion['fp'])} videos que no fueron virales.\n"
        f"- ❌ Se le escapan {format_count(confusion['fn'])} virales.\n"
        f"- 👍 Descarta bien {format_count(confusion['vn'])} videos que no iban a ser virales."
    )
    st.caption(
        "Preferimos un modelo que encuentre más virales aunque dé falsas alarmas: para un creador "
        "es peor descartar una buena idea que probar una que no funciona."
    )

# 3. Limitaciones

section("Limitaciones")
st.markdown(
    "- **Solo ve lo que se sabe antes de publicar:** texto, hashtags, duración, horario y rubro. "
    "No ve el video, el audio ni cuántos seguidores tiene la cuenta, que pesan mucho en el éxito.\n"
    "- **Datos sesgados:** TikTok-10M es contenido en tendencia de Estados Unidos; las "
    "conclusiones describen este dataset, no a toda la plataforma.\n"
    "- **Asociación, no causa:** que una palabra aparezca en videos virales no vuelve viral a un "
    "video por usarla.\n"
    "- **Es una orientación, no una garantía.**"
)

# 4. Detalle técnico, cerrado por defecto

with st.expander("🔬 Detalle técnico (métricas, curvas y comparación de modelos)"):
    tabs = st.tabs(["Métricas", "Curvas", "Calibración", "Comparación", "Por rubro", "Variables", "Temas"])

with tabs[0]:
    lift = metrics["pr_auc"] / prevalence if prevalence else None
    columns = st.columns(3)
    kpi(
        columns[0],
        "ROC-AUC",
        format_decimal(metrics["roc_auc"]),
        f"+{format_decimal(metrics['roc_auc'] - 0.5)} sobre el azar",
        help="Probabilidad de que un video viral reciba un puntaje mayor que uno no viral. "
        "0,5 es azar y 1 es perfecto.",
    )
    kpi(
        columns[1],
        "PR-AUC",
        format_decimal(metrics["pr_auc"]),
        f"{format_ratio(lift)} el azar" if lift else None,
        help="Precisión promedio al buscar los virales. El azar obtiene la proporción de virales "
        f"({format_percent(prevalence)}).",
    )
    kpi(
        columns[2],
        "F1",
        format_decimal(metrics["f1"]),
        f"+{format_decimal(metrics['f1'] - metrics['azar']['f1'])} sobre el azar",
        help="Equilibrio entre precisión y exhaustividad con el umbral elegido en validación.",
    )
    interval = metrics.get("intervalos_95", {})
    st.markdown(
        f"Modelo elegido: **{metadata['modelo_elegido_nombre'].lower()}** calibrada, con umbral "
        f"de **{format_percent(metrics['umbral'])}**. Intervalo de confianza del 95 % del ROC-AUC: "
        f"{format_decimal(interval.get('roc_auc', [None])[0], 3)}–"
        f"{format_decimal(interval.get('roc_auc', [None, None])[1], 3)}. "
        f"Precisión {format_percent(precision)}, exhaustividad {format_percent(recall)}."
    )

with tabs[1]:
    left, right = st.columns(2)
    # El modelo final va primero, para que use el primer color de la paleta.
    first = pl.col("modelo").str.contains("final").not_()
    roc = state.model_table("curva_roc").filter(~pl.col("modelo").is_in(HIDDEN_CURVES)).sort(first, maintain_order=True)
    pr = state.model_table("curva_pr").filter(~pl.col("modelo").is_in(HIDDEN_CURVES)).sort(first, maintain_order=True)
    with left:
        st.markdown("**Curva ROC**")
        st.caption("Cuanto más se aleja de la diagonal, mejor ordena el modelo.")
        st.plotly_chart(
            charts.model_curves(roc, "fpr", "tpr", "Falsos positivos", "Verdaderos positivos", ([0, 1], [0, 1])),
            width="stretch",
            config=charts.CONFIG,
        )
    with right:
        st.markdown("**Curva precisión-exhaustividad**")
        st.caption("La línea punteada es el azar: la proporción de virales.")
        st.plotly_chart(
            charts.model_curves(pr, "recall", "precision", "Exhaustividad", "Precisión", ([0, 1], [prevalence, prevalence])),
            width="stretch",
            config=charts.CONFIG,
        )

with tabs[2]:
    calibration = state.model_table("curva_calibracion").filter(pl.col("modelo").str.contains("final"))
    left, right = st.columns([3, 2])
    left.plotly_chart(charts.calibration_plot(calibration), width="stretch", config=charts.CONFIG)
    right.markdown(
        "**¿Se puede confiar en el porcentaje?**\n\n"
        "Agrupamos los videos de prueba en diez grupos según la probabilidad estimada y medimos "
        "cuántos fueron virales de verdad. Si los puntos siguen la diagonal, cuando el simulador "
        "dice 15 %, alrededor de 15 de cada 100 videos así terminan entre los mejores.\n\n"
        f"Error cuadrático medio (Brier): **{format_decimal(metrics['brier'], 3)}**."
    )

with tabs[3]:
    comparison = state.model_table("comparacion_modelos")
    validation = state.model_json("metrics_validation")
    table = comparison.with_columns(
        pl.col("modelo").replace_strict({k: v["pr_auc"] for k, v in validation.items()}, default=None).alias("pr_val")
    ).select(
        pl.col("nombre").alias("Modelo"),
        pl.when(pl.col("historial")).then(pl.lit("Sí")).otherwise(pl.lit("No")).alias("Historial del creador"),
        expr_decimal(pl.col("pr_val"), 3).alias("PR-AUC validación"),
        expr_decimal(pl.col("roc_auc"), 3).alias("ROC-AUC prueba"),
        expr_decimal(pl.col("pr_auc"), 3).alias("PR-AUC prueba"),
        expr_decimal(pl.col("f1"), 3).alias("F1 prueba"),
        expr_percent(pl.col("umbral")).alias("Umbral"),
    )
    st.dataframe(table, hide_index=True, width="stretch")
    st.markdown(
        f"- El modelo se eligió por **PR-AUC en validación**; Random Forest solo se prefería si "
        f"superaba a la logística por {format_decimal(metadata['parametros']['forest_margin'], 3)}.\n"
        "- La prueba se usó **una sola vez**, con el umbral fijado en validación.\n"
        "- **Con historial del creador** el modelo mejora, pero usa métricas de videos anteriores "
        "capturadas después de publicarse: es una referencia, no sirve para el simulador, que no "
        "conoce tu cuenta."
    )
    rows = metadata["filas"]
    st.caption(
        f"Entrenamiento: muestra estratificada de {format_count(rows['entrenamiento_muestra'])} de "
        f"{format_count(rows['entrenamiento_total'])} videos (Random Forest: "
        f"{format_count(rows['random_forest_muestra'])}); validación: {format_count(rows['validacion'])}. "
        f"Semilla {metadata['semilla']}."
    )

with tabs[4]:
    by_rubro = state.model_table("metricas_rubro").with_columns(
        pl.col("rubro").replace_strict(state.RUBRO_LABELS, default=pl.col("rubro")).alias("rubro_label")
    )
    highlight = filters.rubro_label if not filters.all_rubros else None
    st.plotly_chart(
        charts.ranked_bars(
            by_rubro, "rubro_label", "pr_auc", "PR-AUC", ".3f", highlight=highlight,
            highlight_color=charts.rubro_color(filters.rubro),
        ),
        width="stretch",
        config=charts.CONFIG,
    )
    st.dataframe(
        by_rubro.sort("pr_auc", descending=True).select(
            pl.col("rubro_label").alias("Rubro"),
            expr_count(pl.col("n")).alias("Videos de prueba"),
            expr_percent(pl.col("prevalencia")).alias("Virales"),
            expr_decimal(pl.col("roc_auc"), 3).alias("ROC-AUC"),
            expr_decimal(pl.col("pr_auc"), 3).alias("PR-AUC"),
            expr_decimal(pl.col("f1"), 3).alias("F1"),
        ),
        hide_index=True,
        width="stretch",
    )
    extra = []
    if state.model_table_exists("metricas_idioma"):
        extra.append(("Por idioma", state.model_table("metricas_idioma").with_columns(
            pl.col("idioma").replace_strict(state.LANGUAGE_LABELS, default=pl.col("idioma")).alias("grupo"))))
    if state.model_table_exists("metricas_creador"):
        extra.append(("Creadores vistos y nuevos", state.model_table("metricas_creador").rename({"creador": "grupo"})))
    for column, (title, frame) in zip(st.columns(2), extra, strict=False):
        column.markdown(f"**{title}**")
        column.dataframe(
            frame.select(
                pl.col("grupo").alias("Grupo"),
                expr_count(pl.col("n")).alias("Videos"),
                expr_decimal(pl.col("roc_auc"), 3).alias("ROC-AUC"),
                expr_decimal(pl.col("pr_auc"), 3).alias("PR-AUC"),
            ),
            hide_index=True,
            width="stretch",
        )

with tabs[5]:
    st.caption(
        "Asociaciones aprendidas por el modelo, no causas: usar un término no vuelve viral a un video."
    )
    coefficients = state.model_table("coeficientes_lr")
    terms = coefficients.filter(pl.col("grupo") == "texto")
    top = pl.concat([terms.head(12), terms.tail(12)]).with_columns(pl.col("variable").alias("término"))
    left, right = st.columns(2)
    with left:
        st.markdown("**Términos asociados a más y menos potencial** (regresión logística)")
        st.plotly_chart(charts.diverging_bars(top, "término", "coef", "Coeficiente"), width="stretch", config=charts.CONFIG)
    with right:
        st.markdown("**Importancia de cada variable** (Random Forest, por permutación)")
        names = {
            "texto": "Texto y hashtags", "log_duracion": "Duración", "verificado": "Cuenta verificada",
            "musica_original": "Música original", "idioma": "Idioma", "n_emojis": "Emojis",
            "rubro": "Rubro", "n_hashtags": "Cantidad de hashtags", "n_menciones": "Menciones",
            "dia": "Día", "n_preguntas": "Preguntas", "hora": "Hora", "n_caracteres": "Largo del texto",
            "n_palabras": "Cantidad de palabras",
        }
        importance = state.model_table("importancia_rf").with_columns(
            pl.col("variable").replace_strict(names, default=pl.col("variable")).alias("nombre")
        )
        st.plotly_chart(
            charts.ranked_bars(importance, "nombre", "importancia", "Caída del PR-AUC al mezclarla", ".3f"),
            width="stretch",
            config=charts.CONFIG,
        )

with tabs[6]:
    if not state.trends_ready():
        st.info(f"Todavía no se calcularon los temas. Ejecutá `{state.COMMANDS['topics']}`.")
    else:
        topic_metrics = state.trend_metrics()
        per_rubro = pl.DataFrame(
            [{"rubro": rubro, **{k: v for k, v in item.items() if k in ("k", "silhouette", "ari_semillas", "docs_utiles", "proporcion_descartada", "tema_mayor")}} for rubro, item in topic_metrics["rubros"].items()]
        ).with_columns(
            pl.col("rubro").replace_strict(state.RUBRO_LABELS, default=pl.col("rubro")).alias("rubro_label")
        )
        columns = st.columns(3)
        kpi(columns[0], "Silhouette mediana", format_decimal(per_rubro["silhouette"].median(), 3), help="Separación entre temas, de -1 a 1 (coseno). En textos cortos suele ser baja.")
        kpi(columns[1], "Estabilidad (ARI)", format_decimal(per_rubro["ari_semillas"].median(), 2), help="Coincidencia entre dos entrenamientos con distinta semilla: 0 es azar y 1, idénticos.")
        kpi(columns[2], "Textos descartados", format_percent(topic_metrics["proporcion_descartada"]), help="Videos con menos de 3 palabras útiles, que no reciben tema.")
        st.dataframe(
            per_rubro.sort("rubro_label").select(
                pl.col("rubro_label").alias("Rubro"),
                pl.col("k").alias("Temas (k)"),
                expr_decimal(pl.col("silhouette"), 3).alias("Silhouette"),
                expr_decimal(pl.col("ari_semillas"), 2).alias("Estabilidad (ARI)"),
                expr_percent(pl.col("tema_mayor")).alias("Tema más grande"),
                expr_count(pl.col("docs_utiles")).alias("Videos con tema"),
            ),
            hide_index=True,
            width="stretch",
        )
        st.markdown(
            "Los temas se descubren con **TF-IDF + LSA + MiniBatchKMeans**, un modelo por rubro. "
            f"`k` se eligió en {{{', '.join(str(k) for k in topic_metrics['parametros']['k_grid'])}}} "
            "por Silhouette coseno; la estabilidad se midió repitiendo el ajuste con otra semilla. "
            "Valores de Silhouette cercanos a 0,1 son habituales en textos cortos: por eso la "
            "elección también se revisó leyendo los términos y ejemplos de cada tema."
        )
