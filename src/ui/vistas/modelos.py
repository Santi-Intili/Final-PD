"""Modelos: qué tan bien predice la IA, cómo se evaluó y cuáles son sus límites."""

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
)

# La logística sin calibrar ordena igual que el modelo final: se omite para no duplicar la curva.
HIDDEN_CURVES = ["Azar (prevalencia)", "Regresión logística"]

filters = state.current_filters()
page_header(
    "Modelos",
    "Cómo se evaluó la IA del panel: el **clasificador** que estima el potencial de un video y "
    "el **agrupamiento** que descubre los temas. Todos los números salen de datos que el "
    "modelo no vio al entrenar.",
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
lift = metrics["pr_auc"] / prevalence if prevalence else None

columns = st.columns(4)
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
kpi(
    columns[3],
    "Videos de prueba",
    format_count(metrics["n"]),
    f"desde {format_date(datetime.fromisoformat(metrics['periodo_prueba']['desde']))}",
    help="Videos más recientes, separados por fecha: el modelo nunca los vio.",
    delta_color="off",
)
interval = metrics.get("intervalos_95", {})
insight(
    f"El modelo elegido es una **{metadata['modelo_elegido_nombre'].lower()}** calibrada. "
    f"Ordena los videos mejor que el azar (ROC-AUC {format_decimal(metrics['roc_auc'])}, "
    f"IC 95 % {format_decimal(interval.get('roc_auc', [None])[0], 3)}–"
    f"{format_decimal(interval.get('roc_auc', [None, None])[1], 3)}) y entre los videos que marca como "
    f"virales acierta el **{format_percent(metrics['precision'], 0)}**, frente al "
    f"{format_percent(prevalence, 0)} que acertaría eligiendo al azar. Es una ayuda para comparar "
    "ideas, no un oráculo.",
    icon="🧠",
)

tabs = st.tabs(
    ["Curvas", "Matriz de confusión", "Calibración", "Comparación", "Por rubro", "Variables", "Temas", "Limitaciones"]
)

with tabs[0]:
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

with tabs[1]:
    confusion = metrics["confusion"]
    left, right = st.columns([3, 2])
    left.plotly_chart(charts.confusion_heatmap(confusion), width="stretch", config=charts.CONFIG)
    with right:
        st.markdown("**Cómo leerla**")
        st.markdown(
            f"- **{format_count(confusion['vp'])}** videos virales fueron detectados (verdaderos positivos).\n"
            f"- **{format_count(confusion['fn'])}** virales pasaron inadvertidos (falsos negativos).\n"
            f"- **{format_count(confusion['fp'])}** videos marcados como virales no lo fueron (falsos positivos).\n"
            f"- **{format_count(confusion['vn'])}** no virales se descartaron bien (verdaderos negativos)."
        )
        st.markdown(
            f"Con el umbral de **{format_percent(metrics['umbral'])}**, el modelo encuentra el "
            f"**{format_percent(metrics['recall'], 0)}** de los virales. A cambio, de cada 10 videos "
            f"que marca, acierta en unos **{format_decimal(metrics['precision'] * 10, 0)}**."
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
        empty_state("Todavía no se calcularon los temas", "", state.COMMANDS["topics"])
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

with tabs[7]:
    st.markdown(
        "- **La etiqueta es relativa.** \"Viral\" significa estar en el 10 % superior de su rubro y "
        "mes según interacción y alcance; siempre hay un 10 % de positivos.\n"
        "- **Solo información previa a publicar.** El modelo no ve las vistas ni los likes del "
        "video, por diseño. Por eso su desempeño es modesto: gran parte del éxito depende de la "
        "imagen, el audio, el momento y la audiencia, que el dataset no describe.\n"
        "- **Sin seguidores.** El dataset no incluye el tamaño de la cuenta, uno de los factores "
        "más influyentes.\n"
        "- **Rubro por hashtags.** Es una etiqueta débil: cubre el 23 % de los videos limpios y "
        "puede equivocarse (por ejemplo, #ai en videos que no son de tecnología).\n"
        "- **Idioma por heurística.** Se detecta con palabras frecuentes; los textos solo con "
        "hashtags o emojis quedan como \"otro\".\n"
        "- **Dataset sesgado.** TikTok-10M se centra en contenido popular de Estados Unidos; las "
        "conclusiones describen este conjunto de datos, no a toda la plataforma.\n"
        "- **Asociación, no causa.** Los factores del simulador indican patrones históricos, no "
        "efectos garantizados."
    )
