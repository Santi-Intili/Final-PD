# Arquitectura del sistema

Este documento especifica el diseño técnico y sirve como base del informe de cátedra. Los resultados de la [§7](#7-resultados) provienen de la corrida completa del 2/12/2026. Cuando la implementación se apartó del diseño inicial, se indica con **Cambio respecto del diseño inicial** y su motivo.

## Correspondencia con el informe de cátedra

| Punto del informe | Ubicación |
|---|---|
| 1. Descripción del problema | [README](README.md#qué-problema-resuelve) y [§1](#1-problema-y-decisiones-de-diseño) |
| 2. Descripción del dataset | [README](README.md#los-datos) y [§3.1](#31-perfil-del-dataset) |
| 3. Arquitectura de la solución | [§2](#2-flujo-de-datos-end-to-end) |
| 4. Operaciones de procesamiento | [§3](#3-transformaciones-declarativas) |
| 5. Enfoque declarativo | [§3.2](#32-principios-de-implementación) y [README](README.md#por-qué-es-programación-declarativa) |
| 6. Algoritmo o modelo de IA | [§5](#5-modelo-de-tópicos-y-tendencias) y [§6](#6-clasificador-de-potencial-de-viralidad) |
| 7. Resultados obtenidos | [§7](#7-resultados) |
| 8. Interfaz gráfica | [§8](#8-interfaz-gráfica) |
| 9. Mejora futura | [§10](#10-mejoras-futuras) |
| 10. Conclusiones | Se redactan en el informe, a partir de los resultados medidos |

## 1. Problema y decisiones de diseño

El sistema responde dos preguntas:

- **Tendencias:** ¿qué temas están ganando participación dentro de cada rubro?
- **Potencial:** dado un video todavía no publicado, ¿qué probabilidad tiene de ubicarse en el 10 % superior de su rubro?

| Decisión | Motivo | Consecuencia aceptada |
|---|---|---|
| TikTok como única fuente inicial | Es el dataset público con mayor combinación de escala, texto y métricas entre los evaluados. | Las conclusiones no se extienden a Instagram. |
| Rubro derivado de hashtags | El dataset no incluye esa columna. | Es una etiqueta débil; se mide y reporta la cobertura. |
| Score normalizado por vistas | No hay datos de seguidores. | No se mide la respuesta relativa a la audiencia del creador. |
| Las métricas del propio video no son entradas del clasificador | La etiqueta se calcula con esas métricas; usarlas produciría fuga de información. | Las métricas de engagement solo ingresan como historial previo del creador ([§6.2](#62-variables-de-entrada)). |
| Partición temporal | Reproduce el uso real: entrenar con el pasado y predecir el futuro. | La evaluación suele dar valores menores que una partición aleatoria, pero más creíbles. |

## 2. Flujo de datos end-to-end

```mermaid
flowchart TD
    A[("Parquet crudo<br/>TikTok-10M")] --> B["ETL declarativo<br/>scan, esquema, limpieza"]
    T[/"Taxonomía<br/>hashtag → rubro"/] --> C
    L["Detección de idioma<br/>tabla id → idioma"] --> C
    B --> L
    B --> C["Combinación<br/>joins de idioma y rubro"]
    C --> D["Pipeline de features<br/>score, etiqueta, contenido, historial"]
    D --> E[("data/processed<br/>Parquet")]
    E --> F["Agregados por rubro y período"]
    E --> G["TF-IDF + LSA + MiniBatchKMeans<br/>por rubro"]
    E --> H["Regresión logística y Random Forest<br/>partición temporal"]
    G --> I[("Tópicos y tendencias")]
    H --> J[("Modelo y métricas")]
    F --> K["Streamlit + Plotly"]
    I --> K
    J --> K
    K --> U(["Usuario"])
```

| Fase | Paradigma | Entrada | Salida | Materialización |
|---|---|---|---|---|
| ETL | Declarativo | Parquet crudo | Tabla limpia | `sink_parquet` |
| Features | Declarativo | Tabla limpia, idioma y rubro | Tabla analítica | `sink_parquet` |
| Vectorización | Con estado, aislado | Texto | Matriz dispersa | `collect` por lotes o muestra |
| Entrenamiento | Con estado, aislado | Matriz y variables | Modelos | `joblib` |
| Inferencia por lotes | Con estado, aislado | Tabla analítica | Tópicos y tendencias | Parquet |
| Inferencia interactiva | Modelo cargado | Formulario | Probabilidad | En memoria |
| UI | Lectura y presentación | Parquet y modelos | Gráficos | `collect` con filtros aplicados |

## 3. Transformaciones declarativas

### 3.1 Perfil del dataset

`src/data/profiling.py` genera los datos que exige la cátedra: origen, registros, atributos, tamaño en disco y tipos de información. También informa nulos, duplicados y rangos de fechas. La fuente y los valores publicados se detallan en el [README](README.md#los-datos).

### 3.2 Principios de implementación

1. Cada transformación es una función pura `LazyFrame -> LazyFrame`.
2. Las reglas se escriben con expresiones de Polars; no se usa `map_elements`.
3. Las etapas se componen con `.pipe()`.
4. Los resultados se escriben con `sink_parquet` y motor de streaming. Algunas operaciones, como las ventanas `.over()`, pueden requerir más memoria o no ejecutarse en modo streaming puro, por lo que se medirá su consumo con el volumen real.

### 3.3 Catálogo de operaciones

| Operación requerida | Aplicación | Expresión principal |
|---|---|---|
| **Selección** | Se descartan avatares, URLs y otras columnas no utilizadas. | `select` |
| **Filtrado** | Se excluyen anuncios, videos sin vistas, duplicados, y videos con menos de 30 días entre publicación y captura. | `filter`, `unique` |
| **Transformación** | Conversión de fechas, normalización de texto y logaritmos. | `from_epoch`, `str.*`, `log1p` |
| **Creación de variables** | Score, etiqueta, longitud del texto, cantidad de hashtags y calendario. | `with_columns` |
| **Agrupamiento y agregación** | Vistas, engagement, y cantidad de videos y creadores por rubro y período. | `group_by().agg()` |
| **Funciones de ventana** | Percentiles por rubro y mes; historial por creador. | `.over()`, `shift`, `rolling_mean` |
| **Ordenamiento** | Rankings de hashtags, tópicos y rubros. | `sort`, `top_k` |
| **Combinación de datasets** | Videos con taxonomía, tabla de idioma y tópicos. | `join` |
| **Análisis estadístico** | Medianas, cuantiles y dispersión del score por rubro y período. | `median`, `quantile`, `std` |

### 3.4 Limpieza

```python
def clean(lf: pl.LazyFrame) -> pl.LazyFrame:
    return (
        lf.with_columns(
            pl.from_epoch("create_time", time_unit="s").alias("created_at"),
            pl.col("stats_time")
            .str.to_datetime(TIMESTAMP_FORMAT, time_zone="UTC", strict=False)
            .alias("measured_at"),
        )
        .with_columns(
            (pl.col("measured_at") - pl.col("created_at")).dt.total_days().alias("age_days")
        )
        .filter(
            (pl.col("play_count") > 0)
            & (pl.col("is_ad") == "f")
            & (pl.col("age_days") >= 30)
        )
    )
```

Los formatos reales están documentados en `src/data/schema.py`: `is_ad` usa `t` y `f`, y `stats_time` trae zona horaria abreviada (`+02`), por lo que requiere el formato `%Y-%m-%d %H:%M:%S%.f%#z`. El umbral de 30 días reduce el sesgo contra videos recientes, que han tenido menos tiempo para acumular métricas.

### 3.5 Asignación de rubro

1. Se decodifica `challenges`, un arreglo JSON guardado como `Binary`, y se normalizan sus hashtags.
2. `explode` genera una fila por hashtag.
3. Un `join` interno con la taxonomía asigna rubros candidatos.
4. `group_by(id, rubro)` cuenta coincidencias.
5. Gana el rubro con más coincidencias. Los empates se resuelven por orden alfabético para que el resultado sea determinista.
6. Un `join` izquierdo devuelve el rubro a la tabla principal. Los videos sin coincidencia quedan como `null` y se excluyen de los análisis por rubro.

La primera versión de la taxonomía cubre: gastronomía, fitness, belleza, moda, tecnología, educación, finanzas, viajes, videojuegos, música, humor y deportes. Se informarán la cobertura global y una estimación de precisión mediante revisión manual de una muestra por rubro.

### 3.6 Detección de idioma

`src/data/language.py` detecta el idioma **dentro del plan de Polars**, sin modelos externos ni recorridos fila a fila. Sobre `desc` más los hashtags, en minúsculas, una expresión regular por idioma (`str.count_matches`) cuenta palabras muy frecuentes y propias del español o del inglés: artículos, preposiciones, pronombres y algunas palabras típicas de TikTok, como `parati` o `receta`. Las palabras que existen en ambos idiomas, como `no` o `me`, se excluyen.

| Regla | Resultado |
|---|---|
| Más coincidencias en español | `es` |
| Más coincidencias en inglés | `en` |
| Ninguna coincidencia o empate | `otro` |

**Combinación de datasets.** La etapa genera una tabla aparte `data/interim/idioma.parquet` (`id → idioma`) para los 6,3 millones de videos limpios, y la combina con la tabla de videos mediante un `join` izquierdo (`join_language`). Este `join`, junto con el de la taxonomía (§3.5) y el de los tópicos (§5), cubre el requisito de combinación de datasets.

**Limitaciones.** Es una heurística: los textos formados solo por hashtags o emojis quedan como `otro`, y el portugués puede confundirse con el español. Se eligió en lugar de fastText porque mantiene todo el pipeline declarativo y es suficiente para filtrar el panel por español e inglés.

### 3.7 Feature engineering vectorial

| Grupo | Variables | Implementación |
|---|---|---|
| Texto | TF-IDF sobre `desc` normalizado | scikit-learn, sobre texto preparado con expresiones de Polars |
| Forma del texto | Longitud, cantidad de palabras, de hashtags y de menciones | `str.len_chars`, `str.count_matches` |
| Formato | `log1p(duration)`, `music_original` | `with_columns` |
| Calendario | Hora y día de la semana, con codificación cíclica | `dt.hour`, `dt.weekday`, `sin`, `cos` |
| Creador | Historial de vistas y engagement, y cantidad de publicaciones previas | `shift(1).rolling_mean().over(order_by=...)` |
| Contexto | Rubro, idioma y `user_verified` | Codificación one-hot en scikit-learn |

## 4. Indicador de viralidad: Engagement Score

Para el video $i$, del rubro $r$, publicado en el mes $m$, sean $V_i$ sus vistas y $L_i$, $C_i$, $S_i$ y $F_i$ sus *likes*, comentarios, compartidos y guardados.

**Paso 1: interacción ponderada.** Las acciones de mayor esfuerzo reciben mayor peso.

$$
E_i = w_L L_i + w_C C_i + w_S S_i + w_F F_i, \qquad (w_L, w_C, w_S, w_F) = (1, 2, 3, 3)
$$

Los pesos son una decisión de diseño, no una estimación empírica. Por eso se debe medir la sensibilidad de la etiqueta frente a otras combinaciones.

**Paso 2: tasa suavizada.** Un video con 10 vistas y 5 *likes* no debe superar a uno con un millón de vistas por el solo efecto de su muestra reducida. La tasa se contrae hacia la media del rubro $\mu_r$:

$$
\mu_r = \frac{\sum_{j \in r} E_j}{\sum_{j \in r} V_j}, \qquad
ER_i = \frac{E_i + k\,\mu_r}{V_i + k}, \qquad k = 1000
$$

**Paso 3: percentiles dentro del grupo.** Sea $G_{r,m}$ el conjunto de videos del mismo rubro y mes:

$$
P_{r,m}(x_i) = \frac{\operatorname{rango}(x_i)}{|G_{r,m}|}
$$

**Paso 4: score.** Combina calidad de la respuesta y alcance:

$$
VS_i = \alpha\,P_{r,m}(ER_i) + (1-\alpha)\,P_{r,m}(\log(1+V_i)), \qquad \alpha = 0.5
$$

Por construcción, $VS_i \in (0, 1]$, y se puede comparar entre rubros porque cada video se mide contra su propio grupo.

**Paso 5: etiqueta.**

$$
y_i = \mathbb{1}\left[\,VS_i \ge Q_{0.90}(VS \mid r, m)\,\right]
$$

Esto genera aproximadamente un 10 % de positivos en cada grupo.

```python
def with_engagement_score(lf: pl.LazyFrame, k: float, alpha: float, q: float) -> pl.LazyFrame:
    interaction = (
        pl.col("digg_count")
        + 2 * pl.col("comment_count")
        + 3 * pl.col("share_count")
        + 3 * pl.col("collect_count")
    )
    group = ("rubro", "month")
    pct = lambda c: pl.col(c).rank("average").over(group) / pl.len().over(group)

    return (
        lf.with_columns(
            interaction.alias("eng"),
            pl.col("created_at").dt.truncate("1mo").alias("month"),
        )
        .with_columns(
            (pl.col("eng").sum().over("rubro") / pl.col("play_count").sum().over("rubro")).alias("mu")
        )
        .with_columns(
            ((pl.col("eng") + k * pl.col("mu")) / (pl.col("play_count") + k)).alias("er"),
            pl.col("play_count").log1p().alias("log_views"),
        )
        .with_columns(
            (alpha * pct("er") + (1 - alpha) * pct("log_views")).alias("vs")
        )
        .with_columns(
            (pl.col("vs") >= pl.col("vs").quantile(q).over(group)).cast(pl.Int8).alias("viral")
        )
    )
```

**Limitación:** la etiqueta define "viral" en términos relativos. Se trata de una convención operativa del proyecto, y siempre habrá cerca de un 10 % de positivos, incluso en un mes con bajo desempeño general.

## 5. Modelo de tópicos y tendencias

### 5.1 Especificación

| Pregunta de la cátedra | Respuesta |
|---|---|
| **Problema** | Descubrir temas sin etiquetas previas y medir su crecimiento dentro de cada rubro. |
| **Datos** | Videos con rubro asignado y al menos 3 tokens útiles, en cualquier idioma. |
| **Variables** | `desc` para los tópicos; `created_at` y `rubro` para las tendencias. |
| **Algoritmo** | TF-IDF + LSA (TruncatedSVD) + MiniBatchKMeans, con un modelo por rubro. |
| **Evaluación** | Silhouette Score, estabilidad y revisión cualitativa de los términos. |

### 5.2 Preprocesamiento de texto

1. Pasar a minúsculas, y eliminar URLs y menciones con expresiones de Polars.
2. Conservar el contenido de los hashtags como tokens, sin el símbolo `#`.
3. Eliminar stopwords del idioma y hashtags genéricos como `fyp`, `viral` o `parati`, que no aportan información temática.
4. Eliminar del texto de cada rubro los hashtags semilla de la taxonomía, ya que describen al rubro en su conjunto y no a sus subtemas.
5. Descartar textos con menos de 3 tokens útiles. La proporción descartada se informa.

### 5.3 Entrenamiento

| Componente | Configuración usada |
|---|---|
| `TfidfVectorizer` | Unigramas, `min_df=5`, `max_df=0.5`, `max_features=30_000`, `sublinear_tf=True`, norma L2 |
| LSA | `TruncatedSVD(100)` seguido de `Normalizer` (norma L2) |
| Ajuste | Muestra de hasta 100.000 textos únicos por rubro, con `seed` |
| `MiniBatchKMeans` | `batch_size=4096`, `n_init=3`, `random_state` fijo |
| Selección de $k$ | Grilla $\{6, 8, 12, 16\}$, por Silhouette coseno sobre 10.000 documentos |
| Asignación | `predict` sobre todos los documentos del rubro, en lotes de 100.000 |
| Etiqueta | Los 3 términos de mayor peso del centroide (reconstruido con `inverse_transform`) |

**Cambio respecto del diseño inicial:**

- **Un modelo por rubro, no por rubro e idioma.** El español es el 6 % de los videos con rubro (88.068); dividirlo dejaba rubros con muy pocos documentos. Como los temas se apoyan sobre todo en hashtags, que suelen estar en inglés, los idiomas comparten clústeres.
- **LSA antes de k-means.** Sobre TF-IDF disperso, MiniBatchKMeans colapsaba en un clúster gigante y la estabilidad entre semillas era casi nula (ARI cercano a 0 en varios rubros). Con 100 componentes de LSA, los clústeres se reparten y el ARI sube a 0,14–0,34.
- **Unigramas.** Al quitar los hashtags semilla y las stopwords, los bigramas resultaban combinaciones sin sentido de palabras no contiguas.
- **Grilla de $k$ más chica y muestras menores.** Cada rubro se ajusta en segundos y la etapa completa tarda unos 3 minutos, dentro del límite de 15 minutos por etapa.
- **"Temas variados".** Los clústeres cuyo centroide tiene norma baja (menos de la mitad de la mediana) no tienen términos dominantes: se marcan con `variado` y no se informan como emergentes.

**Por qué este algoritmo:**

- Escala a millones de documentos, porque actualiza los centroides con lotes pequeños.
- Trabaja directamente sobre matrices dispersas.
- Como TF-IDF normaliza a norma L2, la distancia euclídea es equivalente a una función monótona de la similitud coseno.
- Los centroides se interpretan leyendo sus términos de mayor peso.

LDA es una alternativa más costosa a esta escala y, sobre textos muy cortos, suele tener dificultades por la poca coocurrencia de términos. DBSCAN no es práctico por su costo y su sensibilidad a la densidad en alta dimensión.

### 5.4 Métricas

**Silhouette Score** con distancia coseno:

$$
s(i) = \frac{b(i) - a(i)}{\max\{a(i), b(i)\}}
$$

donde $a(i)$ es la distancia media a los puntos de su propio clúster y $b(i)$, la del clúster ajeno más cercano. Se calcula sobre una muestra de 10.000 documentos, porque su costo crece cuadráticamente.

En texto disperso, los valores de Silhouette suelen ser bajos, por lo que esta métrica no decide por sí sola. Para elegir $k$ se complementa con:

- **Estabilidad:** índice de Rand ajustado entre corridas con distinta semilla.
- **Revisión cualitativa:** términos principales y ejemplos de cada clúster.

### 5.5 Detección de tendencias

Para el tópico $c$ del rubro $r$ en la semana $t$:

$$
s_{c,t} = \frac{n_{c,t}}{n_{r,t}}, \qquad
Z_{c,t} = \frac{s_{c,t} - \bar{s}_{c,[t-8,\,t-1]}}{\sigma_{c,[t-8,\,t-1]} + \varepsilon}
$$

Un tópico es **emergente** cuando $Z_{c,t} \ge 2$ y $n_{c,t} \ge 30$. La participación relativa $s_{c,t}$ evita confundir un cambio en la cantidad total de videos con una tendencia. Como el mecanismo de muestreo del dataset es desconocido, los resultados se describen como tendencias *del dataset*.

## 6. Clasificador de potencial de viralidad

### 6.1 Especificación

| Pregunta de la cátedra | Respuesta |
|---|---|
| **Problema** | Estimar, antes de publicar, la probabilidad de que un video alcance el 10 % superior de su rubro y mes. |
| **Datos** | Tabla analítica con rubro asignado y antigüedad de al menos 30 días. |
| **Objetivo** | $y_i$ de la [§4](#4-indicador-de-viralidad-engagement-score). |

### 6.2 Variables de entrada

**Control de fuga de información.** La etiqueta se calcula a partir de las métricas del propio video. Si esas métricas fueran variables de entrada, el modelo reconstruiría la fórmula y mostraría un resultado cercano a la perfección, pero inútil, porque esos datos no existen antes de publicar.

| Tipo | Variables | ¿Se usa? |
|---|---|---|
| Contenido | TF-IDF de `desc` y forma del texto | Sí |
| Formato y calendario | Duración, música original, hora y día | Sí |
| Contexto | Rubro, idioma y cuenta verificada | Sí |
| Engagement histórico | Medias móviles de `log_views` y `er` de los 20 videos previos del creador; cantidad de videos previos | Sí |
| Engagement del propio video | `play_count`, `digg_count`, `comment_count`, `share_count`, `collect_count`, y sus derivados `er` y `vs` | **No** |
| Calidad sin definición documentada | `vq_score` | **No**, hasta confirmar que está disponible antes de publicar |

```python
def with_creator_history(lf: pl.LazyFrame, window: int = 20, min_samples: int = 3) -> pl.LazyFrame:
    by_creator = {"partition_by": "user_id", "order_by": "created_at"}
    return lf.with_columns(
        *(
            pl.col(name)
            .shift(1)
            .rolling_mean(window_size=window, min_samples=min_samples)
            .over(**by_creator)
            .alias(f"hist_{name}")
            for name in ("log_views", "er")
        ),
        (pl.int_range(pl.len()).over(**by_creator)).cast(pl.Int32).alias("hist_videos"),
    )
```

`shift(1)` impide que un video use sus propias métricas. Los creadores sin historial reciben una imputación por mediana y una variable indicadora (`SimpleImputer(add_indicator=True)`).

**Control automático.** `src/features/content.py` define la lista `FORBIDDEN` (métricas del video, `er`, `vs`, `eng`, `log_views`, `mu`, `stats_time`, `measured_at`, `age_days`, `vq_score` y la etiqueta). `assert_no_leakage` se ejecuta antes de cada `fit`, y una prueba verifica que el modelo entrenado no recibe ninguna de esas columnas (`feature_names_in_`).

**Variables de calendario.** Hora y día de la semana entran como categorías (one-hot), no como seno y coseno: la regresión logística puede asignar un peso propio a cada franja, y el simulador puede recorrer las 24 horas con el mismo preprocesamiento.

**Fuga residual conocida.** Las métricas de los videos previos se capturaron en 2025, no en la fecha de publicación del video objetivo, y esto puede incluir interacciones posteriores. Además, `er` se suaviza con una media calculada sobre todo el rubro. Se medirá el efecto entrenando el modelo con y sin estas variables, y se reportarán ambos resultados. La versión sin historial es la referencia estricta de un video antes de su publicación.

### 6.3 Partición

| Conjunto | Criterio | Uso |
|---|---|---|
| Entrenamiento | Primer 70 % del tiempo | Ajuste |
| Validación | Siguiente 15 % | Hiperparámetros y umbral |
| Prueba | Último 15 % | Evaluación final; se usa una sola vez |

Los cortes se fijan por fecha de publicación. El vectorizador y demás preprocesadores se ajustan **solo con el conjunto de entrenamiento**. También se reportan métricas por separado para creadores no vistos durante el entrenamiento.

### 6.4 Modelos

| Modelo | Preparación | Configuración usada | Motivo |
|---|---|---|---|
| **Azar y prevalencia** | Ninguna | `DummyClassifier(strategy="prior")` | Piso mínimo de comparación |
| **Regresión logística** | TF-IDF de unigramas y bigramas (50.000 términos) + variables escaladas + one-hot | `lbfgs`, `class_weight="balanced"`, `C` ∈ {0,2; 1,0} elegido por PR-AUC en validación | Línea base escalable; coeficientes interpretables |
| **Random Forest** | El mismo TF-IDF reducido con TruncatedSVD de 100 componentes + variables | `n_estimators=150`, `min_samples_leaf=50`, `max_features="sqrt"`, `class_weight="balanced_subsample"` | Captura relaciones no lineales e interacciones entre variables |

Todo el preprocesamiento vive dentro de un `sklearn.Pipeline` con `ColumnTransformer`, serializado con `joblib`. El simulador carga ese mismo objeto, de modo que una publicación nueva pasa exactamente por las mismas transformaciones que el entrenamiento.

**Muestras.** La regresión logística se entrena con 400.000 videos del período de entrenamiento y Random Forest con 150.000, ambos estratificados por rubro y etiqueta con `seed` (`config/pipeline.yaml`). El muestreo ordena por el hash del `id` con la semilla, de forma declarativa y reproducible.

**Cambio respecto del diseño inicial:** Random Forest se entrena solo sin historial; la variante con historial se evalúa con regresión logística, que es la que se elige. Se redujeron árboles, componentes y filas para que la etapa `train` tarde unos 6 minutos con 16 GB de RAM.

**Calibración.** Con `class_weight="balanced"`, las probabilidades quedan infladas. El modelo elegido se calibra con `CalibratedClassifierCV(FrozenEstimator(modelo), method="sigmoid")` sobre validación, para que el porcentaje que muestra el simulador sea interpretable. La calibración es monótona: no cambia ROC-AUC ni PR-AUC.

**Modelo final sin historial.** Aunque la variante con historial del creador mide mejor, el modelo final no lo usa: el simulador no conoce la cuenta de quien lo usa, y el historial arrastra la fuga residual descrita en la [§6.2](#62-variables-de-entrada). Ambas variantes se reportan.

Random Forest usa SVD porque sus árboles rinden mal y consumen mucha memoria sobre decenas de miles de columnas dispersas. Se seleccionará Random Forest solo si su PR-AUC en validación supera a la regresión logística de forma suficiente para justificar su mayor costo; de lo contrario, se conservará el modelo más simple.

### 6.5 Métricas

Con un 10 % de positivos, la exactitud no es informativa: predecir siempre "no viral" alcanza cerca del 90 %.

| Métrica | Definición | Lectura |
|---|---|---|
| **ROC-AUC** | Probabilidad de que un positivo reciba mayor puntaje que un negativo | Capacidad de ordenamiento; 0,5 equivale al azar |
| **F1-Score** | $\dfrac{2PR}{P+R}$ | Balance entre precisión y exhaustividad en el umbral elegido |
| **Matriz de confusión** | VP, FP, FN, VN | Tipos concretos de error |
| **PR-AUC** (complementaria) | Área bajo la curva precisión-exhaustividad | Más sensible al desbalance; la referencia del azar es la prevalencia |
| **Calibración** (complementaria) | Curva de confiabilidad | Indica si la probabilidad mostrada en la UI es interpretable |

El umbral se elige maximizando F1 en validación y se aplica sin cambios en prueba. Todas las métricas se informan con intervalos de confianza bootstrap, y desglosadas por rubro e idioma.

### 6.6 Explicabilidad

Se reportan los coeficientes de la regresión logística y la importancia por permutación del Random Forest, medida como la caída de PR-AUC al barajar cada variable sobre 10.000 videos de validación. La permutación se implementó con `shuffle` de Polars porque `permutation_importance` de scikit-learn fallaba con el `OneHotEncoder` y pandas 3. Estas medidas describen asociaciones del modelo, no efectos causales: un término asociado a videos virales no vuelve viral a un video por el solo hecho de usarlo.

## 7. Resultados

Números de la corrida del 2 de diciembre de 2026 (`features`, `topics`, `train` y `evaluate`), leídos de `artifacts/metrics/`, `artifacts/trends/metrics_topics.json` y `artifacts/models/`. `ingest` no se repitió porque sus entradas no cambiaron.

| Resultado | Valor |
|---|---|
| Registros y tamaño procesados | 10.000.000 registros y 9,78 GB; 6.292.618 tras la limpieza |
| Cobertura de rubros | 23,01 % (1.447.906 videos), con la primera versión de la taxonomía |
| Precisión de la taxonomía en la muestra revisada | No medida: la revisión manual de 50 videos por rubro quedó pendiente (limitación) |
| Textos útiles para temas | 1.417.337; se descartaron 30.569 (2,11 %) con menos de 3 términos |
| Tendencias | 152 semanas y 225 temas emergentes ($Z \ge 2$) |

### 7.1 Temas por rubro

En todos los rubros, Silhouette creció con $k$ dentro de la grilla {6, 8, 12, 16} y se eligió $k = 16$. Los valores son bajos, como es habitual con textos cortos; por eso la elección también se apoyó en la estabilidad entre semillas (ARI) y en la revisión de los términos. Silhouette se mide con coseno sobre 10.000 documentos.

| Rubro | Docs de ajuste | $k$ | Silhouette | ARI entre semillas | Tema más grande |
|---|---:|---:|---:|---:|---:|
| Belleza | 100.000 | 16 | 0,114 | 0,312 | 13,4 % |
| Deportes | 100.000 | 16 | 0,118 | 0,271 | 21,4 % |
| Educación | 89.834 | 16 | 0,094 | 0,257 | 21,2 % |
| Finanzas | 52.849 | 16 | 0,100 | 0,261 | 16,7 % |
| Fitness | 78.868 | 16 | 0,097 | 0,267 | 15,7 % |
| Gastronomía | 100.000 | 16 | 0,107 | 0,224 | 16,4 % |
| Humor | 100.000 | 16 | 0,125 | 0,303 | 23,1 % |
| Moda | 100.000 | 16 | 0,105 | 0,343 | 20,6 % |
| Música | 100.000 | 16 | 0,117 | 0,245 | 15,6 % |
| Tecnología | 25.275 | 16 | 0,105 | 0,137 | 17,4 % |
| Viajes | 100.000 | 16 | 0,116 | 0,299 | 21,5 % |
| Videojuegos | 59.661 | 16 | 0,112 | 0,261 | 16,6 % |

Como validación cualitativa, los emergentes coinciden con eventos conocidos: el Eras Tour en marzo de 2023 ($Z$ = 18,5), iOS 18 en la semana de la WWDC, el iPad en septiembre de 2024 y WrestleMania.

### 7.2 Clasificador de viralidad

Cortes temporales: validación desde el 04/01/2025 y prueba desde el 07/03/2025 hasta el 23/05/2025. El entrenamiento usó una muestra estratificada de 400.012 de 1.013.533 videos (150.012 para Random Forest). En validación se eligió la regresión logística con $C = 0{,}2$ (PR-AUC 0,192 frente a 0,186 con $C = 1$ y 0,157 de Random Forest), se calibró con sigmoide y el umbral que maximiza F1 quedó en 0,131.

Métricas en prueba (217.187 videos, prevalencia 9,89 %), calculadas una sola vez:

| Modelo | ROC-AUC | PR-AUC | F1 |
|---|---:|---:|---:|
| Azar (prevalencia) | 0,500 | 0,099 | 0,180 |
| **Regresión logística calibrada (modelo final)** | **0,660** | **0,173** | **0,247** |
| Random Forest (sobre LSA) | 0,607 | 0,141 | 0,211 |
| Regresión logística con historial del creador | 0,725 | 0,264 | 0,309 |

El modelo final casi duplica la PR-AUC del azar (1,75×). Intervalos bootstrap del 95 % (200 remuestreos): ROC-AUC [0,656; 0,664] y PR-AUC [0,168; 0,177]. Con el umbral 0,131 se obtienen una precisión de 0,174, un recall de 0,425 y un Brier de 0,087 (azar: 0,089). La variante con historial es mejor, pero no se usa en el simulador (ver §6.4).

Matriz de confusión del modelo final en prueba:

| | Predicho no viral | Predicho viral |
|---|---:|---:|
| **Real no viral** | 152.515 (VN) | 43.198 (FP) |
| **Real viral** | 12.345 (FN) | 9.129 (VP) |

Desgloses en prueba (PR-AUC): creadores nuevos 0,146 frente a vistos 0,218; inglés 0,182, español 0,137 y otros idiomas 0,150. Por rubro, la PR-AUC va de 0,159 (humor) a 0,191 (finanzas), y la ROC-AUC de 0,634 (fitness) a 0,680 (deportes).

### 7.3 Tiempo y memoria

Con `POLARS_MAX_THREADS` en la mitad de los núcleos y prioridad baja. La memoria es el pico del proceso.

| Etapa | Tiempo | Memoria máxima |
|---|---:|---:|
| `ingest` (5/11, no se repitió) | 527,9 s | 10,05 GB |
| `features` | 28,9 s | 4,79 GB |
| `topics` | 170,3 s | 2,93 GB |
| `train` | 330,1 s | 4,55 GB |
| `evaluate` | 77,7 s | 2,64 GB |

Todas las etapas quedan por debajo de los 15 minutos y de los 16 GB de la máquina.

## 8. Interfaz gráfica

**Por qué Streamlit:** permite construir el panel directamente en Python, se integra con Plotly y ofrece caché para datos y modelos. Se adapta a una aplicación analítica de filtros y gráficos, sin necesidad de desarrollar un frontend aparte.

| Página | Contenido | Interacción |
|---|---|---|
| **Inicio** | Qué hace el panel, cifras del dataset y accesos a cada vista | Navegación |
| **Panorama** | KPIs con variación frente al promedio, evolución mensual, mapa de calor día × hora (hora argentina), hashtags y comparación entre rubros | Filtros globales; métrica de la evolución y de la comparación |
| **Tendencias** | Ranking de temas emergentes, tarjetas con términos y ejemplos reales, series de participación y explicación de "emergente" | Rubro, semana (con atajos a semanas con emergentes) y temas a comparar |
| **Simulador** | Medidor de probabilidad, semáforo frente a la base del rubro, factores que suman y restan, curvas "¿Y si…?" de hora y duración, y recomendaciones | Formulario, ejemplos precargados (también por `?ejemplo=receta`, `rutina` o `iphone`) y hashtags populares del rubro |
| **Modelos** | KPIs del modelo final, curvas ROC y PR, matriz de confusión explicada, calibración, comparación, métricas por rubro, idioma y creador, variables influyentes, métricas de los temas y limitaciones | Pestañas |

**Organización.** `app.py` define la navegación con `st.navigation`/`st.Page` y dibuja los filtros globales (rubro, período e idioma) en la barra lateral. Los filtros se guardan en `st.session_state`, se conservan al cambiar de página y tienen un botón "Restablecer filtros". El tema vive en `.streamlit/config.toml` y `style.py`; todos los gráficos usan una sola plantilla de Plotly (`charts.py`), con separadores argentinos y una paleta validada para daltonismo.

**Rendimiento.** La UI nunca lee `videos.parquet`: solo las tablas agregadas de `data/processed` y los artefactos. Las lecturas usan `st.cache_data` con la ruta como clave y el modelo, `st.cache_resource`. Cada interacción del simulador hace una sola predicción en lote (unas 80 variantes del mismo video), de modo que las vistas responden en menos de 1–2 s una vez cargado el modelo.

**Estados vacíos.** Si falta una tabla o un artefacto, la vista explica qué falta y muestra el comando exacto que lo genera, en lugar de un error.

El simulador deja claro que muestra una estimación basada en asociaciones históricas.

## 9. Pruebas y reproducibilidad

- **Score:** rango válido, valores conocidos en casos calculados a mano y aproximadamente 10 % de positivos por grupo.
- **No fuga:** cambiar las métricas de un video no altera su propio historial; la partición respeta el orden temporal; las columnas prohibidas no llegan al modelo.
- **Taxonomía:** el desempate es determinista y los videos sin coincidencias quedan como `null`.
- **Pureza:** las funciones no alteran su entrada.
- **Idioma y texto:** marcadores de español e inglés, empates, limpieza de URLs, menciones, hashtags genéricos y semillas, y descarte de textos con menos de 3 tokens.
- **Tendencias:** participación semanal con semanas sin videos y puntaje $Z$ calculado solo con semanas previas.
- **Interfaz:** pruebas de humo con `AppTest` para cada vista, sobre una instalación sintética que se genera ejecutando las etapas reales del pipeline (`features`, `topics`, `train`, `evaluate`) con parámetros chicos; también se prueban los estados vacíos, los filtros, el formato argentino y la lógica del simulador.
- **Reproducibilidad:** semillas y parámetros en `config/pipeline.yaml`, versiones fijadas en `uv.lock`, y metadatos de la corrida guardados junto a cada modelo.

## 10. Mejoras futuras

**Mejora propuesta para el informe: series de métricas por video.** Capturar snapshots a las 1, 6, 24 y 72 horas de publicación. Eliminaría la principal limitación actual, ya que permitiría usar engagement temprano sin fuga, predecir la evolución de un video y calcular el historial del creador con los datos disponibles en cada fecha.

Otras mejoras consideradas:

- **Embeddings multilingües:** reemplazar TF-IDF por Sentence-Transformers y BERTopic, para capturar sinónimos y ampliar la cobertura de idiomas.
- **Rubro aprendido:** entrenar un clasificador de rubro con la taxonomía como supervisión débil, para clasificar videos sin hashtags conocidos.
- **Boosting:** comparar con LightGBM o XGBoost, que manejan bien variables tabulares a gran escala.
- **Señales multimodales:** agregar audio, imagen y transcripciones.
- **Audiencia real:** incorporar seguidores para normalizar el engagement según el tamaño de la cuenta.
- **Multiplataforma:** agregar Instagram mediante un esquema común, y evaluar la transferencia entre plataformas.
- **Procesamiento incremental:** actualizar datos y tendencias por lotes periódicos, y monitorear la deriva de los modelos.
