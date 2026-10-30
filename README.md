# Detector de Tendencias Virales por Rubro

Un panel web que analiza millones de publicaciones de redes sociales para mostrar **qué funciona en cada rubro, qué temas están creciendo y qué potencial tiene una publicación antes de salir**.

Proyecto Final de Programación Declarativa, Python, Ciclo 2026. Universidad Blas Pascal.

**Integrantes:** Santiago Intili y Nicolas Rivero.

> **Estado actual:** en desarrollo, todavía sin código. Los comandos de este documento muestran cómo se usará el sistema cuando esté implementado. El avance se registra en [PLAN.md](PLAN.md).

## Qué problema resuelve

Las redes muestran cuántas vistas tuvo una publicación, pero no si ese número es bueno para su rubro ni qué temas están ganando terreno. Un millón de vistas no significa lo mismo en humor que en finanzas.

Este sistema compara cada publicación con otras de su mismo rubro y mes, y responde tres preguntas:

| Pregunta | Ejemplo de respuesta |
|---|---|
| ¿Qué funciona mejor en mi rubro? | Evolución de vistas y puntaje en gastronomía |
| ¿Qué temas están creciendo? | "Recetas con air fryer" gana participación esta semana |
| ¿Qué potencial tiene mi idea? | Probabilidad estimada de llegar al 10 % superior de su rubro |

## Cómo funciona

```text
Millones de         Limpieza y         Puntaje de          IA:                  Panel
publicaciones  ──►  rubro por    ──►   engagement    ──►   temas y         ──►  interactivo
(Parquet)           hashtags           relativo            predicción           (Streamlit)
```

1. **Carga y limpia** los datos, descartando anuncios y publicaciones sin vistas o demasiado recientes.
2. **Asigna un rubro** a partir de los hashtags: `#receta` corresponde a gastronomía y `#gym`, a fitness.
3. **Calcula un puntaje** de 0 a 1 según la interacción y el alcance frente a publicaciones comparables.
4. **Agrupa textos parecidos** con TF-IDF y MiniBatchKMeans, para descubrir temas y medir cuáles crecen.
5. **Entrena un clasificador** que aprende qué tenían en común las publicaciones del 10 % superior.
6. **Muestra todo** en un panel con filtros y gráficos.

### Qué verás en el panel

| Pantalla | Qué ingresas | Qué obtienes |
|---|---|---|
| **Panorama** | Rubro, período e idioma | Vistas, puntaje típico y evolución |
| **Tendencias** | Rubro y semana | Temas en crecimiento y palabras clave |
| **Simulador** | Texto, hashtags, duración, rubro y horario | Probabilidad estimada y factores que más influyen |
| **Modelos** | Modelo a revisar | Qué tan bien predice y sus limitaciones |

La probabilidad del simulador se basa en patrones históricos del dataset. Es una orientación, no una garantía de alcance.

## Puesta en marcha

Necesitas Python 3.12, 16 GB de RAM (recomendado) y espacio libre para el dataset.

**1. Instala las dependencias**

Con [uv](https://docs.astral.sh/uv/) (recomendado):

```bash
git clone <URL_DEL_REPOSITORIO>
cd Final-PD
uv sync --extra dev
```

O con `venv` y `pip`:

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1      # Windows (PowerShell)
source .venv/bin/activate       # Linux o macOS
pip install -e ".[dev]"
```

**2. Descarga los datos**

```bash
uv run hf download The-data-company/TikTok-10M --repo-type dataset --local-dir data/raw/tiktok_10m
```

Si te pide autenticación, ejecuta antes `uv run hf auth login`.

**3. Procesa los datos y entrena los modelos**

```bash
uv run python -m src.pipeline.run --stage all
```

También puedes ejecutar cada etapa por separado, cambiando `all` por `ingest`, `features`, `topics`, `train` o `evaluate`.

**4. Abre el panel**

```bash
uv run streamlit run src/ui/app.py
```

**Para correr las pruebas:**

```bash
uv run pytest
```

Si usas `venv`, omite `uv run` en todos los comandos.

## Los datos

La fuente inicial es [`The-data-company/TikTok-10M`](https://huggingface.co/datasets/The-data-company/TikTok-10M), de Hugging Face.

| Aspecto | Detalle |
|---|---|
| **Registros** | ~6,65 millones, según el visor de Hugging Face (el nombre dice 10M) |
| **Atributos** | 55 |
| **Formato** | Parquet |
| **Tamaño y período** | No publicados; se medirán al cargar los datos |
| **Licencia** | Figura como `other`, sin términos visibles; pendiente de confirmar |

Las variables más importantes son:

- **Texto:** `desc` (descripción) y `challenges` (hashtags).
- **Métricas:** `play_count`, `digg_count`, `comment_count`, `share_count` y `collect_count`.
- **Tiempo:** `create_time` (publicación) y `stats_time` (captura de métricas).
- **Contexto:** `user_id`, `duration`, `music_original`, `is_ad` y `user_verified`.

**Lo que el dataset no trae y cómo se resuelve:**

| Falta | Solución |
|---|---|
| Rubro | Se deduce de los hashtags con una taxonomía propia |
| Idioma | Se detecta en una etapa del pipeline |
| Seguidores | El engagement se mide en relación con las vistas |
| Métricas a lo largo del tiempo | Se trabaja con una sola captura por video; queda como mejora futura |

No se sabe cómo se seleccionaron los videos del dataset, de modo que las tendencias describen este conjunto de datos y no necesariamente a toda la plataforma.

**Próxima ampliación:** el plan incluye sumar publicaciones de Instagram mediante el [Instagram Influencer Dataset](https://github.com/ksb2043/instagram_influencer_dataset), si se confirman sus condiciones de uso. Los detalles están en [PLAN.md](PLAN.md#fase-7-ampliación-a-publicaciones-de-instagram-opcional).

## Por qué es programación declarativa

Un programa declarativo dice **qué resultado se quiere** y deja que el motor decida **cómo obtenerlo**. La Lazy API de Polars funciona así:

```python
resultado = (
    pl.scan_parquet("data/raw/tiktok_10m/**/*.parquet")  # Todavía no lee los datos
    .pipe(clean)                                         # Describe la limpieza
    .pipe(assign_rubro, taxonomy)                        # Describe el rubro
    .pipe(with_engagement_score)                         # Describe el puntaje
)

print(resultado.explain())                                # Muestra el plan optimizado
resultado.sink_parquet("data/processed/videos.parquet")   # Recién aquí se ejecuta
```

| Principio | Cómo se cumple |
|---|---|
| **Se describe el resultado** | `filter`, `group_by` y `with_columns` construyen un plan; no recorren filas. |
| **Evaluación diferida** | Nada se ejecuta hasta llamar a `collect` o `sink_parquet`. |
| **El motor decide cómo** | El optimizador puede adelantar filtros, leer solo las columnas necesarias y paralelizar. |
| **Sin mutación de estado** | Cada operación devuelve un `LazyFrame` nuevo y no modifica el original. |
| **Composición de funciones** | Cada etapa es una función pura que se encadena con `.pipe()`. |

**Dónde termina lo declarativo:** entrenar un modelo en scikit-learn es imperativo y guarda estado. Por eso esa parte queda aislada en `src/models`, separada del procesamiento de datos.

## Tecnologías

| Necesidad | Herramienta |
|---|---|
| Procesamiento de datos | Polars (Lazy API) |
| Temas y tendencias | TF-IDF + MiniBatchKMeans (scikit-learn) |
| Predicción de viralidad | Regresión logística y Random Forest (scikit-learn) |
| Interfaz y gráficos | Streamlit y Plotly |

## Más documentación

- [PLAN.md](PLAN.md): fases de implementación y bitácora de progreso.
- [ARCHITECTURE.md](ARCHITECTURE.md): diseño técnico, fórmulas y especificación de los modelos.
- [STRUCTURE.md](STRUCTURE.md): organización del repositorio.
