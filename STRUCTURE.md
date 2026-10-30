# Estructura del repositorio

> **Estado:** estructura objetivo. Este árbol define el contrato de implementación. A la fecha, el repositorio solo contiene la documentación y el enunciado de la cátedra.

## Árbol de directorios

```text
Final-PD/
├── README.md                     # Presentación, instalación y ejecución
├── STRUCTURE.md                  # Este documento
├── ARCHITECTURE.md               # Diseño técnico alineado al informe de cátedra
├── PLAN.md                       # Plan de implementación y bitácora de progreso
├── Proyecto-Final-Prog-Declarativa.pdf   # Enunciado de la cátedra
├── pyproject.toml                # Dependencias y configuración de herramientas
├── uv.lock                       # Versiones exactas de dependencias
├── .gitignore                    # Excluye data/ y artifacts/, salvo los .gitkeep
│
├── config/
│   ├── pipeline.yaml             # Rutas, umbrales, pesos y semillas
│   └── rubros.yaml               # Taxonomía: hashtag → rubro
│
├── data/                         # No versionado
│   ├── raw/tiktok_10m/           # Parquet original; inmutable
│   ├── interim/                  # Salidas intermedias: limpieza, idioma, rubro
│   └── processed/                # Tablas analíticas y features
│
├── artifacts/                    # No versionado
│   ├── models/                   # Vectorizadores y modelos serializados
│   ├── metrics/                  # Métricas de evaluación en JSON
│   └── trends/                   # Tópicos y tendencias precalculados en Parquet
│
├── reports/
│   ├── informe_final.md          # Informe de la cátedra
│   └── figures/                  # Figuras exportadas para el informe
│
├── src/
│   ├── __init__.py
│   ├── config.py                 # Carga y valida la configuración
│   │
│   ├── data/
│   │   ├── schema.py             # Esquema esperado y columnas utilizadas
│   │   ├── ingest.py             # scan_parquet y validación del esquema
│   │   ├── clean.py              # Filtrado, tipado y antigüedad del video
│   │   ├── language.py           # Detección de idioma; tabla id → idioma
│   │   ├── taxonomy.py           # Asignación de rubro mediante join
│   │   └── profiling.py          # Registros, atributos, tamaño y nulos
│   │
│   ├── features/
│   │   ├── engagement.py         # Engagement Score y etiqueta de viralidad
│   │   ├── content.py            # Features de texto, hashtags, música y calendario
│   │   ├── creator.py            # Historial del creador sin fuga temporal
│   │   ├── aggregates.py         # Indicadores por rubro y período
│   │   ├── trends.py             # Participación semanal y crecimiento de tópicos
│   │   └── text.py               # Normalización de texto y TF-IDF
│   │
│   ├── models/
│   │   ├── topics.py             # MiniBatchKMeans por rubro y selección de k
│   │   ├── virality.py           # Regresión logística y Random Forest
│   │   ├── splits.py             # Partición temporal
│   │   ├── evaluate.py           # Silhouette, ROC-AUC, PR-AUC, F1 y matriz de confusión
│   │   └── registry.py           # Guardado y carga de modelos y metadatos
│   │
│   ├── pipeline/
│   │   └── run.py                # CLI: ingest, features, topics, train, evaluate, all
│   │
│   └── ui/
│       ├── app.py                # Entrada de Streamlit
│       ├── state.py              # Lecturas y modelos cacheados
│       ├── charts.py             # Funciones que devuelven figuras de Plotly
│       └── pages/
│           ├── 1_Panorama.py     # Indicadores por rubro y período
│           ├── 2_Tendencias.py   # Tópicos emergentes por rubro
│           ├── 3_Simulador.py    # Inferencia de potencial de viralidad
│           └── 4_Modelos.py      # Métricas y explicación de los modelos
│
└── tests/
    ├── conftest.py               # Fixtures con LazyFrames sintéticos
    ├── data/                     # Limpieza, esquema y taxonomía
    ├── features/                 # Score, etiqueta y no fuga temporal
    ├── models/                   # Partición, entrenamiento mínimo y métricas
    └── ui/                       # Humo con streamlit.testing
```

## Rol de cada módulo

| Módulo | Responsabilidad | Regla de diseño |
|---|---|---|
| `src/data` | Lee el dataset, valida su esquema, limpia los registros y combina las tablas de idioma y rubro. | Funciones `LazyFrame -> LazyFrame`, salvo la escritura de resultados. |
| `src/features` | Construye el score, la etiqueta, las variables y los indicadores. | Sin estado ni mutaciones. Las funciones se componen con `.pipe()`. |
| `src/models` | Entrena, selecciona y evalúa los modelos. | Único lugar con estado de entrenamiento (`fit`). Recibe datos ya materializados. |
| `src/pipeline` | Orquesta las etapas y decide cuándo materializar. | No contiene reglas de negocio. |
| `src/ui` | Presenta resultados y ejecuta inferencia. | Lee `data/processed` y `artifacts`. No entrena ni procesa el dataset crudo. |
| `tests` | Verifica transformaciones y contratos con datos sintéticos. | No requiere descargar el dataset. |

## Dirección de las dependencias

```text
ui ───────────► models ───► features ───► data ───► config
pipeline ─────► models, features, data
```

Las dependencias van en un solo sentido: `data` y `features` nunca importan `models` ni `ui`.

## Convenciones

- **Datos crudos inmutables:** `data/raw` nunca se modifica. Todo resultado se puede regenerar con el pipeline.
- **Sin datos en Git:** el dataset y los artefactos pesados no se versionan ni se redistribuyen.
- **Parámetros fuera del código:** umbrales, pesos y semillas se definen en `config/pipeline.yaml`.
- **Materialización explícita:** `collect` y `sink_parquet` solo se invocan desde `src/pipeline`, `src/models` y `src/ui/state.py`.
