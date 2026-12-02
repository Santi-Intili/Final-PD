# Estructura del repositorio

> **Estado:** estructura implementada (2/12/2026). Solo falta `reports/informe_final.md`, que se redacta aparte.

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
├── .streamlit/config.toml        # Tema del panel: colores, tipografía y bordes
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
│   ├── models/                   # Clasificadores (joblib), métricas, curvas y desgloses
│   │   └── topics/               # Un modelo de tópicos por rubro
│   ├── metrics/                  # Tiempo y memoria de cada etapa (run_*.json)
│   └── trends/                   # Tópicos, tendencias semanales y metrics_topics.json
│
├── reports/
│   ├── informe_final.md          # Informe de la cátedra (pendiente)
│   ├── perfil_dataset.json       # Perfil del dataset crudo
│   ├── idiomas.json              # Distribución de idiomas detectados
│   ├── cobertura_rubros.json     # Cobertura de la taxonomía y positivos
│   └── plan_explain.txt          # Plan de Polars con y sin optimizar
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
│   │   ├── content.py            # Variables del clasificador y lista de columnas prohibidas
│   │   ├── creator.py            # Historial del creador sin fuga temporal
│   │   ├── aggregates.py         # Indicadores por rubro y período
│   │   ├── trends.py             # Participación semanal y crecimiento de tópicos
│   │   └── text.py               # Limpieza de texto, stopwords y documentos para tópicos
│   │
│   ├── models/
│   │   ├── topics.py             # TF-IDF + LSA + MiniBatchKMeans por rubro y selección de k
│   │   ├── virality.py           # Pipeline de sklearn: Dummy, regresión logística y Random Forest
│   │   ├── splits.py             # Partición temporal y muestreo estratificado
│   │   ├── dataset.py            # Arma cada partición a partir de la tabla analítica
│   │   ├── training.py           # Etapas train y evaluate: selección, calibración y reportes
│   │   ├── evaluate.py           # ROC-AUC, PR-AUC, F1, umbral, curvas e intervalos bootstrap
│   │   └── registry.py           # Guardado y carga de modelos y metadatos
│   │
│   ├── pipeline/
│   │   └── run.py                # CLI: ingest, features, topics, train, evaluate, all
│   │
│   └── ui/
│       ├── app.py                # Entrada: st.navigation, estilo y filtros globales
│       ├── state.py              # Lecturas cacheadas, modelo cacheado y filtros de la barra lateral
│       ├── style.py              # CSS, formato argentino de números y componentes (KPI, insight…)
│       ├── charts.py             # Plantilla de Plotly y funciones que devuelven figuras
│       ├── insights.py           # Conclusiones automáticas en lenguaje natural
│       ├── schedule.py           # Paso de día y hora UTC a hora argentina
│       ├── simulator.py          # Lógica del simulador, sin Streamlit
│       └── vistas/               # No se llama pages/ para que Streamlit no la autodescubra
│           ├── inicio.py         # Portada con KPIs y accesos
│           ├── panorama.py       # Indicadores, mapa de calor y comparación entre rubros
│           ├── tendencias.py     # Temas emergentes por rubro y semana
│           ├── simulador.py      # Formulario y estimación de potencial
│           └── modelos.py        # Métricas, curvas y limitaciones de los modelos
│
└── tests/
    ├── conftest.py               # Fixtures con LazyFrames sintéticos
    ├── data/                     # Limpieza, esquema y taxonomía
    ├── features/                 # Score, etiqueta y no fuga temporal
    ├── models/                   # Tópicos, partición, no fuga, entrenamiento mínimo y métricas
    └── ui/                       # AppTest de cada vista sobre una instalación sintética,
                                  # formato, insights y simulador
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
- **Materialización explícita:** `collect` y `sink_parquet` solo se invocan desde `src/pipeline`, `src/models` y `src/ui` (sobre tablas agregadas o las pocas filas del simulador; nunca sobre `videos.parquet`).
