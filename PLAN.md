# Plan de implementación y bitácora

Guía de trabajo del proyecto: qué se construye, en qué orden y cómo se sabe que cada parte está terminada. El diseño técnico detallado está en [ARCHITECTURE.md](ARCHITECTURE.md).

**Cómo mantener este documento:** al avanzar, marca las tareas, actualiza la tabla de estado y agrega una entrada a la [bitácora](#bitácora-de-progreso).

## Estado general

**Fase actual:** Fase 8, informe y cierre.
**Próximo hito:** entrega final, viernes 4 de diciembre de 2026.
**Entrega final:** viernes 4 de diciembre de 2026.
**Integrantes:** Santiago Intili y Nicolas Rivero.

| Fase | Objetivo | Estado |
|---|---|---|
| 0 | Base del proyecto | Completa |
| 1 | Conocer y validar los datos | Completa (licencia sin confirmar) |
| 2 | Pipeline declarativo | Completa (sin revisión manual de rubros) |
| 3 | Puntaje y variables | Completa (sin análisis de sensibilidad) |
| 4 | Temas y tendencias | Completa |
| 5 | Clasificador de viralidad | Completa |
| 6 | Interfaz gráfica | Completa |
| 7 | Ampliación a Instagram (opcional) | Omitida; queda como mejora futura |
| 8 | Informe y cierre | En curso |

**Estados posibles:** Pendiente, En curso, Bloqueada, Completa y Omitida. Lo que figura entre paréntesis quedó sin hacer y se informa como limitación.

## Calendario

| Período | Foco | Resultado esperado |
|---|---|---|
| 30/10 al 05/11 | Fases 0 y 1; inicio de la Fase 2 | **Avance del jueves 5/11** |
| 06/11 al 12/11 | Cierre de la Fase 2; Fase 3 | Tabla analítica completa |
| 13/11 al 19/11 | Fase 4; inicio de la Fase 5 | Temas y tendencias por rubro |
| 20/11 al 26/11 | Cierre de la Fase 5; Fase 6 | Clasificador evaluado y panel inicial |
| 27/11 al 04/12 | Cierre de la Fase 6; Fase 8 | **Entrega final del viernes 4/12** |

Instagram (Fase 7) no tiene un período reservado; ver su condición para empezar.

### Alcance del avance del 5/11

No requiere interfaz. El objetivo es mostrar una base que ya procesa datos reales:

- [x] Repositorio instalable, con estructura y pruebas (Fase 0).
- [x] Dataset descargado y perfil real: registros, atributos, tamaño, período y nulos (Fase 1).
- [x] Primera versión de `clean` y `assign_rubro`, ejecutada con el dataset real (Fase 2).
- [x] Salida de `explain()` que demuestre el plan optimizado de Polars (Fase 2).
- [x] Primer agregado por rubro, con su cobertura (Fase 2).

**Para consultar en la presentación:** si la cátedra acepta `TikTok-10M`, cuya licencia figura como `other` y sin términos visibles.

## Primeros pasos

1. Crear la base del proyecto (Fase 0).
2. Descargar el dataset y verificar los formatos de `challenges`, `stats_time` e `is_ad` (Fase 1).
3. Escribir el perfil del dataset y decidir si continúa como fuente principal (Fase 1).
4. Implementar la primera versión de `clean` y `assign_rubro`, y correrla con los datos reales (Fase 2).
5. Preparar el material del avance del 5/11.

## Especificación

### Objetivo

Construir una aplicación en Python que procese millones de publicaciones, detecte tendencias por rubro y estime el potencial de viralidad de una publicación, mediante un panel interactivo.

### Alcance

| Incluido | Fuera de alcance |
|---|---|
| Datos históricos de TikTok | Recolección de datos en tiempo real |
| Rubros derivados de hashtags | Análisis de imágenes, audio o video |
| Textos en español e inglés | Otros idiomas |
| Temas y tendencias por rubro | Recomendaciones personalizadas por cuenta |
| Estimación antes de publicar | Predicción con métricas tempranas |
| Instagram, si se aprueba en la Fase 7 | Comparación directa de métricas entre plataformas |

### Requisitos

| ID | Requisito | Origen | Fase |
|---|---|---|---|
| R1 | Trabajar con un dataset de tamaño significativo y documentar su origen, registros, atributos, tamaño y contenido | Cátedra | 1 |
| R2 | Demostrar filtrado, selección, transformación, agrupamiento, agregación, ordenamiento, combinación, nuevas variables y análisis estadístico | Cátedra | 2 y 3 |
| R3 | Aplicar un enfoque declarativo con pipelines de transformación | Cátedra | 2 y 3 |
| R4 | Incorporar al menos un modelo de IA y justificar la elección del algoritmo | Cátedra | 4 y 5 |
| R5 | Explicar problema, datos, variables, entrenamiento, evaluación y resultados de cada modelo | Cátedra | 4, 5 y 8 |
| R6 | Ofrecer una interfaz gráfica funcional y justificar la tecnología | Cátedra | 6 |
| R7 | Entregar repositorio con el código e informe con los 10 puntos solicitados | Cátedra | 8 |
| R8 | Evitar que el clasificador use datos no disponibles antes de publicar | Proyecto | 3 y 5 |
| R9 | Poder regenerar todos los resultados desde los datos crudos | Proyecto | 0 a 8 |

### Definición de terminado

Una fase está completa cuando:

- Se cumplen sus criterios de salida.
- Sus pruebas pasan con `uv run pytest`.
- Los cambios están commiteados y la bitácora, actualizada.
- Si se modificó el diseño, `ARCHITECTURE.md` refleja el cambio.

## Fases

```text
0 Base ─► 1 Datos ─► 2 Pipeline ─► 3 Puntaje y variables ─┬─► 4 Temas ──────┬─► 6 Interfaz ─► 8 Cierre
                                                          └─► 5 Clasificador ┘        ▲
                                         7 Instagram (opcional, solo con el núcleo listo) ┘
```

### Fase 0: Base del proyecto

**Objetivo:** dejar un repositorio instalable y probado.

- [x] Crear `pyproject.toml` con dependencias y extra `dev`.
- [x] Generar `uv.lock` y fijar Python 3.12.
- [x] Crear `.gitignore`, que excluya `data/`, `artifacts/` y `.venv/`.
- [x] Crear la estructura de [STRUCTURE.md](STRUCTURE.md).
- [x] Crear `config/pipeline.yaml` y `src/config.py`.
- [x] Crear `src/pipeline/run.py` con sus etapas vacías.
- [x] Agregar una prueba mínima.
- [x] Hacer el primer commit (documentación inicial).

**Criterios de salida:**

- Una instalación limpia funciona con `uv sync --extra dev`.
- `uv run pytest` pasa.
- `git status` no muestra datos ni artefactos.

### Fase 1: Conocer y validar los datos

**Objetivo:** confirmar que el dataset sirve, antes de construir sobre él.

- [ ] Confirmar las condiciones de uso del dataset.
- [x] Descargar el dataset en `data/raw/tiktok_10m/`.
- [x] Escribir `src/data/schema.py` con el esquema real.
- [x] Verificar los formatos de `challenges`, `stats_time` e `is_ad`.
- [x] Escribir `src/data/profiling.py`: registros, atributos, tamaño, fechas, nulos y duplicados.
- [x] Revisar `vq_score` y decidir si se puede usar: no se usa, porque no está documentado que exista antes de publicar.
- [x] Estimar cuántos videos tienen hashtags, texto y, al menos, 30 días de antigüedad.
- [x] Guardar el perfil en `reports/`.

**Criterios de salida:**

- Los valores reales de registros, tamaño y período reemplazan las estimaciones en el README.
- Queda registrada la decisión de seguir con este dataset o cambiarlo.
- Hay suficientes filas utilizables para el análisis por rubro y mes.

**Si falla:** volver a evaluar las fuentes antes de pasar a la Fase 2. `tiagozip/tiktok` es una alternativa con columna de idioma, pero pesa 1,58 TB en total, tiene acceso restringido y se debería revisar su licencia.

### Fase 2: Pipeline declarativo

**Objetivo:** convertir los datos crudos en una tabla limpia, con rubro e idioma.

- [x] Implementar `clean` y sus pruebas.
- [ ] Definir el formato común, con columnas como `platform` y `post_type`, para admitir otras fuentes. Se omitió junto con la Fase 7.
- [x] Crear `config/rubros.yaml` con la taxonomía inicial.
- [x] Implementar `assign_rubro` y sus pruebas.
- [x] Implementar la detección de idioma y generar la tabla `id → idioma`.
- [x] Combinar las tablas y escribir el resultado con `sink_parquet`.
- [ ] Revisar a mano una muestra por rubro para estimar la precisión de la taxonomía.
- [x] Guardar ejemplos de `explain()`, con y sin optimización, para el informe.
- [x] Medir tiempo y memoria en la corrida completa.

**Criterios de salida:**

- El pipeline corre de principio a fin sobre todo el dataset.
- Cobertura y precisión de rubros están medidas y son aceptables para el análisis.
- Las transformaciones no usan `map_elements`.

### Fase 3: Puntaje y variables

**Objetivo:** obtener la tabla analítica lista para los modelos y el panel.

- [x] Implementar `with_engagement_score` y su etiqueta.
- [x] Probar los valores con casos calculados a mano.
- [ ] Analizar la sensibilidad de la etiqueta a pesos, `k` y `α`.
- [x] Implementar las variables de contenido y calendario.
- [x] Implementar `with_creator_history` y su prueba de no fuga.
- [x] Implementar los agregados por rubro y período.
- [x] Definir la partición temporal.

**Criterios de salida:**

- Hay cerca de un 10 % de positivos por rubro y mes.
- Una prueba confirma que las métricas de un video no alteran su propio historial.
- Los parámetros elegidos quedan justificados en `ARCHITECTURE.md`.

### Fase 4: Temas y tendencias

**Objetivo:** descubrir temas por rubro y detectar los emergentes.

- [x] Implementar la limpieza de texto, incluida la lista de hashtags genéricos.
- [x] Entrenar primero con un solo rubro para validar el enfoque.
- [x] Buscar `k` con Silhouette, estabilidad y revisión de términos.
- [x] Extender el entrenamiento a todos los rubros (un modelo por rubro; ver D12).
- [x] Asignar un tema a cada publicación.
- [x] Calcular participación semanal y puntaje `Z`.
- [x] Guardar resultados en `artifacts/trends/`.

**Criterios de salida:**

- Silhouette y estabilidad están registradas por rubro.
- Los temas principales de cada rubro se pueden interpretar al leer sus términos y ejemplos.
- Se validaron a mano algunos temas emergentes con publicaciones reales.

### Fase 5: Clasificador de viralidad

**Objetivo:** estimar el potencial de una publicación usando solo datos disponibles antes de publicarla.

- [x] Implementar la partición temporal y sus pruebas.
- [x] Agregar una prueba que impida el ingreso de columnas prohibidas.
- [x] Entrenar `DummyClassifier` como referencia.
- [x] Entrenar la regresión logística con y sin historial del creador.
- [ ] Entrenar Random Forest con y sin historial del creador. Solo sin historial (ver D15).
- [x] Elegir modelo y umbral en validación.
- [x] Evaluar en prueba una sola vez: ROC-AUC, PR-AUC, F1, matriz de confusión y calibración.
- [x] Desglosar resultados por rubro, idioma y creadores no vistos.
- [x] Guardar modelo, metadatos y métricas.

**Criterios de salida:**

- El modelo elegido supera a la referencia en PR-AUC, o se documenta que el contenido no predice lo suficiente.
- Los resultados con y sin historial están reportados.
- La elección del algoritmo queda justificada con datos.

Un resultado modesto es válido si está bien medido. **Sospechar de un ROC-AUC muy alto:** suele indicar fuga de información.

### Fase 6: Interfaz gráfica

**Objetivo:** hacer que todo lo anterior se pueda usar desde el panel.

- [x] Crear `src/ui/app.py`, `state.py` y `charts.py`.
- [x] Implementar la página Panorama.
- [x] Implementar la página Tendencias.
- [x] Implementar la página Simulador, con un aviso sobre sus límites.
- [x] Implementar la página Modelos.
- [x] Manejar los casos sin datos y los artefactos faltantes.
- [x] Agregar pruebas de humo con `streamlit.testing`.

**Criterios de salida:**

- Las cuatro páginas funcionan con datos reales, en una instalación limpia.
- Los filtros responden en un tiempo aceptable para una demostración.
- El simulador usa exactamente el mismo preprocesamiento que el entrenamiento.

### Fase 7: Ampliación a publicaciones de Instagram (opcional)

**Objetivo:** sumar publicaciones de Instagram mediante el formato común.

**Condición para empezar:** Fases 0 a 5 completas, Fase 6 avanzada y condiciones de uso confirmadas, a más tardar el 27/11. Si no se cumple, esta fase se omite y se presenta como mejora futura.

- [ ] Revisar el acceso y las condiciones del [Instagram Influencer Dataset](https://github.com/ksb2043/instagram_influencer_dataset).
- [ ] Descargar solo los metadatos JSON (~37 GB), sin las imágenes.
- [ ] Convertir los JSON a Parquet.
- [ ] Mapear los datos al formato común.
- [ ] Definir el puntaje sin vistas, si se confirma que no están disponibles.
- [ ] Comparar sus 9 categorías con los rubros de la taxonomía.
- [ ] Entrenar modelos específicos para esta plataforma.
- [ ] Agregar un selector de plataforma al panel.

**Criterios de salida:**

- Cada publicación se compara solo con publicaciones de su misma plataforma y tipo.
- El panel indica que estos datos corresponden a influencers y no a toda la plataforma.
- El flujo de TikTok sigue funcionando.

### Fase 8: Informe y cierre

**Objetivo:** dejar la entrega lista.

- [x] Completar los resultados en `ARCHITECTURE.md` (§7).
- [ ] Redactar `reports/informe_final.md` con los 10 puntos de la cátedra.
- [ ] Incorporar figuras y capturas del panel.
- [ ] Probar el README desde cero, en un entorno limpio.
- [x] Ejecutar todo el pipeline y todas las pruebas (salvo `ingest`, que no cambió desde el 5/11).
- [ ] Preparar y ensayar la demostración.
- [ ] Publicar el repositorio y verificar el acceso de la cátedra.

**Criterios de salida:**

- Cada requisito de la especificación está cumplido y es verificable.
- Todos los valores del informe provienen de la corrida final.

## Riesgos

| Riesgo | Impacto | Respuesta |
|---|---|---|
| La licencia del dataset no permite el uso previsto | Alto | Resolverlo en la Fase 1, antes de construir sobre él |
| Pocas publicaciones quedan con rubro | Alto | Ampliar la taxonomía o reducir los rubros |
| Falta de memoria al usar ventanas `.over()` | Medio | Procesar por partes o trabajar con una muestra documentada |
| Los temas son poco interpretables | Medio | Mejorar la limpieza y el filtro de hashtags genéricos |
| El contenido predice poco la viralidad | Medio | Reportarlo honestamente; las tendencias siguen aportando valor |
| Falta tiempo para Instagram | Bajo | Presentarlo como mejora futura |

## Registro de decisiones

| ID | Fecha | Decisión | Motivo |
|---|---|---|---|
| D1 | 2026-10-30 | Proyecto n.º 9 de la cátedra, con Polars, scikit-learn y Streamlit | Definido al iniciar el proyecto |
| D2 | 2026-10-30 | `TikTok-10M` como fuente inicial | Combina escala, texto y métricas; sujeto a confirmar su licencia |
| D3 | 2026-10-30 | Las métricas del propio video no entran al clasificador | Se usan para calcular la etiqueta y producirían fuga de información |
| D4 | 2026-10-30 | Rubro derivado de hashtags | El dataset no incluye esa columna |
| D5 | 2026-10-30 | Instagram como fase opcional, cuando gran parte del sistema esté funcionando | Amplía el alcance sin poner en riesgo la entrega |
| D6 | 2026-10-30 | El avance del 5/11 muestra el procesamiento de datos reales, sin interfaz | La interfaz no se requiere para esa fecha |
| D7 | 2026-11-04 | Se suma una primera versión del panel al avance del 5/11; reemplaza parcialmente a D6 | Se pidió que el sistema fuera más visual |
| D8 | 2026-11-04 | `data/` y `artifacts/` pueden vivir fuera del repositorio mediante `FINAL_PD_HOME` | El repositorio está en OneDrive y el dataset pesa 9,8 GB |
| D9 | 2026-11-04 | El pipeline usa la mitad de los núcleos y prioridad baja | La primera corrida saturó la máquina |
| D10 | 2026-12-02 | Idioma por heurística de palabras frecuentes, vectorizada en Polars, en una tabla aparte que se combina con un join | Sin `map_elements` ni librerías por fila; demuestra la combinación de datasets |
| D11 | 2026-12-02 | Temas con TF-IDF + LSA (100 componentes) + MiniBatchKMeans y unigramas | Sin LSA, k-means colapsaba y era inestable entre semillas; los bigramas perdían sentido al quitar semillas |
| D12 | 2026-12-02 | Un modelo de temas por rubro, no por rubro e idioma | El español es el 6 % de los videos con rubro; los hashtags comparten idioma |
| D13 | 2026-12-02 | Hora y día como categorías (one-hot), no cíclicas | Peso propio por franja y "¿Y si…?" directo en el simulador |
| D14 | 2026-12-02 | El modelo final se calibra con sigmoide en validación | `class_weight="balanced"` infla las probabilidades que muestra el simulador |
| D15 | 2026-12-02 | El modelo final no usa el historial del creador; la variante con historial se reporta aparte | El simulador no conoce la cuenta y el historial tiene fuga residual; Random Forest se entrena solo sin historial por tiempo |
| D16 | 2026-12-02 | Navegación con `st.navigation` en una carpeta `vistas/` | Una carpeta `pages/` activaba el autodescubrimiento de Streamlit y competía con la navegación |
| D17 | 2026-12-02 | La Fase 7 (Instagram) se omite | No se cumplió la condición de empezar antes del 27/11 |

## Bitácora de progreso

Agrega las entradas nuevas al principio.

### 2026-12-02: Idioma, temas, clasificador y rediseño del panel

- **Fase:** cierre de las Fases 2 a 6; comienza la 8.
- **Hecho:**
  - Detección de idioma vectorizada en Polars, guardada en una tabla aparte y combinada con un join.
  - Etapa `topics`: un modelo TF-IDF + LSA + MiniBatchKMeans por rubro, asignación de temas y puntaje `Z` semanal.
  - Etapas `train` y `evaluate`: Dummy, regresión logística (con y sin historial) y Random Forest, con selección y calibración en validación y una única evaluación en prueba.
  - Rediseño completo del panel: navegación con `st.navigation`, filtros globales, páginas Inicio, Panorama, Tendencias, Simulador y Modelos, y estados vacíos con el comando para generar cada artefacto.
  - Pruebas nuevas: no fuga de columnas prohibidas, idioma, temas, entrenamiento, formatos y `AppTest` de cada página con un dataset sintético.
  - Corrida real de `features`, `topics`, `train` y `evaluate`, y resultados en `ARCHITECTURE.md` (§7).
- **Resultados:**
  - Temas: `k = 16` en los 12 rubros, Silhouette entre 0,094 y 0,125, y 225 emergentes en 152 semanas.
  - Modelo final (regresión logística calibrada, umbral 0,131) en prueba: ROC-AUC 0,660, PR-AUC 0,173 (azar: 0,099) y F1 0,247. Con historial del creador: PR-AUC 0,264.
  - Ninguna etapa supera los 6 minutos ni los 5 GB, salvo `ingest` (10,05 GB, sin cambios).
- **Decisiones:** D10 a D17.
- **Problemas o pendientes:**
  - Falta confirmar la licencia con la cátedra.
  - No se revisó a mano la precisión de los rubros.
  - No se hizo el análisis de sensibilidad del puntaje de viralidad.
  - Falta redactar el informe final.
- **Próximo paso:** redactar el informe y preparar la presentación del 4/12.

### 2026-11-04: Primera corrida con datos reales

- **Fase:** 0 a 3 y comienzo de la 6.
- **Hecho:**
  - Se creó la base del proyecto y se descargó el dataset completo.
  - Corrieron con datos reales la limpieza, la asignación de rubro, el puntaje y los agregados.
  - Se crearon las páginas de inicio y Panorama.
- **Resultados:** 10.000.000 de registros y 6.292.618 tras la limpieza. El 23,01 % recibió rubro (1.447.906 videos), y el 10,03 % de ellos quedó marcado como viral.
- **Correcciones al diseño:** `is_ad` usa `t` y `f`, de modo que el filtro original no excluía anuncios. El formato por defecto de `stats_time` daba 100 % de nulos y habría descartado todos los videos.
- **Decisiones:** D7 a D9.
- **Problemas o pendientes:**
  - La cobertura de 23 % es baja; falta decidir si se amplía la taxonomía.
  - No se revisó a mano la precisión de los rubros. Una muestra de Tecnología ya muestra falsos positivos, como `ai` o `robot` en videos de otros temas.
  - Falta la detección de idioma.
  - Falta confirmar la licencia con la cátedra.
  - Falta volver a medir la corrida completa con el límite de hilos.
- **Próximo paso:** preparar el avance del 5/11 y luego revisar la taxonomía.

### 2026-10-30: Documentación inicial

- **Fase:** previa a la Fase 0.
- **Hecho:**
  - Se redactaron `STRUCTURE.md`, `ARCHITECTURE.md`, `README.md` y este plan.
  - Se evaluaron fuentes de datos públicas y se revisó la ficha de `TikTok-10M`.
  - Se ejecutaron los fragmentos de código de `ARCHITECTURE.md` con Polars 2.1.0, sobre 200.000 filas sintéticas.
  - Se definió el calendario hacia el avance del 5/11 y la entrega final del 4/12.
  - Se hizo el primer commit, solo con documentación y el enunciado.
- **Decisiones:** D1 a D6.
- **Problemas o pendientes:** falta confirmar la licencia del dataset y los formatos reales de `challenges`, `stats_time` e `is_ad`. Todavía no se probó nada con datos reales.
- **Próximo paso:** iniciar la Fase 0.

### Plantilla

```markdown
### AAAA-MM-DD: Título breve

- **Fase:**
- **Hecho:**
- **Decisiones:**
- **Problemas o pendientes:**
- **Próximo paso:**
```
