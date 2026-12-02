"""Entrenamiento, selección y evaluación del clasificador (etapas `train` y `evaluate`).

- `train` ajusta todos los modelos con el entrenamiento, los compara en validación, elige uno
  por PR-AUC, lo calibra y fija el umbral que maximiza F1, también en validación.
- `evaluate` usa la partición de prueba una sola vez: mide todos los modelos con el umbral
  elegido en validación y guarda las tablas chicas que muestra el panel.
"""

from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from src.features.content import CATEGORICAL, NUMERIC, TEXT, feature_columns
from src.models import dataset
from src.models.evaluate import best_threshold, binary_metrics, bootstrap_ci, curves, metrics_by
from src.models.registry import load_model, read_json, save_model, timestamp, write_json
from src.models.virality import (
    DUMMY,
    FOREST,
    LOGREG,
    NAMES,
    build_model,
    calibrate,
    fit,
    inner_pipeline,
    positive_proba,
    select_model,
)

FINAL = "modelo_final"
HISTORY_SUFFIX = "_historial"


def _log(message: str) -> None:
    print(f"  {message}", file=sys.stderr, flush=True)


def _history(name: str) -> bool:
    return name.endswith(HISTORY_SUFFIX)


def _label(name: str) -> str:
    if name == FINAL:
        return "Modelo final (calibrado)"
    base = NAMES[name.removesuffix(HISTORY_SUFFIX)]
    return f"{base} + historial" if _history(name) else base


def train(videos: pl.LazyFrame, models_dir: Path, params: dict, seed: int, n_jobs: int) -> dict:
    """Ajusta, compara en validación, elige, calibra y guarda. Devuelve los metadatos."""
    plan = dataset.analytic_plan(videos, params["history"])
    bounds = dataset.cutoffs(plan, params["split"])
    train_df = dataset.split_frame(plan, bounds, dataset.TRAIN, params["train_sample"], seed)
    val_df = dataset.split_frame(plan, bounds, dataset.VALIDATION)
    forest_df = (
        train_df.lazy()
        .pipe(dataset.stratified_sample, params["forest_sample"], dataset.STRATA, seed)
        .collect()
    )
    y_val = dataset.target(val_df)
    _log(f"entrenamiento {train_df.height}, RF {forest_df.height}, validación {val_df.height}")

    def fitted(kind: str, frame: pl.DataFrame, history: bool = False, C: float | None = None):
        start = time.perf_counter()
        model = build_model(kind, params, seed, n_jobs, history, C)
        model = fit(model, dataset.features(frame, history), dataset.target(frame))
        proba = positive_proba(model, dataset.features(val_df, history))
        result = binary_metrics(y_val, proba, best_threshold(y_val, proba))
        result["segundos"] = round(time.perf_counter() - start, 1)
        _log(f"{kind} C={C} hist={history}: PR-AUC {result['pr_auc']:.4f} ({result['segundos']} s)")
        return model, result

    models: dict[str, Any] = {}
    validation: dict[str, dict] = {}
    models[DUMMY], validation[DUMMY] = fitted(DUMMY, train_df)

    # Búsqueda de C para la regresión logística, por PR-AUC en validación.
    search = {C: fitted(LOGREG, train_df, C=C) for C in params["logreg"]["C_grid"]}
    best_c = max(search, key=lambda C: search[C][1]["pr_auc"])
    models[LOGREG], validation[LOGREG] = search[best_c]
    validation[LOGREG]["C"] = best_c
    validation[LOGREG]["busqueda_C"] = {str(C): round(r["pr_auc"], 4) for C, (_, r) in search.items()}

    models[FOREST], validation[FOREST] = fitted(FOREST, forest_df)
    history_name = LOGREG + HISTORY_SUFFIX
    models[history_name], validation[history_name] = fitted(LOGREG, train_df, history=True, C=best_c)

    # El modelo final no usa historial: el simulador no conoce al creador (ARCHITECTURE §6.2).
    chosen = select_model(
        {name: validation[name]["pr_auc"] for name in (LOGREG, FOREST)}, params["forest_margin"]
    )
    final = calibrate(models[chosen], dataset.features(val_df), y_val)
    final_proba = positive_proba(final, dataset.features(val_df))
    threshold = best_threshold(y_val, final_proba)
    validation[FINAL] = binary_metrics(y_val, final_proba, threshold)

    for name, model in models.items():
        save_model(model, models_dir / f"{name}.joblib")
    save_model(final, models_dir / f"{FINAL}.joblib")

    metadata = {
        "fecha": timestamp(),
        "semilla": seed,
        "modelo_elegido": chosen,
        "modelo_elegido_nombre": NAMES[chosen],
        "criterio": "Mayor PR-AUC en validación; RF solo si supera a la logística por el margen",
        "calibracion": "Sigmoide (Platt) ajustada en validación sobre el modelo congelado",
        "umbral": threshold,
        "umbrales_por_modelo": {name: r["umbral"] for name, r in validation.items()},
        "cortes": {
            "inicio_validacion": bounds[0].isoformat(),
            "inicio_prueba": bounds[1].isoformat(),
        },
        "filas": {
            "entrenamiento_total": plan.pipe(dataset.with_split, *bounds)
            .filter(pl.col("split") == dataset.TRAIN)
            .select(pl.len())
            .collect()
            .item(),
            "entrenamiento_muestra": train_df.height,
            "random_forest_muestra": forest_df.height,
            "validacion": val_df.height,
        },
        "muestreo": "Estratificado por rubro y etiqueta, con hash del id y la semilla",
        "variables": {
            "texto": TEXT,
            "numericas": list(NUMERIC),
            "categoricas": list(CATEGORICAL),
            "modelo_final": feature_columns(history=False),
            "con_historial": feature_columns(history=True),
        },
        "parametros": params,
        "prevalencia_validacion": float(y_val.mean()),
    }
    write_json(models_dir / "metadata.json", metadata)
    write_json(models_dir / "metrics_validation.json", validation)
    return metadata


def _coefficients(model: Any) -> pl.DataFrame:
    """Coeficientes de la regresión logística, con el grupo de cada variable."""
    pipeline = inner_pipeline(model)
    names = pipeline.named_steps["prep"].get_feature_names_out()
    coefs = pipeline.named_steps["clf"].coef_.ravel()
    return (
        pl.DataFrame({"variable": names, "coef": coefs})
        .with_columns(
            pl.col("variable").str.extract(r"^([^_]+)__", 1).alias("grupo"),
            pl.col("variable").str.replace(r"^[^_]+__", "").alias("variable"),
        )
        .sort("coef", descending=True)
    )


def _permutation(model: Any, frame: pl.DataFrame, seed: int, n: int, repeats: int = 3) -> pl.DataFrame:
    """Importancia por permutación sobre validación: cuánto cae el PR-AUC al mezclar cada variable.

    Cada variable se mezcla con `shuffle` de Polars, sin tocar las demás, y se vuelve a predecir.
    """
    sample = frame.sample(min(n, frame.height), seed=seed)
    x, y = dataset.features(sample), dataset.target(sample)
    baseline = average_precision_score(y, positive_proba(model, x))
    rows = []
    for column in x.columns:
        drops = [
            baseline
            - average_precision_score(
                y, positive_proba(model, x.with_columns(pl.col(column).shuffle(seed + r)))
            )
            for r in range(repeats)
        ]
        rows.append({"variable": column, "importancia": float(np.mean(drops)), "desvio": float(np.std(drops))})
    return pl.DataFrame(rows).sort("importancia", descending=True)


def evaluate(videos: pl.LazyFrame, models_dir: Path, params: dict, seed: int, n_jobs: int) -> dict:
    """Evalúa en prueba, una sola vez, con los umbrales elegidos en validación."""
    metadata = read_json(models_dir / "metadata.json")
    bounds = tuple(
        datetime.fromisoformat(metadata["cortes"][key])
        for key in ("inicio_validacion", "inicio_prueba")
    )
    plan = dataset.analytic_plan(videos, params["history"])
    test_df = dataset.split_frame(plan, bounds, dataset.TEST)
    y_test = dataset.target(test_df)
    seen = dataset.train_creators(plan, bounds).with_columns(pl.lit(True).alias("visto"))

    thresholds = metadata["umbrales_por_modelo"]
    comparison, all_curves = [], {"roc": [], "pr": [], "calibracion": []}
    probas: dict[str, np.ndarray] = {}
    for name in (DUMMY, LOGREG, FOREST, LOGREG + HISTORY_SUFFIX, FINAL):
        model = load_model(models_dir / f"{name}.joblib")
        probas[name] = positive_proba(model, dataset.features(test_df, _history(name)))
        result = binary_metrics(y_test, probas[name], thresholds[name])
        comparison.append(
            {
                "modelo": name,
                "nombre": _label(name),
                "historial": _history(name),
                **{k: v for k, v in result.items() if k != "confusion"},
            }
        )
        for kind, table in curves(y_test, probas[name], _label(name)).items():
            all_curves[kind].append(table)
        _log(f"{name}: ROC-AUC {result['roc_auc']}, PR-AUC {result['pr_auc']}, F1 {result['f1']:.4f}")

    final_proba = probas[FINAL]
    threshold = thresholds[FINAL]
    scored = test_df.select("rubro", "idioma", "user_id").with_columns(
        pl.Series("target", y_test), pl.Series("proba", final_proba)
    )
    scored = scored.join(seen, on="user_id", how="left").with_columns(
        pl.when(pl.col("visto").fill_null(False))
        .then(pl.lit("Creadores vistos"))
        .otherwise(pl.lit("Creadores nuevos"))
        .alias("creador")
    )

    pl.DataFrame(comparison).write_parquet(models_dir / "comparacion_modelos.parquet")
    for kind, tables in all_curves.items():
        pl.concat(tables).write_parquet(models_dir / f"curva_{kind}.parquet")
    metrics_by(scored, "rubro", threshold).write_parquet(models_dir / "metricas_rubro.parquet")
    metrics_by(scored, "idioma", threshold).write_parquet(models_dir / "metricas_idioma.parquet")
    metrics_by(scored, "creador", threshold).write_parquet(models_dir / "metricas_creador.parquet")

    chosen = metadata["modelo_elegido"]
    _coefficients(load_model(models_dir / f"{LOGREG}.joblib")).write_parquet(
        models_dir / "coeficientes_lr.parquet"
    )
    val_df = dataset.split_frame(plan, bounds, dataset.VALIDATION)
    _permutation(
        load_model(models_dir / f"{FOREST}.joblib"), val_df, seed, params["permutation_sample"]
    ).write_parquet(models_dir / "importancia_rf.parquet")

    summary = {
        "fecha": timestamp(),
        "modelo": FINAL,
        "modelo_base": chosen,
        "modelo_base_nombre": NAMES[chosen],
        **binary_metrics(y_test, final_proba, threshold),
        "intervalos_95": bootstrap_ci(y_test, final_proba, seed, params["bootstrap"]),
        "azar": next(row for row in comparison if row["modelo"] == DUMMY),
        "periodo_prueba": {
            "desde": bounds[1].isoformat(),
            "hasta": videos.select(pl.col("created_at").max()).collect().item().isoformat(),
        },
    }
    write_json(models_dir / "metrics_model.json", summary)
    return summary
