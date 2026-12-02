"""Métricas de evaluación del clasificador (ARCHITECTURE.md §6.5).

Funciones que reciben etiquetas y probabilidades y devuelven números o tablas chicas de Polars,
listas para guardar y mostrar en el panel.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

CURVE_POINTS = 200


def best_threshold(target: np.ndarray, proba: np.ndarray) -> float:
    """Umbral que maximiza F1. Se elige en validación y se aplica sin cambios en prueba."""
    precision, recall, thresholds = precision_recall_curve(target, proba)
    f1 = np.divide(
        2 * precision * recall, precision + recall, out=np.zeros_like(precision), where=(precision + recall) > 0
    )
    return float(thresholds[np.argmax(f1[:-1])]) if thresholds.size else 0.5


def _safe(metric, target: np.ndarray, proba: np.ndarray) -> float | None:
    return float(metric(target, proba)) if np.unique(target).size == 2 else None


def binary_metrics(target: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, Any]:
    """ROC-AUC, PR-AUC, F1, precisión, exhaustividad, matriz de confusión y prevalencia."""
    predicted = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(target, predicted, labels=[0, 1]).ravel()
    return {
        "n": int(target.size),
        "prevalencia": float(target.mean()) if target.size else None,
        "roc_auc": _safe(roc_auc_score, target, proba),
        "pr_auc": _safe(average_precision_score, target, proba),
        "f1": float(f1_score(target, predicted, zero_division=0)),
        "precision": float(precision_score(target, predicted, zero_division=0)),
        "recall": float(recall_score(target, predicted, zero_division=0)),
        "brier": float(brier_score_loss(target, proba)) if target.size else None,
        "umbral": float(threshold),
        "prob_media": float(proba.mean()) if proba.size else None,
        "confusion": {"vn": int(tn), "fp": int(fp), "fn": int(fn), "vp": int(tp)},
    }


def bootstrap_ci(
    target: np.ndarray, proba: np.ndarray, seed: int, n: int = 200, level: float = 0.95
) -> dict[str, list[float]]:
    """Intervalos de confianza bootstrap (percentiles) para ROC-AUC y PR-AUC."""
    rng = np.random.default_rng(seed)
    scores: dict[str, list[float]] = {"roc_auc": [], "pr_auc": []}
    for _ in range(n):
        index = rng.integers(0, target.size, target.size)
        if np.unique(target[index]).size < 2:
            continue
        scores["roc_auc"].append(roc_auc_score(target[index], proba[index]))
        scores["pr_auc"].append(average_precision_score(target[index], proba[index]))
    tail = (1 - level) / 2 * 100
    return {
        name: [round(float(np.percentile(values, tail)), 4), round(float(np.percentile(values, 100 - tail)), 4)]
        for name, values in scores.items()
        if values
    }


def _thin(frame: pl.DataFrame, points: int = CURVE_POINTS) -> pl.DataFrame:
    """Reduce una curva a unos cientos de puntos, conservando el primero y el último."""
    if frame.height <= points:
        return frame
    keep = np.unique(np.linspace(0, frame.height - 1, points).round().astype(int))
    return frame[keep]


def curves(target: np.ndarray, proba: np.ndarray, model: str) -> dict[str, pl.DataFrame]:
    """Curvas ROC, PR y de calibración como tablas chicas."""
    fpr, tpr, _ = roc_curve(target, proba)
    precision, recall, _ = precision_recall_curve(target, proba)
    observed, predicted = calibration_curve(target, proba, n_bins=10, strategy="quantile")
    return {
        "roc": _thin(pl.DataFrame({"fpr": fpr, "tpr": tpr})).with_columns(modelo=pl.lit(model)),
        "pr": _thin(pl.DataFrame({"recall": recall, "precision": precision})).with_columns(
            modelo=pl.lit(model)
        ),
        "calibracion": pl.DataFrame({"prob_predicha": predicted, "frecuencia_real": observed}).with_columns(
            modelo=pl.lit(model)
        ),
    }


def metrics_by(frame: pl.DataFrame, group: str, threshold: float) -> pl.DataFrame:
    """Métricas por grupo (rubro, idioma...). `frame` tiene `target`, `proba` y `group`."""
    rows = []
    for (value,), part in frame.group_by(group, maintain_order=True):
        target, proba = part["target"].to_numpy(), part["proba"].to_numpy()
        result = binary_metrics(target, proba, threshold)
        rows.append({group: value, **{k: v for k, v in result.items() if k != "confusion"}})
    return pl.DataFrame(rows).sort(group)
