"""Clasificador de potencial de viralidad (ARCHITECTURE.md §6).

Cada modelo es un único `sklearn.Pipeline`: un `ColumnTransformer` con todo el preprocesamiento
(TF-IDF, escalado, imputación y one-hot) seguido del clasificador. Se guarda completo con joblib,
de modo que el simulador aplica exactamente las mismas transformaciones que el entrenamiento.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features.content import CATEGORICAL, HISTORY, NUMERIC, TEXT, assert_no_leakage

DUMMY, LOGREG, FOREST = "dummy", "logreg", "forest"
NAMES = {
    DUMMY: "Azar (prevalencia)",
    LOGREG: "Regresión logística",
    FOREST: "Random Forest",
}


def preprocessor(
    text_params: dict, history: bool = False, svd_components: int | None = None, seed: int = 0
) -> ColumnTransformer:
    """TF-IDF del texto (opcionalmente reducido con SVD), variables numéricas y categóricas."""
    text: Any = TfidfVectorizer(
        token_pattern=r"\S+",
        lowercase=False,  # El texto ya llega normalizado desde Polars.
        sublinear_tf=True,
        dtype=np.float32,
        ngram_range=(1, text_params["ngram_max"]),
        min_df=text_params["min_df"],
        max_df=text_params["max_df"],
        max_features=text_params["max_features"],
    )
    if svd_components:
        text = make_pipeline(text, TruncatedSVD(n_components=svd_components, random_state=seed))
    numeric = [*NUMERIC, *(HISTORY if history else ())]
    return ColumnTransformer(
        [
            ("texto", text, TEXT),
            (
                "num",
                make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
                numeric,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL)),
        ],
        remainder="drop",
    )


def build_model(
    kind: str,
    params: dict,
    seed: int,
    n_jobs: int = 1,
    history: bool = False,
    C: float | None = None,
) -> Pipeline:
    """Arma el pipeline completo de un modelo, sin entrenar."""
    if kind == DUMMY:
        return Pipeline([("clf", DummyClassifier(strategy="prior"))])
    if kind == LOGREG:
        return Pipeline(
            [
                ("prep", preprocessor(params["text"], history)),
                (
                    "clf",
                    LogisticRegression(
                        C=C if C is not None else params["logreg"]["C_grid"][0],
                        class_weight="balanced",
                        max_iter=params["logreg"]["max_iter"],
                        random_state=seed,
                    ),
                ),
            ]
        )
    if kind == FOREST:
        forest = params["forest"]
        return Pipeline(
            [
                ("prep", preprocessor(params["text"], history, forest["svd_components"], seed)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=forest["n_estimators"],
                        min_samples_leaf=forest["min_samples_leaf"],
                        max_features="sqrt",
                        class_weight="balanced_subsample",
                        n_jobs=n_jobs,
                        random_state=seed,
                    ),
                ),
            ]
        )
    raise ValueError(f"Modelo desconocido: {kind}")


def fit(model: Pipeline, features: pl.DataFrame, target: np.ndarray) -> Pipeline:
    """Entrena verificando antes que ninguna columna prohibida llegue al modelo."""
    assert_no_leakage(features.columns)
    return model.fit(features, target)


def positive_proba(model: Any, features: pl.DataFrame) -> np.ndarray:
    return model.predict_proba(features)[:, 1]


def calibrate(model: Pipeline, features: pl.DataFrame, target: np.ndarray) -> CalibratedClassifierCV:
    """Ajusta una calibración sigmoide sobre validación, sin reentrenar el modelo.

    Con `class_weight="balanced"` las probabilidades quedan infladas; calibradas, el simulador
    puede mostrarlas como probabilidades y compararlas con la prevalencia del rubro.
    """
    assert_no_leakage(features.columns)
    return CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid").fit(features, target)


def inner_pipeline(model: Any) -> Pipeline:
    """El pipeline sin calibrar que hay dentro de un modelo calibrado (o el mismo pipeline)."""
    if isinstance(model, CalibratedClassifierCV):
        return model.calibrated_classifiers_[0].estimator.estimator
    return model


def select_model(pr_auc: dict[str, float], margin: float) -> str:
    """Elige por PR-AUC en validación; Random Forest solo si supera a la logística por `margin`.

    Ante un resultado parecido se conserva el modelo más simple e interpretable.
    """
    if pr_auc.get(FOREST, float("-inf")) > pr_auc.get(LOGREG, float("-inf")) + margin:
        return FOREST
    return LOGREG
