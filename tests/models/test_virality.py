"""Partición temporal, control de fuga y entrenamiento mínimo del clasificador."""

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from src.features.content import (
    FORBIDDEN,
    assert_no_leakage,
    feature_columns,
    model_frame,
    with_content_features,
)
from src.features.creator import with_creator_history
from src.models.evaluate import best_threshold, binary_metrics, metrics_by
from src.models.splits import cutoffs_plan, stratified_sample, with_split
from src.models.virality import (
    DUMMY,
    FOREST,
    LOGREG,
    build_model,
    calibrate,
    fit,
    inner_pipeline,
    positive_proba,
    select_model,
)

START = datetime(2024, 1, 1, tzinfo=UTC)
PARAMS = {
    "text": {"max_features": 500, "min_df": 1, "max_df": 1.0, "ngram_max": 2},
    "logreg": {"C_grid": [1.0], "max_iter": 500},
    "forest": {"svd_components": 5, "n_estimators": 10, "min_samples_leaf": 2},
}


def synthetic_videos(n: int = 600, seed: int = 0) -> pl.LazyFrame:
    """Videos con todas las columnas reales, incluidas las prohibidas, y una señal en el texto."""
    rng = np.random.default_rng(seed)
    viral = (rng.random(n) < 0.2).astype(np.int8)
    words = np.where(viral == 1, "receta secreta increíble", "mi día normal")
    return pl.LazyFrame(
        {
            "id": np.arange(n),
            "user_id": rng.integers(0, 40, n),
            "created_at": [START + timedelta(hours=int(h)) for h in rng.permutation(n) * 5],
            "desc": [f"{w} #tag{i % 7}" for i, w in enumerate(words)],
            "hashtags": [[f"tag{i % 7}", "fyp"] for i in range(n)],
            "duration": rng.integers(5, 120, n),
            "music_original": rng.choice(["t", "f"], n),
            "user_verified": rng.choice(["t", "f"], n),
            "rubro": rng.choice(["humor", "moda"], n),
            "idioma": rng.choice(["es", "en", "otro"], n),
            "viral": viral,
            # Métricas del propio video: con fuga, predirían la etiqueta a la perfección.
            "play_count": np.where(viral == 1, 10_000, 100) + rng.integers(0, 50, n),
            "digg_count": rng.integers(0, 50, n),
            "comment_count": rng.integers(0, 5, n),
            "share_count": rng.integers(0, 5, n),
            "collect_count": rng.integers(0, 5, n),
            "er": viral * 0.5 + rng.random(n) * 0.01,
            "vs": viral * 0.9 + 0.05,
            "eng": rng.integers(0, 50, n),
            "log_views": np.log1p(np.where(viral == 1, 10_000, 100)),
            "mu": np.full(n, 0.05),
            "age_days": np.full(n, 60),
            "measured_at": [START + timedelta(days=500)] * n,
            "stats_time": ["2025-06-17 11:56:43.046686+02"] * n,
        },
        schema_overrides={"hashtags": pl.List(pl.String)},
    ).with_columns(pl.col("created_at").dt.replace_time_zone("UTC"))


def prepared(n: int = 600) -> pl.DataFrame:
    return (
        synthetic_videos(n)
        .pipe(with_content_features)
        .pipe(with_creator_history)
        .pipe(model_frame, True, ("viral", "id", "user_id", "created_at"))
        .collect()
    )


# Partición temporal


def test_temporal_split_has_no_overlap_and_expected_sizes():
    lf = synthetic_videos(1000)
    bounds = cutoffs_plan(lf, 0.70, 0.15).collect().row(0)
    split = lf.pipe(with_split, *bounds).collect()
    ranges = split.group_by("split").agg(
        pl.col("created_at").min().alias("desde"),
        pl.col("created_at").max().alias("hasta"),
        pl.len(),
    )
    get = {row["split"]: row for row in ranges.iter_rows(named=True)}
    assert get["train"]["hasta"] < get["val"]["desde"]
    assert get["val"]["hasta"] < get["test"]["desde"]
    assert get["train"]["len"] == pytest.approx(700, abs=2)
    assert get["val"]["len"] == pytest.approx(150, abs=2)
    assert split.height == 1000


def test_video_on_the_cutoff_goes_to_the_later_split():
    lf = pl.LazyFrame({"created_at": [START, START + timedelta(days=1), START + timedelta(days=2)]})
    split = lf.pipe(with_split, START + timedelta(days=1), START + timedelta(days=2)).collect()
    assert split["split"].to_list() == ["train", "val", "test"]


def test_stratified_sample_keeps_proportions_and_is_reproducible():
    lf = pl.LazyFrame(
        {"id": range(10_000), "rubro": ["a"] * 8000 + ["b"] * 2000, "viral": [0, 1] * 5000}
    )
    sample = stratified_sample(lf, 1000, ["rubro", "viral"], seed=7).collect()
    assert sample.height == pytest.approx(1000, abs=4)
    assert (sample["rubro"] == "b").mean() == pytest.approx(0.2, abs=0.01)
    assert sample["viral"].mean() == pytest.approx(0.5, abs=0.01)
    shuffled = stratified_sample(lf.reverse(), 1000, ["rubro", "viral"], seed=7).collect()
    assert sorted(sample["id"]) == sorted(shuffled["id"])


# Control de fuga


def test_feature_list_has_no_forbidden_column():
    for history in (False, True):
        assert not FORBIDDEN.intersection(feature_columns(history))


def test_model_frame_drops_every_forbidden_column():
    frame = synthetic_videos(50).pipe(with_content_features).pipe(model_frame).collect()
    assert not FORBIDDEN.intersection(frame.columns)
    assert frame.columns == feature_columns()


@pytest.mark.parametrize("column", sorted(FORBIDDEN))
def test_assert_no_leakage_rejects_each_forbidden_column(column):
    with pytest.raises(ValueError, match="Fuga"):
        assert_no_leakage([*feature_columns(), column])


def test_training_refuses_a_frame_with_forbidden_columns():
    frame = prepared()
    leaky = frame.select(*feature_columns(), pl.lit(1).alias("play_count"))
    with pytest.raises(ValueError, match="play_count"):
        fit(build_model(LOGREG, PARAMS, seed=0), leaky, frame["viral"].to_numpy())


@pytest.mark.parametrize("kind", [LOGREG, FOREST])
def test_fitted_models_only_receive_allowed_columns(kind):
    frame = prepared()
    model = fit(
        build_model(kind, PARAMS, seed=0),
        frame.select(feature_columns()),
        frame["viral"].to_numpy(),
    )
    received = set(model.feature_names_in_)
    assert not FORBIDDEN.intersection(received)
    assert received == set(feature_columns())


def test_creator_history_ignores_the_video_own_metrics():
    rows = synthetic_videos(200).filter(pl.col("user_id") == 3).sort("created_at")
    base = rows.pipe(with_creator_history, window=20, min_samples=1).collect()
    target_id = base["id"][3]
    changed = rows.with_columns(
        pl.when(pl.col("id") == target_id).then(99.0).otherwise(pl.col("log_views")).alias("log_views")
    ).pipe(with_creator_history, window=20, min_samples=1).collect()
    own = lambda frame: frame.filter(pl.col("id") == target_id)["hist_log_views"].item()  # noqa: E731
    assert own(base) == own(changed)
    # El video siguiente sí ve el cambio: el historial usa solo videos anteriores.
    next_id = base["id"][4]
    assert (
        changed.filter(pl.col("id") == next_id)["hist_log_views"].item()
        != base.filter(pl.col("id") == next_id)["hist_log_views"].item()
    )
    assert base["hist_videos"].to_list()[:4] == [0, 1, 2, 3]


# Variables


def test_content_features_from_a_single_form_row():
    row = pl.LazyFrame(
        {
            "desc": ["¿Receta fácil? 🔥🔥 @ana #tacos"],
            "hashtags": [["tacos", "fyp"]],
            "duration": [45],
            "music_original": ["t"],
            "user_verified": ["f"],
            "created_at": [datetime(2025, 3, 3, 22, tzinfo=UTC)],  # lunes
        }
    )
    result = row.pipe(with_content_features).collect().row(0, named=True)
    assert result["n_emojis"] == 2
    assert result["n_preguntas"] == 2
    assert result["n_menciones"] == 1
    assert result["n_hashtags"] == 2
    assert (result["hora"], result["dia"]) == (22, 1)
    assert (result["musica_original"], result["verificado"]) == (1, 0)
    assert result["texto"] == "receta fácil tacos fyp"


# Entrenamiento y métricas


def test_models_learn_the_text_signal_and_calibration_keeps_the_ranking():
    frame = prepared(800)
    train, val = frame[:600], frame[600:]
    x_train, y_train = train.select(feature_columns()), train["viral"].to_numpy()
    x_val, y_val = val.select(feature_columns()), val["viral"].to_numpy()

    dummy = fit(build_model(DUMMY, PARAMS, seed=0), x_train, y_train)
    logreg = fit(build_model(LOGREG, PARAMS, seed=0), x_train, y_train)
    dummy_auc = binary_metrics(y_val, positive_proba(dummy, x_val), 0.5)["roc_auc"]
    proba = positive_proba(logreg, x_val)
    assert dummy_auc == pytest.approx(0.5)
    assert binary_metrics(y_val, proba, 0.5)["roc_auc"] > 0.95

    calibrated = calibrate(logreg, x_val, y_val)
    calibrated_proba = positive_proba(calibrated, x_val)
    assert np.corrcoef(np.argsort(proba), np.argsort(calibrated_proba))[0, 1] > 0.99
    assert inner_pipeline(calibrated) is logreg
    assert calibrated_proba.mean() == pytest.approx(y_val.mean(), abs=0.05)


def test_threshold_maximizes_f1():
    target = np.array([0, 0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.6, 0.7, 0.9])
    assert best_threshold(target, proba) == pytest.approx(0.7)


def test_metrics_include_confusion_and_prevalence():
    result = binary_metrics(np.array([0, 1, 1, 0]), np.array([0.2, 0.8, 0.4, 0.6]), 0.5)
    assert result["confusion"] == {"vn": 1, "fp": 1, "fn": 1, "vp": 1}
    assert result["prevalencia"] == 0.5


def test_metrics_by_group():
    frame = pl.DataFrame(
        {"rubro": ["a", "a", "b", "b"], "target": [0, 1, 0, 1], "proba": [0.1, 0.9, 0.8, 0.2]}
    )
    result = metrics_by(frame, "rubro", 0.5)
    assert result["roc_auc"].to_list() == [1.0, 0.0]


def test_forest_is_chosen_only_with_a_clear_advantage():
    assert select_model({LOGREG: 0.170, FOREST: 0.173}, margin=0.005) == LOGREG
    assert select_model({LOGREG: 0.170, FOREST: 0.180}, margin=0.005) == FOREST
