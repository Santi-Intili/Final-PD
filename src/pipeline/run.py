"""CLI del pipeline. Orquesta las etapas y decide cuándo materializar.

Uso: python -m src.pipeline.run --stage all
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

import psutil

# Se fija antes de importar Polars: reserva la mitad de los núcleos para el resto de la máquina.
os.environ.setdefault("POLARS_MAX_THREADS", str(max(1, (os.cpu_count() or 2) // 2)))

import polars as pl

from src.config import REPO_ROOT, Config, load_config
from src.data.clean import clean
from src.data.ingest import parquet_files, scan_raw, select_columns
from src.data.language import join_language, language_table
from src.data.profiling import nulls_plan, overview_plan, size_on_disk_gb
from src.data.taxonomy import assign_rubro, load_taxonomy, with_hashtags
from src.features.aggregates import (
    language_summary,
    posting_hours,
    rubro_month,
    rubro_summary,
    top_hashtags,
)
from src.features.engagement import with_engagement_score
from src.features.text import GENERIC_PATTERN, seed_table, topic_documents
from src.features.trends import topic_trends
from src.models import training
from src.models.registry import save_model, timestamp, write_json
from src.models.topics import fit_rubro, topic_table

REPORTS = REPO_ROOT / "reports"


def _clean_path(config: Config) -> Path:
    return config.interim / "clean.parquet"


def _rubro_path(config: Config) -> Path:
    return config.interim / "videos_rubro.parquet"


def _write_json(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def clean_plan(config: Config) -> pl.LazyFrame:
    min_age_days = config.params["clean"]["min_age_days"]
    return scan_raw(config.raw).pipe(select_columns).pipe(clean, min_age_days)


def profile(config: Config) -> dict:
    """Mide el dataset crudo para cumplir el punto de Big Data del enunciado."""
    raw = scan_raw(config.raw)
    files = parquet_files(config.raw)
    overview = overview_plan(raw.pipe(select_columns)).collect(engine="streaming").to_dicts()[0]
    result = {
        "origen": "The-data-company/TikTok-10M (Hugging Face)",
        "archivos": len(files),
        "tamano_gb": round(size_on_disk_gb(files), 2),
        "atributos": len(raw.collect_schema()),
        **overview,
        "nulos": dict(nulls_plan(raw).collect(engine="streaming").iter_rows()),
    }
    _write_json(REPORTS / "perfil_dataset.json", result)
    return result


def save_explain(config: Config) -> None:
    """Guarda el plan de Polars con y sin optimizar, como evidencia para el informe."""
    plan = (
        clean_plan(config)
        .filter(pl.col("duration") > 0)
        .group_by("user_verified")
        .agg(pl.col("play_count").median())
    )
    text = (
        "PLAN SIN OPTIMIZAR\n\n"
        f"{plan.explain(optimizations=pl.QueryOptFlags.none())}\n\n"
        f"PLAN OPTIMIZADO\n\n{plan.explain()}\n"
    )
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "plan_explain.txt").write_text(text, encoding="utf-8")


def ingest(config: Config) -> None:
    """Perfila, limpia y asigna rubro. Materializa en dos pasos para limitar la memoria."""
    profile(config)
    save_explain(config)
    config.interim.mkdir(parents=True, exist_ok=True)

    clean_plan(config).sink_parquet(_clean_path(config))

    taxonomy = load_taxonomy(config.rubros_path)
    (
        pl.scan_parquet(_clean_path(config))
        .pipe(with_hashtags)
        .pipe(assign_rubro, taxonomy)
        .sink_parquet(_rubro_path(config))
    )


def _language_path(config: Config) -> Path:
    return config.interim / "idioma.parquet"


def language(config: Config) -> None:
    """Genera la tabla aparte `id → idioma` para todos los videos limpios."""
    pl.scan_parquet(_rubro_path(config)).pipe(language_table).sink_parquet(_language_path(config))
    _write_json(
        REPORTS / "idiomas.json",
        {
            row["idioma"]: {"videos": row["videos"], "proporcion": round(row["proporcion"], 4)}
            for row in pl.scan_parquet(_language_path(config))
            .pipe(language_summary)
            .collect()
            .iter_rows(named=True)
        },
    )


def features(config: Config) -> None:
    """Detecta el idioma, lo combina con los videos y calcula el puntaje y las tablas agregadas."""
    engagement = config.params["engagement"]
    config.processed.mkdir(parents=True, exist_ok=True)
    language(config)

    videos_path = _videos_path(config)
    (
        pl.scan_parquet(_rubro_path(config))
        .pipe(join_language, pl.scan_parquet(_language_path(config)))  # Combinación de datasets
        .pipe(
            with_engagement_score,
            engagement["weights"],
            engagement["k"],
            engagement["alpha"],
            engagement["viral_quantile"],
        )
        .sink_parquet(videos_path)
    )

    videos = pl.scan_parquet(videos_path)
    tables = {
        "agg_rubro_mes": rubro_month(videos),
        "agg_rubro": rubro_summary(videos),
        "agg_hashtags": top_hashtags(
            videos, config.params["generic_hashtags"], generic_pattern=GENERIC_PATTERN
        ),
        "agg_horarios": posting_hours(videos),
    }
    for name, plan in tables.items():
        plan.sink_parquet(config.processed / f"{name}.parquet")

    total = pl.scan_parquet(_rubro_path(config)).select(pl.len()).collect().item()
    summary = videos.select(
        pl.len().alias("con_rubro"),
        pl.col("user_id").n_unique().alias("creadores"),
        pl.col("viral").mean().alias("positivos"),
    ).collect()
    _write_json(
        REPORTS / "cobertura_rubros.json",
        {
            "videos_limpios": total,
            "videos_con_rubro": summary["con_rubro"].item(),
            "cobertura": round(summary["con_rubro"].item() / total, 4),
            "creadores_con_rubro": summary["creadores"].item(),
            "positivos": summary["positivos"].item(),
            "idiomas_con_rubro": dict(
                videos.pipe(language_summary).select("idioma", "videos").collect().iter_rows()
            ),
        },
    )


def _videos_path(config: Config) -> Path:
    return config.processed / "videos.parquet"


def _topics_path(config: Config) -> Path:
    return config.processed / "temas.parquet"


def topics(config: Config) -> None:
    """Ajusta un modelo de tópicos por rubro, asigna un tema a cada video y mide tendencias."""
    params, trend_params = config.params["topics"], config.params["trends"]
    seed = config.params["seed"]
    trends_dir = config.artifacts / "trends"
    seeds = seed_table(load_taxonomy(config.rubros_path))
    videos = pl.scan_parquet(_videos_path(config))
    documents = videos.pipe(
        topic_documents, config.params["generic_hashtags"], seeds, params["min_tokens"]
    )
    per_rubro = dict(videos.group_by("rubro").agg(pl.len()).collect().iter_rows())

    tables, assignments, report = [], [], {}
    for rubro in sorted(per_rubro):
        # El orden de un collect no está garantizado: se ordena para que la muestra sea reproducible.
        docs = documents.filter(pl.col("rubro") == rubro).collect().sort("id")
        unique_texts = docs.unique("texto", keep="first", maintain_order=True)["texto"]
        fit_texts = unique_texts.sample(
            min(unique_texts.len(), params["fit_sample"]), seed=seed
        ).to_list()
        model = fit_rubro(rubro, fit_texts, params, seed)
        docs = docs.with_columns(
            pl.Series("topic", model.predict(docs["texto"].to_list(), params["assign_batch"]))
            .cast(pl.Int32)
        )
        tables.append(topic_table(model, docs, params))
        assignments.append(docs.select("id", "rubro", "topic"))
        save_model(model, config.artifacts / "models" / "topics" / f"{rubro}.joblib")
        report[rubro] = {
            **model.report,
            "docs_rubro": per_rubro[rubro],
            "docs_utiles": docs.height,
            "descartados": per_rubro[rubro] - docs.height,
            "proporcion_descartada": round(1 - docs.height / per_rubro[rubro], 4),
            "temas_variados": int(tables[-1]["variado"].sum()),
        }
        print(f"  {rubro}: k={model.k} {model.report}", file=sys.stderr)

    pl.concat(assignments).write_parquet(_topics_path(config))
    topic_info = pl.concat(tables)
    topic_info.write_parquet(trends_dir / "topicos.parquet", mkdir=True)

    # Combinación: las asignaciones se unen con la fecha de cada video mediante un join.
    weekly = topic_trends(
        pl.scan_parquet(_topics_path(config)).join(
            videos.select("id", "created_at"), on="id", how="inner"
        ),
        window=trend_params["window_weeks"],
        min_weeks=trend_params["min_window_weeks"],
        eps=trend_params["epsilon"],
        z_min=trend_params["z_threshold"],
        n_min=trend_params["min_videos"],
        min_rubro_videos=trend_params["min_rubro_week"],
    ).collect()
    weekly.write_parquet(trends_dir / "tendencias_semanales.parquet")

    total = sum(per_rubro.values())
    useful = sum(item["docs_utiles"] for item in report.values())
    write_json(
        trends_dir / "metrics_topics.json",
        {
            "fecha": timestamp(),
            "semilla": seed,
            "parametros": params,
            "tendencias": trend_params,
            "docs_totales": total,
            "docs_utiles": useful,
            "descartados": total - useful,
            "proporcion_descartada": round(1 - useful / total, 4),
            "semanas": weekly["week"].n_unique(),
            "emergentes": int(weekly["emergente"].sum()),
            "rubros": report,
        },
    )


def train(config: Config) -> None:
    """Entrena, compara y elige el clasificador de viralidad (ARCHITECTURE.md §6)."""
    training.train(
        pl.scan_parquet(_videos_path(config)),
        config.artifacts / "models",
        config.params["virality"],
        config.params["seed"],
        config.params["n_jobs"],
    )


def evaluate(config: Config) -> None:
    """Evalúa todos los modelos en la partición de prueba, una sola vez."""
    training.evaluate(
        pl.scan_parquet(_videos_path(config)),
        config.artifacts / "models",
        config.params["virality"],
        config.params["seed"],
        config.params["n_jobs"],
    )


STAGES: dict[str, Callable[[Config], None]] = {
    "ingest": ingest,
    "features": features,
    "topics": topics,
    "train": train,
    "evaluate": evaluate,
}


def run_stage(name: str, config: Config) -> dict:
    start = time.perf_counter()
    STAGES[name](config)
    process = psutil.Process()
    peak = getattr(process.memory_info(), "peak_wset", process.memory_info().rss)
    return {
        "segundos": round(time.perf_counter() - start, 1),
        "memoria_pico_proceso_gb": round(peak / 1e9, 2),  # Acumulado desde que inició el proceso.
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=[*STAGES, "all"], default="all")
    stage = parser.parse_args().stage

    psutil.Process().nice(
        psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10  # No acapara la máquina.
    )
    config = load_config()
    for name in STAGES if stage == "all" else [stage]:
        metrics = run_stage(name, config)
        print(f"{name}: {metrics}", file=sys.stderr)
        _write_json(config.artifacts / "metrics" / f"run_{name}.json", metrics)


if __name__ == "__main__":
    main()
