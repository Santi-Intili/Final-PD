"""Tópicos por rubro: TF-IDF + LSA + MiniBatchKMeans, con selección de k (ARCHITECTURE.md §5).

Es la parte con estado del análisis de tópicos. Recibe textos ya preparados por
`src.features.text` y devuelve modelos, etiquetas y asignaciones como tablas de Polars.

Antes de k-means, la matriz TF-IDF se proyecta con TruncatedSVD (LSA) y se normaliza. Sobre
TF-IDF crudo, MiniBatchKMeans colapsaba en algunos rubros: un clúster absorbía casi todos los
documentos y la estabilidad entre semillas caía a cero.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import Normalizer

EXAMPLE_CHARS = 180
EXAMPLE_CANDIDATES = 50_000


@dataclass
class TopicModel:
    """Vectorizador, LSA y k-means ajustados para un rubro, con la evidencia de la elección de k."""

    rubro: str
    embedding: Pipeline  # TF-IDF → TruncatedSVD → normalización L2
    kmeans: MiniBatchKMeans
    order: np.ndarray  # order[i] = tópico original que pasa a ser el i-ésimo, del más grande al menor
    report: dict[str, Any] = field(default_factory=dict)

    @property
    def k(self) -> int:
        return int(self.kmeans.n_clusters)

    @property
    def centers(self) -> np.ndarray:
        return self.kmeans.cluster_centers_[self.order]

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.embedding.transform(texts)

    def predict(self, texts: list[str], batch: int = 100_000) -> np.ndarray:
        """Tópico de cada texto, procesado por lotes para acotar la memoria."""
        relabel = np.empty_like(self.order)
        relabel[self.order] = np.arange(len(self.order))
        parts = [
            self.kmeans.predict(self.embed(texts[start : start + batch]))
            for start in range(0, len(texts), batch)
        ]
        return relabel[np.concatenate(parts)] if parts else np.array([], dtype=int)

    def residual(self, ratio: float = 0.5) -> list[bool]:
        """Marca los tópicos "cajón de sastre": su centroide tiene una norma muy baja.

        Los documentos son vectores unitarios: un centroide de norma baja promedia documentos que
        apuntan en direcciones distintas, de modo que agrupa lo que no encaja en otro tópico.
        """
        norms = np.linalg.norm(self.centers, axis=1)
        return (norms < ratio * np.median(norms)).tolist()

    def top_terms(self, n: int) -> list[list[str]]:
        """Términos de mayor peso en cada centroide, llevado de vuelta al espacio TF-IDF."""
        vectorizer, svd = self.embedding[0], self.embedding[1]
        vocabulary = vectorizer.get_feature_names_out()
        weights = svd.inverse_transform(self.centers)
        return [vocabulary[np.argsort(row)[::-1][:n]].tolist() for row in weights]


def _embedding(params: dict, seed: int) -> Pipeline:
    return make_pipeline(
        TfidfVectorizer(
            token_pattern=r"\S+",
            lowercase=False,  # El texto ya llega normalizado desde Polars.
            sublinear_tf=True,
            dtype=np.float32,
            **params["tfidf"],
        ),
        TruncatedSVD(n_components=params["lsa_components"], random_state=seed),
        Normalizer(copy=False),
    )


def _kmeans(k: int, params: dict, seed: int) -> MiniBatchKMeans:
    return MiniBatchKMeans(n_clusters=k, random_state=seed, **params["kmeans"])


def fit_rubro(rubro: str, texts: list[str], params: dict, seed: int) -> TopicModel:
    """Ajusta TF-IDF y LSA, elige k por Silhouette coseno y mide la estabilidad con ARI.

    `texts` es la muestra de ajuste (documentos únicos). Silhouette se calcula sobre una
    submuestra fija, para comparar todos los k sobre los mismos documentos.
    """
    start = time.perf_counter()
    embedding = _embedding(params, seed)
    matrix = embedding.fit_transform(texts)

    rng = np.random.default_rng(seed)
    sample = rng.choice(matrix.shape[0], min(params["silhouette_sample"], matrix.shape[0]), replace=False)

    models: dict[int, MiniBatchKMeans] = {}
    silhouettes: dict[int, float] = {}
    for k in params["k_grid"]:
        models[k] = _kmeans(k, params, seed).fit(matrix)
        labels = models[k].labels_[sample]
        # Si la submuestra cae entera en un clúster, Silhouette no está definida: ese k se descarta.
        silhouettes[k] = (
            float(silhouette_score(matrix[sample], labels, metric="cosine"))
            if np.unique(labels).size > 1
            else -1.0
        )
    best_k = max(silhouettes, key=silhouettes.get)
    best = models[best_k]

    # Estabilidad: el mismo k con otra semilla debería producir particiones parecidas.
    other = _kmeans(best_k, params, seed + 1).fit(matrix)
    ari = float(adjusted_rand_score(best.labels_, other.labels_))

    sizes = np.bincount(best.labels_, minlength=best_k)
    order = np.argsort(-sizes, kind="stable")
    return TopicModel(
        rubro=rubro,
        embedding=embedding,
        kmeans=best,
        order=order,
        report={
            "k": best_k,
            "silhouette": round(silhouettes[best_k], 4),
            "silhouette_por_k": {str(k): round(v, 4) for k, v in silhouettes.items()},
            "ari_semillas": round(ari, 4),
            "tema_mayor": round(float(sizes.max() / sizes.sum()), 4),
            "docs_ajuste": int(matrix.shape[0]),
            "vocabulario": len(embedding[0].vocabulary_),
            "varianza_lsa": round(float(embedding[1].explained_variance_ratio_.sum()), 4),
            "segundos_ajuste": round(time.perf_counter() - start, 1),
        },
    )


def topic_table(model: TopicModel, docs: pl.DataFrame, params: dict) -> pl.DataFrame:
    """Una fila por tópico: etiqueta legible, términos principales, ejemplos y tamaño.

    `docs` tiene `desc`, `texto` y `topic` de los documentos asignados. Los ejemplos son las
    descripciones más cercanas al centroide, sin repetir.
    """
    terms = model.top_terms(params["top_terms"])
    unique_docs = docs.unique("texto", keep="first", maintain_order=True)
    candidates = unique_docs.sample(min(unique_docs.height, EXAMPLE_CANDIDATES), seed=0)
    embedded = model.embed(candidates["texto"].to_list())
    closeness = (embedded * model.centers[candidates["topic"].to_numpy()]).sum(axis=1)
    examples = (
        candidates.select("topic", "desc")
        .with_columns(
            pl.Series("cercania", closeness),
            pl.col("desc").str.strip_chars().str.slice(0, EXAMPLE_CHARS).alias("desc"),
        )
        .filter(pl.col("desc").str.len_chars() > 0)
        .unique(["topic", "desc"])
        .sort("cercania", descending=True)
        .group_by("topic", maintain_order=True)
        .head(params["examples"])
        .group_by("topic")
        .agg(pl.col("desc").alias("ejemplos"))
    )
    sizes = docs.group_by("topic").agg(pl.len().alias("videos"))
    return (
        pl.DataFrame(
            {
                "rubro": model.rubro,
                "topic": list(range(model.k)),
                "terminos": terms,
                "variado": model.residual(),
            },
            schema_overrides={"topic": pl.Int32},
        )
        .with_columns(
            pl.when(pl.col("variado"))
            .then(pl.lit("Temas variados"))
            .otherwise(pl.col("terminos").list.head(params["label_terms"]).list.join(" · "))
            .alias("etiqueta")
        )
        .join(sizes.with_columns(pl.col("topic").cast(pl.Int32)), on="topic", how="left")
        .join(examples.with_columns(pl.col("topic").cast(pl.Int32)), on="topic", how="left")
        .with_columns(
            pl.col("videos").fill_null(0),
            pl.col("ejemplos").fill_null([]),
            (pl.col("videos").fill_null(0) / docs.height).alias("participacion"),
        )
        .select(
            "rubro", "topic", "etiqueta", "variado", "terminos", "ejemplos", "videos", "participacion"
        )
    )
