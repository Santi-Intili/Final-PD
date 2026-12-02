import polars as pl

from src.models.topics import fit_rubro, topic_table

PARAMS = {
    "tfidf": {"min_df": 1, "max_df": 1.0, "max_features": 1000},
    "lsa_components": 5,
    "kmeans": {"batch_size": 256, "n_init": 3},
    "k_grid": [2, 3],
    "silhouette_sample": 200,
    "top_terms": 4,
    "label_terms": 2,
    "examples": 2,
}
THEMES = {
    "tacos": "tacos birria salsa tortilla pastor",
    "pizza": "pizza mozzarella horno masa pepperoni",
    "sushi": "sushi salmon arroz nigiri wasabi",
}


def documents() -> pl.DataFrame:
    rows = []
    for theme, words in THEMES.items():
        vocabulary = words.split()
        for i in range(60):
            text = " ".join(sorted({vocabulary[i % 5], vocabulary[(i + 1) % 5], vocabulary[(i + 2) % 5]}))
            rows.append({"tema": theme, "texto": f"{text} v{i}", "desc": f"{theme} {i}"})
    return pl.DataFrame(rows)


def test_recovers_clear_themes_and_labels_them():
    docs = documents()
    model = fit_rubro("gastronomia", docs["texto"].to_list(), PARAMS, seed=42)
    assert model.k == 3
    assert model.report["silhouette_por_k"]["3"] > model.report["silhouette_por_k"]["2"]

    docs = docs.with_columns(pl.Series("topic", model.predict(docs["texto"].to_list(), batch=50)))
    # Cada tema real queda en un solo tópico, y tópicos distintos para temas distintos.
    purity = docs.group_by("tema").agg(pl.col("topic").n_unique().alias("n"), pl.col("topic").first())
    assert purity["n"].to_list() == [1, 1, 1]
    assert purity["topic"].n_unique() == 3

    table = topic_table(model, docs, PARAMS)
    assert table.height == 3
    assert table["videos"].sum() == docs.height
    for terms in table["terminos"].to_list():
        assert any(set(terms[:3]) <= set(words.split()) for words in THEMES.values())
    assert all(len(examples) == 2 for examples in table["ejemplos"].to_list())
