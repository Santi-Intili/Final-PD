"""Normalización de texto con expresiones de Polars (ARCHITECTURE.md §5.2).

Produce el texto que consumen TF-IDF y el clasificador. Todo ocurre dentro del plan de Polars;
scikit-learn recibe el texto ya preparado.
"""

from __future__ import annotations

import polars as pl

URL_PATTERN = r"https?://\S+|www\.\S+"
MENTION_PATTERN = r"@\S+"
HASHTAG_PATTERN = r"#\S+"
APOSTROPHE_PATTERN = r"['’]"
WORD_PATTERN = r"\p{L}{2,}"
# Variantes de hashtags genéricos que la lista exacta no alcanza: fyppppp, fypシ゚viral, foryou...
GENERIC_PATTERN = r"fyp|foryou|viral|xyz|trending|parati|capcut|creatorsearch|^fy$|^duet|^stitch"

# Palabras vacías: no describen un tema. Inglés y español, más relleno típico de TikTok.
STOPWORDS_EN = (  # noqa: SIM905 - una lista literal de 200 palabras sería ilegible
    "a about above after again against all am an and any are as at be because been before being "
    "below between both but by can could did do does doing down during each few for from further "
    "had has have having he her here hers herself him himself his how i if in into is it its "
    "itself just me more most my myself no nor not now of off on once only or other our ours out "
    "over own same she should so some such than that the their theirs them themselves then there "
    "these they this those through to too under until up very was we were what when where which "
    "while who whom why will with would you your yours yourself yourselves im dont thats its "
    "ive youre cant didnt doesnt isnt wasnt wont lets got get gets go going gonna wanna know "
    "like really one also us let see make made way much many every even still well back new "
    "oh yeah yes ok okay lol omg lmao haha hahaha guys thing things something replying reply "
    "theyre weve youve hes shes whats ill youll id wouldnt couldnt shouldnt arent werent "
    "hasnt havent aint ya yall cuz bc tho pls plz part follow link bio comment comments"
).split()
STOPWORDS_ES = (  # noqa: SIM905
    "de la que el en y a los se del las un por con no una su para es al lo como mas más pero sus "
    "le ya o este si sí porque esta entre cuando muy sin sobre también me hasta hay donde quien "
    "desde todo nos durante todos uno les ni contra otros ese eso ante ellos e esto mí antes "
    "algunos qué unos yo otro otras otra él tanto esa estos mucho quienes nada muchos cual poco "
    "ella estar estas algunas algo nosotros mi mis tú te ti tu tus ellas nosotras vosotros os "
    "mío mía tuyo tuya suyo suya nuestro nuestra esos esas estoy estás está estamos están ser "
    "soy eres somos son fue era tengo tiene tienen hace hacer va voy vamos ver así aqui aquí "
    "ahora hoy bien jaja jajaja jajajaja q pq xq solo cómo"
).split()
STOPWORDS = tuple(sorted(set(STOPWORDS_EN) | set(STOPWORDS_ES)))


def normalized_desc() -> pl.Expr:
    """`desc` en minúsculas, sin URLs, menciones ni hashtags (estos se toman de su lista)."""
    return (
        pl.col("desc")
        .fill_null("")
        .str.to_lowercase()
        .str.replace_all(APOSTROPHE_PATTERN, "")
        .str.replace_all(URL_PATTERN, " ")
        .str.replace_all(MENTION_PATTERN, " ")
        .str.replace_all(HASHTAG_PATTERN, " ")
    )


def seed_table(taxonomy: pl.LazyFrame) -> pl.LazyFrame:
    """Tabla `rubro → semillas`: los hashtags que definen cada rubro en la taxonomía."""
    return taxonomy.group_by("rubro").agg(pl.col("hashtag").alias("semillas"))


def with_topic_tokens(
    lf: pl.LazyFrame, generic: list[str], seeds: pl.LazyFrame
) -> pl.LazyFrame:
    """Agrega `tokens` (lista) y `n_tokens`: palabras y hashtags útiles para los tópicos.

    Se quitan las palabras vacías, los hashtags genéricos y las semillas del propio rubro, que
    describen al rubro completo y no a sus subtemas. Las semillas llegan mediante un join.
    """
    drop = pl.element().is_in([*STOPWORDS, *generic]) | pl.element().str.contains(GENERIC_PATTERN)
    words = normalized_desc().str.extract_all(WORD_PATTERN).list.eval(pl.element().filter(~drop))
    tags = pl.col("hashtags").fill_null([]).list.eval(pl.element().filter(~drop))
    return (
        lf.join(seeds, on="rubro", how="left")
        .with_columns(
            pl.concat_list(words, tags)
            .list.set_difference(pl.col("semillas").fill_null([]))
            .alias("tokens")
        )
        .with_columns(pl.col("tokens").list.len().alias("n_tokens"))
        .drop("semillas")
    )


def topic_documents(
    lf: pl.LazyFrame, generic: list[str], seeds: pl.LazyFrame, min_tokens: int = 3
) -> pl.LazyFrame:
    """Documentos para el modelo de tópicos: `id`, `rubro`, `created_at`, `desc` y `texto`.

    Descarta los textos con menos de `min_tokens` tokens útiles.
    """
    return (
        lf.select("id", "rubro", "created_at", "desc", "hashtags")
        .pipe(with_topic_tokens, generic, seeds)
        .filter(pl.col("n_tokens") >= min_tokens)
        .with_columns(pl.col("tokens").list.sort().list.join(" ").alias("texto"))
        .select("id", "rubro", "created_at", "desc", "texto")
    )


def model_text() -> pl.Expr:
    """Texto del clasificador: descripción normalizada más todos los hashtags, como tokens.

    A diferencia de los tópicos, conserva los hashtags genéricos (`fyp`, `viral`) porque su uso
    puede asociarse al alcance, y no quita palabras vacías: de eso se encarga TF-IDF.
    """
    return pl.concat_str(
        normalized_desc().str.extract_all(WORD_PATTERN).list.join(" "),
        pl.col("hashtags").fill_null([]).list.join(" "),
        separator=" ",
    ).str.strip_chars()
