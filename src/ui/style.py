"""Estilos, formatos argentinos y componentes visuales compartidos por las páginas del panel."""

from __future__ import annotations

import html
import re
from datetime import date, datetime

import polars as pl
import streamlit as st

MONTHS = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
DAY_NAMES = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]

CSS = """
<style>
:root {
  --surface: #ffffff;
  --border: #e4e2dc;
  --text-2: #5f5e5a;
  --accent: #257de0;
  --shadow: 0 1px 2px rgba(25, 25, 25, .04), 0 4px 14px rgba(25, 25, 25, .06);
}
.block-container { padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1240px; }
h1, h2, h3 { letter-spacing: -0.015em; }
[data-testid="stMetric"] {
  background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
  padding: 16px 20px; box-shadow: var(--shadow);
}
[data-testid="stMetricLabel"] p { color: var(--text-2); font-weight: 500; }
/* Las tarjetas nunca cortan con "…": el número se achica con el ancho y los textos bajan de línea. */
[data-testid="stMetricValue"] { font-size: clamp(1.25rem, 2.1vw, 2.25rem); }
[data-testid="stMetricValue"] > div,
[data-testid="stMetricLabel"] p,
[data-testid="stMetricLabel"] div,
[data-testid="stMetricDelta"] div {
  white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
  overflow-wrap: anywhere;
}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] .card-marker) {
  background: var(--surface); box-shadow: var(--shadow);
}
.page-header { margin-bottom: 1.4rem; }
.page-header .eyebrow {
  color: var(--accent); font-weight: 600; font-size: .78rem; letter-spacing: .08em;
  text-transform: uppercase; margin-bottom: .2rem;
}
.page-header h1 { font-size: 2.05rem; font-weight: 700; margin: 0 0 .35rem 0; padding: 0; }
.page-header p { color: var(--text-2); font-size: 1.05rem; margin: 0; max-width: 820px; }
.insight {
  display: flex; gap: .75rem; align-items: flex-start; background: #eef5fd;
  border: 1px solid #cce3fd; border-radius: 12px; padding: .85rem 1rem; margin: .4rem 0 1rem 0;
  color: #191919; line-height: 1.5;
}
.insight .icon { font-size: 1.2rem; line-height: 1.3; }
.chips { display: flex; flex-wrap: wrap; gap: .35rem; margin: .35rem 0 .6rem 0; }
.chip {
  background: #f1f0ec; border: 1px solid var(--border); border-radius: 999px;
  padding: .15rem .65rem; font-size: .85rem; color: #191919;
}
.chip.strong { background: #eef5fd; border-color: #b6d5f8; }
.badge {
  display: inline-block; border-radius: 999px; padding: .1rem .6rem; font-size: .78rem;
  font-weight: 600; margin-left: .35rem; vertical-align: middle;
}
.badge.hot { background: #fff1e8; color: #a3410f; border: 1px solid #f9c7a8; }
.badge.neutral { background: #f1f0ec; color: #5f5e5a; border: 1px solid var(--border); }
.nav-card h3 { margin: .1rem 0 .3rem 0; font-size: 1.2rem; }
.nav-card p { color: var(--text-2); margin: 0 0 .6rem 0; min-height: 2.8em; }
.nav-card .icon { font-size: 1.9rem; }
.step { text-align: left; }
.step .num {
  display: inline-flex; width: 2rem; height: 2rem; border-radius: 50%; align-items: center;
  justify-content: center; background: var(--accent); color: white; font-weight: 700;
  margin-bottom: .5rem;
}
.step h4 { margin: 0 0 .25rem 0; font-size: 1rem; }
.step p { color: var(--text-2); font-size: .92rem; margin: 0; }
.rubro-dot {
  display: inline-block; width: .7rem; height: .7rem; border-radius: 50%; margin-right: .4rem;
  vertical-align: baseline;
}
.semaforo { font-size: 1.05rem; font-weight: 600; padding: .5rem .9rem; border-radius: 10px; }
.semaforo.alto { background: #e7f7ea; color: #0b6b1c; border: 1px solid #9fdcaa; }
.semaforo.medio { background: #fff6e0; color: #8a5a00; border: 1px solid #f6d58a; }
.semaforo.bajo { background: #fdecec; color: #a32627; border: 1px solid #f3b3b3; }
.example { color: #3b3a37; font-size: .92rem; border-left: 3px solid #cce3fd; padding: .1rem .7rem;
  margin: .3rem 0; }
.muted { color: var(--text-2); font-size: .9rem; }
</style>
"""


def apply_style() -> None:
    st.html(CSS)


# Formatos con convención argentina: punto para miles y coma para decimales.


def _swap(text: str) -> str:
    return text.replace(",", "\0").replace(".", ",").replace("\0", ".")


def format_count(value: float | None) -> str:
    return "–" if value is None else _swap(f"{value:,.0f}")


def format_decimal(value: float | None, digits: int = 2) -> str:
    return "–" if value is None else _swap(f"{value:,.{digits}f}")


def format_percent(value: float | None, digits: int = 1) -> str:
    """0,1234 → "12,3 %"."""
    return "–" if value is None else f"{format_decimal(value * 100, digits)} %"


def format_pp(value: float | None, digits: int = 1, signed: bool = True) -> str:
    """Diferencia entre proporciones, en puntos porcentuales: 0,012 → "+1,2 pp"."""
    if value is None:
        return "–"
    sign = "+" if signed and value > 0 else ""
    return f"{sign}{format_decimal(value * 100, digits)} pp"


def format_ratio(value: float | None) -> str:
    return "–" if value is None else f"{format_decimal(value, 1)}×"


def format_change(value: float | None, reference: float | None, suffix: str = "vs. promedio") -> str | None:
    """Cambio relativo con signo: 1,3 frente a 1,0 → "+30 % vs. promedio" (Streamlit lee el signo)."""
    if value is None or not reference:
        return None
    change = value / reference - 1
    sign = "+" if change >= 0 else "-"
    return f"{sign}{format_decimal(abs(change) * 100, 0)} % {suffix}"


def format_views(value: float | None) -> str:
    """Abrevia en millones, escrito completo para evitar ambigüedades como "mil M"."""
    if value is None:
        return "–"
    return f"{format_count(value / 1e6)} millones" if value >= 1e6 else format_count(value)


def format_month(value: date | datetime) -> str:
    return f"{MONTHS[value.month - 1]} {value.year}"


def format_date(value: date | datetime) -> str:
    return value.strftime("%d/%m/%Y")


def format_hour(hour: int) -> str:
    return f"{hour:02d}:00"


# Los mismos formatos como expresiones de Polars, para las tablas del panel (sin recorrer filas).


def expr_count(expr: pl.Expr) -> pl.Expr:
    """1234567 → "1.234.567": se invierte el texto, se agrupa de a tres dígitos y se vuelve."""
    return (
        expr.round(0)
        .cast(pl.Int64)
        .cast(pl.String)
        .str.reverse()
        .str.replace_all(r"(\d{3})", "$1.")
        .str.reverse()
        .str.replace(r"^(-?)\.", "$1")
        .fill_null("–")
    )


def _decimal(expr: pl.Expr, digits: int) -> pl.Expr:
    """Como `expr_decimal`, pero deja los nulos como nulos para poder agregarles un sufijo."""
    return expr.round(digits).cast(pl.String).str.replace(".", ",", literal=True)


def expr_decimal(expr: pl.Expr, digits: int = 2) -> pl.Expr:
    return _decimal(expr, digits).fill_null("–")


def expr_percent(expr: pl.Expr, digits: int = 1) -> pl.Expr:
    return (_decimal(expr * 100, digits) + pl.lit(" %")).fill_null("–")


def expr_pp(expr: pl.Expr, digits: int = 1) -> pl.Expr:
    sign = pl.when(expr > 0).then(pl.lit("+")).otherwise(pl.lit(""))
    return (sign + _decimal(expr * 100, digits) + pl.lit(" pp")).fill_null("–")


# Componentes


def _inline_markdown(text: str) -> str:
    """Escapa HTML y convierte **negrita** en <strong>."""
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html.escape(text))


def page_header(title: str, subtitle: str, eyebrow: str = "") -> None:
    eyebrow_html = f'<div class="eyebrow">{html.escape(eyebrow)}</div>' if eyebrow else ""
    st.html(
        f'<div class="page-header">{eyebrow_html}<h1>{html.escape(title)}</h1>'
        f"<p>{_inline_markdown(subtitle)}</p></div>"
    )


def insight(text: str, icon: str = "💡") -> None:
    """Conclusión automática en lenguaje natural, destacada."""
    st.html(
        f'<div class="insight"><span class="icon">{icon}</span>'
        f"<span>{_inline_markdown(text)}</span></div>"
    )


def kpi(
    container,
    label: str,
    value: str,
    delta: str | None = None,
    help: str | None = None,
    delta_color: str = "normal",
) -> None:
    container.metric(label, value, delta, help=help, delta_color=delta_color, border=False)


def chips(terms: list[str], strong: int = 0) -> None:
    items = "".join(
        f'<span class="chip{" strong" if i < strong else ""}">{html.escape(term)}</span>'
        for i, term in enumerate(terms)
    )
    st.html(f'<div class="chips">{items}</div>')


def badge(text: str, kind: str = "hot") -> str:
    return f'<span class="badge {kind}">{html.escape(text)}</span>'


def rubro_dot(color: str) -> str:
    return f'<span class="rubro-dot" style="background:{color}"></span>'


def section(title: str, caption: str | None = None) -> None:
    st.subheader(title, anchor=False)
    if caption:
        st.caption(caption)


def empty_state(title: str, message: str, command: str | None = None, icon: str = "🗂️") -> None:
    """Mensaje amable cuando faltan datos o artefactos, con el comando exacto para generarlos."""
    with st.container(border=True):
        st.markdown(f"### {icon} {title}")
        st.markdown(message)
        if command:
            st.markdown("Para generarlos, ejecuta en la carpeta del proyecto:")
            st.code(command, language="bash")
