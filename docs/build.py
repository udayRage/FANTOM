"""Writes ``docs/notebooks/*.html`` from the executed notebooks. Needs ``nbconvert``; run ``python docs/build.py``."""

import html
import re
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter
from pygments.formatters import HtmlFormatter

DOCS = Path(__file__).resolve().parent
SOURCE = "https://github.com/veenaRage/atfpm/blob/main/notebooks/"
PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{title} | ATFPM</title>
<meta name="description" content="{about}">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@400;700;800&amp;display=swap">
<link rel="icon" href="../icon.svg" type="image/svg+xml"><link rel="stylesheet" href="../style.css"><link rel="stylesheet" href="code.css"></head><body>
<nav><a href="../index.html">ATFPM</a><a href="../algorithms.html">Algorithms</a><a href="../solo.html">Solo</a><a href="../client.html">Client</a><a href="../server.html">Server</a><a href="../developer.html">Developer</a><a href="../index.html#notebooks">All notebooks</a><a href="{source}">Notebook file</a><a class="feedback" href="https://github.com/veenaRage/atfpm/issues/new?template=feedback.yml">Give feedback</a></nav>
<main class="book">
{body}
<div class="turn"><span>{before}</span><span>{after}</span></div>
</main></body></html>
"""


def titleOf(notebook):
    return notebook.cells[0].source.splitlines()[0].lstrip("# ")


def describe(notebook):
    """The first paragraph of a notebook as plain text."""
    text = " ".join(notebook.cells[0].source.split("\n\n")[1].split())
    return re.sub(r"[*`]|\[([^]]*)\]\([^)]*\)", lambda m: m[1] or "", text)


def alternatives(notebook):
    """A description of every figure, from the call that draws it."""
    kinds = {"plotPartition": "Line chart of membership functions", "plotPatterns": "Bar chart of the strongest patterns",
             "plotTimeline": "Timeline of the degree of patterns", "plotMap": "Map of the places in patterns"}
    for cell in notebook.cells:
        if any("image/png" in output.get("data", {}) for output in cell.get("outputs", ())):
            name, rest = re.findall(r"^(plot\w+)\((.*)", cell.source, re.M)[-1]
            if name == "plotSweep":
                yield f"Two line charts: number of patterns and runtime for several values of {rest.split(chr(34))[1]}"
            else:
                title = re.search(r'title="([^"]*)"', rest)
                yield kinds[name] + (f": {title[1]}" if title else "")


def link(pages, k, text):
    if not 0 <= k < len(pages):
        return ""
    path, notebook = pages[k]
    return f'<a href="{path.stem}.html">{text}: {html.escape(titleOf(notebook))}</a>'


def build():
    target = DOCS / "notebooks"
    target.mkdir(exist_ok=True)
    pages = [(path, nbformat.read(path, 4)) for path in sorted((DOCS.parent / "notebooks").glob("*.ipynb"))]
    exporter = HTMLExporter(template_name="basic")
    for k, (path, notebook) in enumerate(pages):
        body, _ = exporter.from_notebook_node(notebook)
        texts = alternatives(notebook)
        body = re.sub(r'<img alt="[^"]*"', lambda _: f'<img alt="{html.escape(next(texts))}"', body)
        page = PAGE.format(about=html.escape(describe(notebook)), title=html.escape(titleOf(notebook)), source=SOURCE + path.name, body=body,
                           before=link(pages, k - 1, "Previous"), after=link(pages, k + 1, "Next"))
        (target / f"{path.stem}.html").write_text(page, encoding="utf-8")
    dark = HtmlFormatter(style="github-dark").get_style_defs(".highlight")
    light = HtmlFormatter(style="default").get_style_defs(".highlight")
    clear = ".highlight,.highlight pre{background:var(--code)}\n"
    (target / "code.css").write_text(f"{light}\n@media(prefers-color-scheme:dark){{\n{dark}\n}}\n{clear}", encoding="utf-8")


if __name__ == "__main__":
    build()
