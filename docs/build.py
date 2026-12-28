"""Writes ``docs/notebooks/*.html`` from the executed notebooks. Needs ``nbconvert``; run ``python docs/build.py``."""

import html
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter
from pygments.formatters import HtmlFormatter

DOCS = Path(__file__).resolve().parent
SOURCE = "https://github.com/veenaRage/FANTOM/blob/main/notebooks/"
PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{title} | FANTOM</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@400;700;800&amp;display=swap">
<link rel="stylesheet" href="../style.css"><link rel="stylesheet" href="code.css"></head><body>
<nav><a href="../index.html">FANTOM</a><a href="../index.html#notebooks">All notebooks</a><a href="{source}">Notebook file</a></nav>
<main class="book">
{body}
<div class="turn"><span>{before}</span><span>{after}</span></div>
</main></body></html>
"""


def titleOf(notebook):
    return notebook.cells[0].source.splitlines()[0].lstrip("# ")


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
        page = PAGE.format(title=html.escape(titleOf(notebook)), source=SOURCE + path.name, body=body,
                           before=link(pages, k - 1, "Previous"), after=link(pages, k + 1, "Next"))
        (target / f"{path.stem}.html").write_text(page, encoding="utf-8")
    dark = HtmlFormatter(style="github-dark").get_style_defs(".highlight")
    light = HtmlFormatter(style="default").get_style_defs(".highlight")
    clear = ".highlight,.highlight pre{background:var(--code)}\n"
    (target / "code.css").write_text(f"{light}\n@media(prefers-color-scheme:dark){{\n{dark}\n}}\n{clear}", encoding="utf-8")


if __name__ == "__main__":
    build()
