"""The notebooks are complete, valid and free of errors. ``FATHOM_NOTEBOOKS=1`` also runs them (this downloads data)."""

import os
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")
FOLDER = Path(__file__).parents[1] / "notebooks"
NOTEBOOKS = sorted(FOLDER.glob("*.ipynb"))
FAMILIES = ("frequent", "correlated", "periodic", "partiallyPeriodic", "segmentPeriodic", "georeferenced",
            "georeferencedPeriodic", "coverage")


def code(notebook):
    return "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")


def test_every_algorithm_has_a_notebook():
    texts = [code(nbformat.read(path, 4)) for path in NOTEBOOKS]
    for family in FAMILIES:
        assert any(f"import {family}" in text or f", {family}" in text for text in texts), family


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.stem)
def test_notebook(path):
    notebook = nbformat.read(path, 4)
    nbformat.validate(notebook)
    compile(code(notebook), str(path), "exec")
    cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert [cell.execution_count for cell in cells] == list(range(1, len(cells) + 1))             # run from top to bottom
    assert not any(output.output_type == "error" for cell in cells for output in cell.outputs)
    assert str(Path.home()) not in path.read_text(encoding="utf-8")                                 # no private path


@pytest.mark.skipif(os.environ.get("FATHOM_NOTEBOOKS") != "1", reason="needs the network; set FATHOM_NOTEBOOKS=1")
@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.stem)
def test_notebook_runs(path):
    client = pytest.importorskip("nbclient").NotebookClient(nbformat.read(path, 4), timeout=300, kernel_name="python3")
    client.execute()
