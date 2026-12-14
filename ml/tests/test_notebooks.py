"""Notebooks are valid nbformat JSON, every code cell compiles, and each one has a licence gate before training."""

import ast
import json
from pathlib import Path

import pytest

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"
NOTEBOOKS = sorted(NB_DIR.glob("*.ipynb"))


def _code_source(cell) -> str:
    lines = ["".join(cell["source"]).splitlines()]
    kept = [line for line in lines[0] if not line.lstrip().startswith(("!", "%"))]
    return "\n".join(kept)


def test_notebooks_exist():
    assert len(NOTEBOOKS) == 5


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_is_valid_and_compiles(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code_cells
    for cell in code_cells:
        ast.parse(_code_source(cell))  # raises SyntaxError if the cell is broken


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_starts_with_a_licence_gate(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    gate = next(c for c in nb["cells"] if c["cell_type"] == "code")
    assert "LICENCE_CONFIRMED = False" in "".join(gate["source"])
