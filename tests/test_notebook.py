"""The notebook is generated, so the generator has to keep working.

Executing the notebook needs jupyter, which is not a dependency -- so what is
checked here is everything that can be checked without a kernel: that the
generator runs, that the committed notebook matches what it produces (minus
outputs), and that every code cell compiles. A cell that does not compile fails
three minutes into a run otherwise, and only for whoever ran it.
"""

import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
BUILD = ROOT / "notebook" / "build_tour.py"
NOTEBOOK = ROOT / "notebook" / "tour.ipynb"


@pytest.fixture(scope="module")
def committed():
    return json.loads(NOTEBOOK.read_text())


def _sources(nb):
    return [("".join(c["source"]), c["cell_type"]) for c in nb["cells"]]


def test_every_code_cell_compiles(committed):
    for i, (src, kind) in enumerate(_sources(committed)):
        if kind != "code":
            continue
        try:
            compile(src, f"<cell {i}>", "exec")
        except SyntaxError as e:
            raise AssertionError(f"cell {i} does not compile: {e}\n\n{src}") from None


def test_the_committed_notebook_matches_its_generator(tmp_path):
    """Edit build_tour.py without regenerating and this fails."""
    staged = tmp_path / "notebook"
    staged.mkdir()
    (staged / "build_tour.py").write_text(BUILD.read_text())
    subprocess.run([sys.executable, str(staged / "build_tour.py")],
                   check=True, capture_output=True)
    fresh = json.loads((staged / "tour.ipynb").read_text())
    assert _sources(fresh) == _sources(json.loads(NOTEBOOK.read_text())), (
        "notebook/tour.ipynb is out of step with notebook/build_tour.py -- "
        "regenerate with `uv run python notebook/build_tour.py`"
    )


def test_outputs_are_committed(committed):
    """A deliberate choice: Alex explores it without running it."""
    code = [c for c in committed["cells"] if c["cell_type"] == "code"]
    with_outputs = [c for c in code if c["outputs"]]
    assert len(with_outputs) >= len(code) - 1, (
        f"only {len(with_outputs)} of {len(code)} code cells carry outputs; "
        "re-execute before committing"
    )


def test_no_cell_errored(committed):
    for i, c in enumerate(committed["cells"]):
        if c["cell_type"] != "code":
            continue
        for out in c["outputs"]:
            assert out["output_type"] != "error", (
                f"cell {i} errored when the notebook was executed: "
                f"{out.get('ename')}: {out.get('evalue')}"
            )


# -- the tutorial, built the same way ----------------------------------------

TUTORIAL_BUILD = ROOT / "notebook" / "build_tutorial.py"
TUTORIAL = ROOT / "notebook" / "tutorial.ipynb"


@pytest.fixture(scope="module")
def tutorial():
    return json.loads(TUTORIAL.read_text())


def test_every_tutorial_cell_compiles(tutorial):
    for i, (src, kind) in enumerate(_sources(tutorial)):
        if kind != "code":
            continue
        try:
            compile(src, f"<cell {i}>", "exec")
        except SyntaxError as e:
            raise AssertionError(f"cell {i} does not compile: {e}\n\n{src}") from None


def test_the_tutorial_matches_its_generator(tmp_path):
    staged = tmp_path / "notebook"
    staged.mkdir()
    (staged / "build_tutorial.py").write_text(TUTORIAL_BUILD.read_text())
    subprocess.run([sys.executable, str(staged / "build_tutorial.py")],
                   check=True, capture_output=True)
    fresh = json.loads((staged / "tutorial.ipynb").read_text())
    assert _sources(fresh) == _sources(json.loads(TUTORIAL.read_text())), (
        "notebook/tutorial.ipynb is out of step with build_tutorial.py"
    )


def test_no_tutorial_cell_errored(tutorial):
    for i, c in enumerate(tutorial["cells"]):
        if c["cell_type"] != "code":
            continue
        for out in c["outputs"]:
            assert out["output_type"] != "error", (
                f"cell {i} errored: {out.get('ename')}: {out.get('evalue')}"
            )


def test_the_tutorial_has_no_em_dashes():
    """A house style rule, and one worth enforcing rather than remembering."""
    text = TUTORIAL_BUILD.read_text()
    assert "—" not in text, "em dash in the tutorial"
    assert " -- " not in text, "pseudo em dash in the tutorial"
