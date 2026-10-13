"""The figures the pages embed exist, are built from the library, and have no orphans.

A FIGURE IS THE ONE KIND OF DOCUMENTATION A READER CANNOT CHECK. Prose next to
code can be read against it; a number in a page is executed by this suite. A
picture is believed. So the guards here are about the two failures that make a
picture lie without looking wrong: a name that no longer resolves, which renders
as a broken image icon on a page that is otherwise fine, and a figure left
behind after the page that embedded it moved on, which goes on being served and
goes on being out of date because nothing rebuilds it.

They are deliberately NOT byte-comparison guards. matplotlib's SVG output moves
with its version, so comparing bytes would fail on an upgrade rather than on a
change to the library, which is the opposite of useful.
"""

import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIGURES = ROOT / "docs" / "figures"

#: Every public markdown page, which is where a figure can be embedded.
PAGES = sorted(p for p in (ROOT / "docs").rglob("*.md"))

EMBED = re.compile(r"!\[[^\]]*\]\(([^)]*figures/[^)]+)\)")


def _embedded():
    """figure stem -> the pages that embed it."""
    found = {}
    for page in PAGES:
        for ref in EMBED.findall(page.read_text()):
            found.setdefault(pathlib.PurePosixPath(ref).stem, []).append(
                page.relative_to(ROOT).as_posix())
    return found


def test_every_figure_a_page_embeds_EXISTS():
    """A renamed figure is a broken image on a page that otherwise reads fine."""
    missing = {stem: pages for stem, pages in _embedded().items()
               if not (FIGURES / f"{stem}.svg").exists()}
    assert not missing, (
        f"these figures are embedded and not in docs/figures/: {missing}.\n"
        "  Build them: uv run --group dev python illustrations/build.py"
    )


def test_every_figure_ON_DISK_is_embedded_somewhere():
    """An orphan goes on being served and goes on being stale, silently."""
    embedded = set(_embedded())
    orphans = sorted(p.stem for p in FIGURES.glob("*.svg")
                     if p.stem not in embedded)
    assert not orphans, (
        f"these figures are in docs/figures/ and no page embeds them: {orphans}. "
        "Either embed them or delete them, because nothing will notice when one "
        "stops matching the library."
    )


def test_the_builder_declares_every_figure_on_disk():
    """`illustrations/build.py` is the only thing that may write to that directory.

    A figure drawn by hand once, dropped in and never rebuilt is the thing this
    rules out: it cannot be regenerated, so it silently becomes a picture of a
    library that no longer exists.
    """
    import sys
    sys.path.insert(0, str(ROOT / "illustrations"))
    try:
        import build
    finally:
        sys.path.pop(0)
    declared = set(build.FIGURES)
    on_disk = {p.stem for p in FIGURES.glob("*.svg")}
    assert on_disk <= declared, (
        f"{sorted(on_disk - declared)} are in docs/figures/ and "
        "illustrations/build.py cannot rebuild them"
    )


@pytest.mark.parametrize("name", sorted(
    {p.stem for p in (ROOT / "docs" / "figures").glob("*.svg")}))
def test_a_figure_still_builds(name):
    """Every figure is built from the library, so a figure cannot depict a graph
    the library would not produce. This runs the builder rather than comparing
    output: what it catches is a figure whose graph no longer constructs.
    """
    pytest.importorskip("matplotlib")
    import sys
    sys.path.insert(0, str(ROOT / "illustrations"))
    try:
        import build
        build.build([name], out=pathlib.Path(
            __import__("tempfile").mkdtemp(prefix="pf-figures-")))
    finally:
        sys.path.pop(0)
