"""Nothing that faces outward may name how this org works.

Alex's standing rule: *"This entire org of Claude code agents runs entirely on my
computer and reports only to me... my teammates are only vaguely aware of the
details of the organization. All references to particular meeting digests, agents,
or other things like relay messages need to be expunged from external
communications."*

PyPI is external and so is a docs site. The repository is private today, which is
why this has not leaked, and "private today" is not a guarantee worth resting on.

TWO LISTS, because the fix is not "scrub everything". `PUBLIC` is what faces a
reader and must stay clean. `INTERNAL` is a working document about how a decision
got made, and the rule for those is that they do not ship, which is asserted
separately against the real packaging configuration rather than against a habit.

WHAT IS NOT A DISCLOSURE, and the test says so rather than leaving the next person
to re-derive it. Crediting the source of a model is ordinary attribution:
`causal-graph-format.md` saying the speeding-camera graph comes from Gabriel's
validated figures tells a reader where the numbers came from and nothing about an
org of agents. Naming a colleague as an ACTOR in an internal process does the
opposite, which is why `generation.md` saying "requested by Chatrik" is on the
other list.
"""

import pathlib
import re
import tomllib

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent

#: Faces a reader. Must be clean.
PUBLIC = ["README.md", "CHANGELOG.md", "docs/index.md", "docs/cheat-sheet.md",
          "docs/generating-graphs.md", "docs/drawing.md",
          "docs/api/index.md", "docs/api/graphs.md", "docs/api/inference.md",
          "docs/api/serialization.md", "docs/api/reveal.md"]

#: Working documents. Must not ship, and are not held to the PUBLIC standard
#: until somebody rewrites them for a reader.
INTERNAL = ["docs/generation.md", "docs/engine-decisions.md",
            "docs/causal-graph-format.md", "docs/rendering.md"]

#: Attribution of source material, which is not an org-internals reference.
ALLOWED = ["Gabriel's validated figures", "from Gabriel's"]

PATTERNS = {
    "a seat named as an actor": r"\b(the\s+`?\w+`?\s+seat\b|this seat\b|seat's\b)",
    "a relay message id": r"\brelay\s*\n?\s*\d{3,}\b",
    "a path into the private repo": r"\bagents/[\w\-/{}.,]+",
    "the internal question register": r"\bQ\d{1,2}\b",
    "a colleague as an actor": r"\b(Chatrik|Dina|Kozzy|Konstantinos)\b",
}


def _scan(text):
    for allowed in ALLOWED:
        text = text.replace(allowed, "")
    found = []
    for label, pattern in PATTERNS.items():
        for m in re.finditer(pattern, text):
            line = text.count("\n", 0, m.start()) + 1
            found.append(f"line {line}: {label}: {m.group(0)!r}")
    return found


def test_no_public_document_names_how_this_org_works():
    problems = {}
    for rel in PUBLIC:
        p = ROOT / rel
        assert p.exists(), f"{rel} is on the PUBLIC list and does not exist"
        hits = _scan(p.read_text())
        if hits:
            problems[rel] = hits
    assert not problems, (
        "outward-facing documents name internal machinery:\n"
        + "\n".join(f"  {rel}\n    " + "\n    ".join(h)
                    for rel, h in problems.items())
        + "\n\nEither rewrite the sentence for a reader who has no idea this org "
          "exists, or move the document to the INTERNAL list in this file and "
          "keep it out of what ships."
    )


def test_an_internal_document_is_not_in_the_SHIPPING_SET():
    """Read out of pyproject, not out of memory.

    The `include` list is a whitelist, so `docs/` is absent today and nothing in
    it ships. This test exists for the day somebody adds `/docs` to make the
    README's links resolve, which is a reasonable thing to want and would publish
    every working document with it.
    """
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    include = config["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
    for rel in INTERNAL:
        parent = "/" + rel.split("/")[0]
        assert rel not in include and parent not in include, (
            f"{rel} is an internal working document and the sdist include list "
            f"carries {parent!r}, so it would ship. Name the public documents "
            "individually instead, or move this one out of docs/."
        )


def test_an_internal_document_is_EXCLUDED_FROM_THE_DOCS_SITE():
    """The site is public where the repository is private, so this exclusion is
    the only thing between a working document and a stranger.

    Parsed out of mkdocs.yml rather than trusted, and parsed without a YAML
    dependency: `exclude_docs` is a block scalar of one path per line, so the
    lines are the list. mkdocs reads every file in `docs_dir` whether the nav
    mentions it or not, which is the trap this guards: leaving a page out of
    `nav` does NOT stop it being built and served at its own URL.
    """
    text = (ROOT / "mkdocs.yml").read_text()
    assert "exclude_docs:" in text, "mkdocs.yml has no exclude_docs block"
    block = text.split("exclude_docs:", 1)[1].split("\n", 1)[1]
    excluded = set()
    for line in block.split("\n"):
        if not line.startswith("  ") or not line.strip():
            break
        excluded.add(line.strip())

    for rel in INTERNAL:
        name = rel.split("/", 1)[1] if "/" in rel else rel
        assert name in excluded, (
            f"{rel} is internal and mkdocs.yml does not exclude {name!r}, so the "
            f"site would publish it. exclude_docs currently lists: "
            f"{sorted(excluded)}"
        )


def test_the_BUILT_SITE_carries_nothing_internal():
    """The strongest form of the check, and skipped rather than faked when the
    site has not been built. Scanning sources misses anything a theme or a plugin
    pulls in; scanning the output does not."""
    site = ROOT / "site"
    if not site.exists():
        pytest.skip("site/ not built. `mkdocs build` first.")
    problems = []
    for page in sorted(site.rglob("*.html")):
        hits = _scan(page.read_text(errors="replace"))
        if hits:
            problems.append(f"{page.relative_to(site)}: {hits[:4]}")
    assert not problems, "the built site names internal machinery:\n  " + "\n  ".join(problems)


def test_the_internal_list_is_not_quietly_empty():
    """A guard that has nothing to guard is a guard somebody deleted the subject
    of. If `generation.md` gets rewritten for a reader, move it to PUBLIC rather
    than dropping it from both lists."""
    assert INTERNAL, "INTERNAL is empty, so the shipping assertion is vacuous"
    for rel in INTERNAL:
        assert (ROOT / rel).exists(), f"{rel} is on the INTERNAL list and is gone"


def test_no_public_page_LINKS_TO_an_excluded_one():
    """`mkdocs build --strict` does not catch this, which is why it is here.

    A link from a published page to an excluded one is reported at INFO level,
    not WARNING, so `--strict` builds clean and ships a 404. Found by curling the
    served site rather than by reading the build output: the cheat sheet linked
    twice to the format reference after that reference became internal.
    """
    excluded = {rel.split("/", 1)[1] if "/" in rel else rel for rel in INTERNAL}
    problems = []
    for rel in PUBLIC:
        if not rel.startswith("docs/"):
            continue                      # README and CHANGELOG are not site pages
        text = (ROOT / rel).read_text()
        for name in excluded:
            if f"]({name})" in text:
                problems.append(f"{rel} links to {name}, which the site excludes")
    assert not problems, "\n  ".join([""] + problems)
