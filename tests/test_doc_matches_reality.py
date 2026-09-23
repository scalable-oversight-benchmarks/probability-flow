"""The shipped spec must describe the shipped documents.

This exists because it already failed once: the CPD tag was renamed in the code
and three places in the doc kept the old name, so a reader written from the doc
would have matched on a tag that is never emitted. The information existed and
nothing checked that the document still agreed with it.
"""

import json
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "causal-graph-format.md"
EXAMPLES = [ROOT / "examples" / "spare-key-example.json",
            ROOT / "examples" / "speeding-camera.json"]


@pytest.fixture(scope="module")
def shipped():
    return [json.loads(p.read_text()) for p in EXAMPLES]


def _snippets():
    return re.findall(r"```json\n(.*?)```", DOC.read_text(), re.S)


def test_every_json_snippet_uses_real_ids(shipped):
    real = {v["id"] for d in shipped for v in d["variables"]}
    for i, block in enumerate(_snippets(), 1):
        unknown = set(re.findall(r'"(v\d+)"', block)) - real
        assert not unknown, f"snippet {i} references ids not in any document: {unknown}"


def test_every_json_snippet_uses_real_names(shipped):
    real = ({v["name"] for d in shipped for v in d["variables"]}
            | {d["name"] for d in shipped})
    for i, block in enumerate(_snippets(), 1):
        stale = set(re.findall(r'"name": "([^"]+)"', block)) - real
        assert not stale, f"snippet {i} names variables that do not exist: {stale}"


def test_every_cpd_tag_the_doc_names_is_one_the_emitter_produces(shipped):
    emitted = {c["cpd"]["type"] for d in shipped for c in d["cpds"]}
    named = set(re.findall(r'`(\w*_?evidence|table)`', DOC.read_text()))
    named |= set(re.findall(r'"type": "(\w+)"', DOC.read_text()))
    # anything the doc presents as a tag must be emitted, or be explicitly
    # marked as a future member
    future = {"noisy_or", "noisy_and", "multi_gated_evidence", "correlated_evidence"}
    for tag in named - future:
        if tag in {"evidence"}:          # the English word, not a tag
            continue
        assert tag in emitted, (
            f"the doc names CPD tag {tag!r}, which the emitter never produces; "
            f"it emits {sorted(emitted)}"
        )


def test_every_edge_kind_the_doc_names_is_one_the_emitter_produces(shipped):
    emitted = {e["kind"] for d in shipped for e in d["edges"]}
    named = set(re.findall(r'`"(\w+)"`', DOC.read_text())) & {
        "causal", "constitutive", "gating", "enabling"}
    for kind in named:
        assert kind in emitted, (
            f"the doc names edge kind {kind!r}; the emitter produces {sorted(emitted)}"
        )


def test_every_top_level_field_the_doc_names_is_emitted(shipped):
    emitted = set(shipped[0])
    for field in ("format", "version", "name", "produced_by",
                  "variables", "edges", "cpds"):
        assert field in emitted
        assert f"`{field}`" in DOC.read_text() or f'"{field}"' in DOC.read_text()


def test_the_documents_round_trip_as_textual_no_ops():
    """The doc promises this; it has to stay true."""
    from probability_flow import CausalGraph

    for p in EXAMPLES:
        text = p.read_text()
        assert CausalGraph.from_json(text).to_json() == text, (
            f"{p.name} is not the canonical emission, so a consumer's first "
            "round-trip would produce a textually different file"
        )


def test_every_relative_link_in_the_doc_resolves():
    """The gap the rename exposed.

    When the files were renamed, this module failed -- but only because it names
    the paths itself, so it raised FileNotFoundError rather than detecting a
    stale link. A broken markdown link INSIDE the doc would still have shipped.
    """
    text = DOC.read_text()
    links = re.findall(r"\]\((\.\./[^)#]+|[a-zA-Z][^):#]*\.(?:md|json|py))\)", text)
    assert links, "expected the doc to link to its examples"
    for link in links:
        target = (DOC.parent / link).resolve()
        assert target.exists(), f"{DOC.name} links to {link!r}, which does not exist"
