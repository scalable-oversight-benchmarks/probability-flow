"""The shipped spec must describe the shipped documents.

This exists because it already failed once: the CPD tag was renamed in the code
and three places in the doc kept the old name, so a reader written from the doc
would have matched on a tag that is never emitted. The information existed and
nothing checked that the document still agreed with it.

WHAT THIS MODULE DOES NOT COVER
===============================
Read this before concluding that a passing suite means the doc is accurate. Each
line below is a real failure that shipped *while this module was green*, which is
the general lesson: **a test built from a specific incident covers that incident.**

- **Code docstrings.** `independent.py` said `gated_evidence` and "interchange
  format" for weeks after both were renamed. Nothing here reads package source
  prose. `test_no_stale_tag_name_anywhere` now covers CPD tags specifically, and
  only those.
- **Whether a prose claim is TRUE.** The checks below are existence checks. A
  sentence can name only real fields and still describe behaviour the library
  does not have. The `produced_by` reservation said the field did not exist while
  both examples populated it; every identifier in it was real.
- **Claims that went stale in the SAFE direction.** A document under-claiming its
  own capabilities reads as honest and is therefore not looked at. The
  "Reservations" and "Proposed" sections have exactly this shape — written early,
  rarely revisited — and nothing can check them automatically, because
  "this is still an open question" is not a fact about the code.
- **Numbers in prose**, with one exception. Posteriors, tolerances and bit counts
  quoted in the doc are not recomputed. The exception is the leak figures written
  as ``N`` at ``p = X``, which are now checked against the formula printed beside
  them, because that pair went stale in both files at once and the stale reading
  argued against the point the sentence was making. Adding that check is what
  narrowed this bullet from "none" to "one shape".
- **The examples themselves being good examples.** Round-tripping is checked;
  whether they exercise anything worth exercising is not.
"""

import json
import pathlib
import re

import pytest

from probability_flow import logical

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "causal-graph-format.md"
EXAMPLES = [ROOT / "examples" / "speeding-camera.json",
            ROOT / "examples" / "twelve-angry-men.json"]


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


def _section(title):
    """The body of one `## ` section of the doc."""
    m = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)",
                  DOC.read_text(), re.S | re.M)
    assert m, f"the doc no longer has a {title!r} section"
    return m.group(1)


def test_every_cpd_tag_the_doc_names_is_one_the_emitter_produces(shipped):
    """A tag in the doc is emitted by an example, or the doc says it is not.

    The exemption is granted by the DOCUMENT -- its own "Specified but NOT
    EMITTED" section -- rather than by a list kept here. A duplicate list in the
    test is the same failure mode the module exists to catch: two places holding
    the same fact, one of them going stale. Delete the disclaimer without adding
    an example and this fires.
    """
    emitted = {c["cpd"]["type"] for d in shipped for c in d["cpds"]}
    # What the doc SPECIFIES: a `### \`tag\`` heading, or a tag written into an
    # example snippet. Deliberately not every backticked word in prose -- the
    # union paragraph names a hypothetical future tag to make a point about
    # versioning, and that is not a claim the tag exists.
    named = set(re.findall(r'^### `(\w+)`', DOC.read_text(), re.M))
    named |= {t for block in _snippets()
              for t in re.findall(r'"type": "(\w+)"', block)}
    disclaimed = set(re.findall(r'`(\w+)`', _section("Specified but NOT EMITTED")))
    disclaimed |= set(re.findall(
        r'`"?(\w+)"?`', _section("Proposed — not decided by the code")))
    for tag in named - {"evidence"}:     # the English word, not a tag
        assert tag in emitted or tag in disclaimed, (
            f"the doc names CPD tag {tag!r}, which no example contains and the "
            f'"Specified but NOT EMITTED" section does not mention. Examples '
            f"emit {sorted(emitted)}."
        )


def test_a_disclaimed_tag_is_still_one_the_emitter_can_produce():
    """"Not in the examples" must not quietly become "not implemented"."""
    from probability_flow import CausalGraph, to_json

    g = CausalGraph("t")
    a, b = g.add_variable("a"), g.add_variable("b")
    a.set_prior(0.5), b.set_prior(0.5)
    d = g.add_definition("d")
    a.constitutes(d), b.constitutes(d)
    d.set_cpd(logical.And(over=[a, b]))
    assert '"type": "logical"' in to_json(g)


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
    for field in ("format", "version", "name", "hypothesis", "produced_by",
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
        # TWO PLACES, because a document in `docs/` is read in two contexts and
        # one relative link cannot be correct in both. In the repository the
        # examples sit at the root; on the documentation site they are served
        # beside the page, staged there by `hooks/stage_notebooks.py`. So a
        # SITE-relative link is checked against the repository root, which still
        # catches the thing this test is for: a target that exists nowhere.
        #
        # This caught me rather than the other way round. I pointed these links
        # at the staged location, ran the suite locally where `docs/examples/`
        # happened to exist as a gitignored BUILD ARTIFACT, and shipped a link
        # that resolved on my machine and on no clean checkout.
        candidates = [(DOC.parent / link).resolve(), (ROOT / link).resolve()]
        assert any(c.exists() for c in candidates), (
            f"{DOC.name} links to {link!r}, which does not exist beside the "
            f"document or at the repository root"
        )


# -- widenings, each from a failure this module did not catch ----------------

def _package_source():
    src = ROOT / "probability_flow"
    return {f.name: f.read_text() for f in sorted(src.glob("*.py"))}


def test_every_dotted_code_reference_in_the_doc_resolves():
    """`serialize.edge_ref` shipped in the doc after the function was removed.

    A dotted `module.attr` in backticks is an unambiguous claim about the code,
    which makes it worth checking and cheap to check.
    """
    import importlib

    refs = set(re.findall(r"`([a-z_]+)\.([a-z_][a-z_0-9]*)`", DOC.read_text()))
    assert refs, "expected the doc to reference code by module.attr"
    for module, attr in sorted(refs):
        try:
            mod = importlib.import_module(f"probability_flow.{module}")
        except ModuleNotFoundError:
            continue                       # `graph.parents` etc. -- an instance
        assert hasattr(mod, attr), (
            f"the doc references `{module}.{attr}`, which does not exist in "
            f"probability_flow/{module}.py"
        )


def test_every_class_name_the_doc_backticks_is_importable():
    import probability_flow

    names = set(re.findall(r"`([A-Z][A-Za-z]+)`", DOC.read_text()))
    known_english = {"JSON", "AND", "NOT", "OR", "SUM"}
    for name in sorted(names - known_english):
        assert hasattr(probability_flow, name), (
            f"the doc backticks `{name}` as if it were a class; "
            "probability_flow does not export it"
        )


def test_no_stale_tag_name_anywhere(shipped):
    """The gated_evidence case: a renamed tag surviving in a code docstring."""
    source = _package_source()
    real = {c["cpd"]["type"] for d in shipped for c in d["cpds"]} | {"logical"}
    # ...or a real Python name: `add_evidence` is a method, not a tag. What
    # `gated_evidence` was is neither, which is exactly the shape to catch.
    defined = {m for text in source.values()
               for m in re.findall(r"^\s*(?:def|class)\s+(\w+)", text, re.M)}

    haystack = dict(source)
    haystack[DOC.name] = DOC.read_text()
    for where, text in haystack.items():
        for found in set(re.findall(r"[`\"'](\w+_evidence)[`\"']", text)):
            assert found in real or found in defined, (
                f"{where} names {found!r} as a CPD tag; the tags are "
                f"{sorted(real)} and no such function or class exists either. "
                "A rename left this behind."
            )


def test_every_definitional_node_in_EVERY_document_states_its_operator(shipped):
    """The check that (b) actually needed, over both documents rather than one.

    (b) was "tag definitional types". I converted one example, reported
    speeding-camera as unchanged, and it was unchanged BECAUSE I had not
    converted it -- in the externally-validated document, which is the one a
    consumer is pointed at. The test I wrote at the time queried a single
    example, so it could not catch that. It now asserts one per shipped
    document, so it does not quietly weaken as documents come and go.

    The invariant is about SHIPPED ARTIFACTS, so it lives here, where the
    fixture is every shipped artifact.
    """
    found = 0
    for doc in shipped:
        names = {v["id"]: v["name"] for v in doc["variables"]}
        definitional = {e["target"] for e in doc["edges"]
                        if e["kind"] == "constitutive"}
        for spec in doc["cpds"]:
            if spec["variable"] not in definitional:
                continue
            found += 1
            cpd = spec["cpd"]
            assert cpd["type"] == "logical", (
                f"{names[spec['variable']]!r} is definitional but ships as "
                f"{cpd['type']!r}, so a consumer has to infer its operator from "
                "the rows before it can word the node"
            )
            assert cpd["operator"] in ("and", "or", "at_least", "exactly", "at_most")
            if cpd["operator"] in ("at_least", "exactly", "at_most"):
                assert "k" in cpd
    assert found >= len(shipped), (
        "expected a definitional node in each shipped document")


def test_the_doc_tells_a_reader_it_may_not_IGNORE_gates(shipped):
    """`gates` is an optional field inside a KNOWN tag, so a reader that does not
    implement it skips it and still gets a well-formed CPD -- with the gating
    silently gone. Both shipped documents contain gates, so this is live."""
    gated = [c for d in shipped for c in d["cpds"] if "gates" in c["cpd"]]
    assert gated, "expected the examples to exercise gating"
    text = DOC.read_text()
    assert "must reject" in text.lower() and "gates" in text, (
        "the format document has to say that a reader which does not implement "
        "`gates` REJECTS the CPD rather than ignoring the field"
    )


def test_NO_PUBLIC_PAGE_quotes_a_stale_version():
    """The generalisation of the test below, which only ever looked at one file.

    The format document's snippets were checked and nothing checked the other
    pages, so the generation page sat quoting `generator_version: '1.4.0'` two
    releases later. A reader comparing that against what they get concludes
    something is wrong with their install.

    Any version-shaped string on a public page has to be the current one. A page
    that wants to talk about an OLD version says so in prose rather than quoting
    it as output.
    """
    import probability_flow

    here = probability_flow.__version__
    stale = []
    for rel in ["README.md", "docs/cheat-sheet.md", "docs/index.md",
                "docs/generating-graphs.md", "docs/drawing.md"]:
        path = ROOT / rel
        if not path.exists():
            continue
        # INSIDE A FENCE ONLY. A version in a code block is output or document
        # content, and a reader copies it: the cheat sheet carried
        # `"version": "1.3.0"` in a JSON snippet two releases later, which the
        # current reader REFUSES outright. Prose is different and is left alone,
        # because "if you installed this before 1.4.0" is a true sentence about a
        # historical boundary and will stay true.
        for fence in re.findall(r"^```[a-z]*\n(.*?)^```", path.read_text(),
                                re.S | re.M):
            for quoted in sorted(set(re.findall(r"\b1\.\d+\.\d+\b", fence))):
                if quoted != here:
                    stale.append(f"{rel} quotes {quoted} in a code block, "
                                 f"this is {here}")
    assert not stale, "\n  ".join([""] + stale)


def test_every_version_in_a_SNIPPET_is_one_this_reader_would_accept():
    """A snippet showing an out-of-series version is a document that will not load.

    The format document's own snippets carried `"version": "1.3.0"` after the
    library went to 1.4.0, and compatibility is the first two numbers, so anyone
    copying that snippet got a hard refusal from the reader. Nothing caught it:
    the field-name tests check KEYS and the id and name tests check the other
    values, so the one value that decides whether a document loads at all went
    unchecked.
    """
    # THE SERIES COMES FROM THE SCHEMA VERSION, NOT THE PACKAGE VERSION. This read
    # `probability_flow.__version__` and the two were always equal, so it was
    # right by coincidence. They can now differ: 1.5.0 was spent on a generator
    # change and the DOCUMENT format did not move, so the thing that decides
    # whether a reader accepts a snippet is `serialize.VERSION`. Asking the
    # package version made this test fail on snippets a reader accepts perfectly
    # well. (Whether the two numbers SHOULD be allowed to differ is Alex's open
    # ruling; this test must track whichever number governs the reader either way.)
    import probability_flow
    from probability_flow.serialize import VERSION

    # TWO NUMBERS, TWO FIELDS, and this function checks both: a snippet's
    # `"version"` is the DOCUMENT FORMAT and is governed by `serialize.VERSION`,
    # while its `"library"` records WHICH LIBRARY WROTE IT and is the package
    # version. They were always equal, so reading one for both was right by
    # coincidence until 1.5.0 was spent on a generator change the format did not
    # share.
    series = ".".join(VERSION.split(".")[:2])
    for i, snippet in enumerate(_snippets()):
        for quoted in re.findall(r'"version":\s*"([^"]+)"', snippet):
            assert quoted.startswith(series + "."), (
                f"snippet {i} shows version {quoted!r}, which this reader "
                f"({VERSION}) would refuse: compatibility is "
                f"the first two numbers and it is in the {series} series. A reader "
                "copying that snippet gets a ValueError."
            )
        for quoted in re.findall(r'"library":\s*"probability-flow ([^"]+)"', snippet):
            assert quoted == probability_flow.__version__, (
                f"snippet {i} says it was written by probability-flow {quoted!r}, "
                f"but this is {probability_flow.__version__}"
            )


def test_every_json_FIELD_the_doc_names_actually_appears_in_a_document(shipped):
    """The third instance of one gap: a renamed thing surviving in prose.

    First it was a CPD tag in the doc (`gated_evidence`), then a tag in a code
    docstring, and then `weights` when the field became `likelihood_ratios`.
    Each time the checks in place looked at a narrower thing than the rename
    touched. Tags and dotted references are covered above; FIELD NAMES were not.

    Every quoted-and-backticked lower_snake_case token in the doc has to be a key
    that occurs somewhere in a shipped document -- or be listed as a non-field
    below, because the doc legitimately backticks words that are not fields.
    """
    def tokens(node, out):
        """Every key AND every string value -- `exactly` is an operator VALUE,
        not a key, and the doc backticks it exactly as it backticks a field."""
        if isinstance(node, dict):
            for k, v in node.items():
                out.add(k)
                tokens(v, out)
        elif isinstance(node, list):
            for v in node:
                tokens(v, out)
        elif isinstance(node, str):
            out.add(node)
        return out

    real = set()
    for doc in shipped:
        tokens(doc, real)

    # ANY backticked lowercase token, not only multi-word snake_case. The
    # first version of this check required an underscore -- so it would not
    # have caught `weights`, the very rename that prompted it. Verified by
    # reintroducing `weights` and watching it stay green.
    prose = set(re.findall(r"`([a-z][a-z0-9_]{2,})`", DOC.read_text()))
    # ...and the keys inside the doc's own JSON snippets, which are the most
    # authoritative part of it and where a stale key would be worst. These are
    # not backticked, so the prose pattern above misses them entirely.
    for block in _snippets():
        prose |= set(re.findall(r'"([a-z][a-z0-9_]{2,})":', block))
    not_fields = {
        # --- Python names the doc backticks, not document fields ---
        "add_evidence", "as_table", "set_cpd", "set_prior", "by_name", "by_id",
        "node_ref", "edge_ref", "from_json", "to_json", "is_observed",
        "likelihood_ratio", "all_false_probability", "clear_cpd", "at_least",
        "at_most", "remove_edge", "remove_variable", "joint_size",
        "max_joint_states",
        # --- ordinary prose that happens to be backticked ---
        "any", "true", "false", "null", "nan", "inf", "int", "str", "float",
        "bool", "root", "schema", "serialization", "xor",
        # "a prior IS the zero-parent CPD" -- pointedly not a field, and that
        # absence is the design decision rather than an oversight
        "prior",
        # --- retired names, mentioned on purpose in the versioning note so a
        # reader can recognise a document written against the old spelling ---
        "likelihood_ratios", "lr_when_gated", "definition", "all",
        # --- REAL fields that are absent from both documents, for reasons the
        # format states. Each is disclosed in the doc and tested elsewhere. ---
        # of `noisy_and` / `noisy_or`, which "Specified but NOT EMITTED" says
        # appear in neither example
        "inputs", "activation",
        # omitted when it takes its default: `leak` when 0.0, `when` when the
        # binary `[true]`. Neither example needs either.
        "leak", "when",
        # omitted when empty, which both examples are. Listed under "Specified
        # but NOT EMITTED" for the same reason `noisy_or` is: the field is real
        # and neither shipped document exercises it. Its round trip is covered
        # in test_serialize.py, including a negative control that breaks the
        # emitter and requires the failure.
        "metadata",
        # a CONSUMER's key inside that opaque container, deliberately not a
        # field of this format. If it ever becomes one, this line is wrong.
        "implicit_prior",
        # real, validated, round-tripping, and honoured by nothing: the engine
        # it configures is not written. Under "Specified but NOT EMITTED" for
        # the same reason as `metadata`, and neither example has a considered
        # engine configuration to state. Delete these three when the engine
        # lands and the examples carry one.
        "engine_config", "max_log_odds", "exact", "engine",
        "max_factor_entries", "max_clique_entries", "max_joint_states",
        "junction_tree", "enumeration", "elimination", "auto",
        # --- proposed future tags, named in the doc as hypotheticals ---
        "noisy_or", "noisy_and", "multi_gated_evidence", "correlated_evidence",
        "independent_evidence", "graph_schema", "causal_graph",
        "very_hot",
        # Specified and tested, and absent from every shipped document: both are
        # all-binary, so every node OMITS `states`, and neither records an
        # observation in the file. `tests/round_trip_fixture.py` has both, and the
        # format document's opening section says which features the shipped
        # documents do not demonstrate.
        "observed", "states",
        # --- counted operators no shipped document uses. `exactly` IS used, by
        # twelve-angry-men ("exactly one person stabbed him"). These two are
        # specified and tested against the library and simply not exercised by an
        # artifact.
        "at_least", "at_most",
    }
    for token in sorted(prose - not_fields):
        assert token in real, (
            f"the format document backticks `{token}` as if it were a document "
            f"field, but no shipped document has that key. Either it is stale "
            f"(a rename left it behind) or it belongs in this test's not_fields "
            f"list. Fields actually present: {sorted(real)}"
        )


def test_the_label_and_the_edges_agree_in_EVERY_document(shipped):
    """The two encodings of one fact, cross-checked on both artifacts.

    Deliberately NOT a three-way check against `type: "logical"`. That tag
    says the CPD is a predicate on a count, which is a different claim from the
    node being definitional, and the two are independent in both directions: a
    causal node may carry a `definition` CPD, and a definitional node may carry
    a `table`. Asserting all three agree would encode a false invariant and fail
    on legal documents. Both happen to coincide on what we ship, which is
    exactly why it would pass here and mislead later.
    """
    for doc in shipped:
        edges = {e["target"] for e in doc["edges"] if e["kind"] == "constitutive"}
        label = {v["id"] for v in doc["variables"] if v.get("definitional")}
        assert label == edges, f"{sorted(label)} labelled, {sorted(edges)} by edges"
        assert edges, "expected a definitional node in each shipped document"


# ---------------------------------------------------------------------------
# Numbers in prose. The module docstring used to disclaim these entirely, and
# this is the failure that changed that: both README and the format document
# said a leak of `1e-6` "is 0.98 at p = 0.5", where the formula printed two
# lines above the sentence gives 0.999998. The leak that WOULD give 0.98 at
# p = 0.5 is 0.0103, four orders of magnitude away, so the sentence argued
# against its own point: it was there to show that 1e-6 can be dangerous, and
# 0.98 is the reading that makes it look safe.
#
# Only figures written in the `N` at `p = X` shape are checked. A quoted
# posterior elsewhere in either file is still unchecked prose.

README = ROOT / "README.md"

_LEAK_FIGURE = re.compile(r"`([0-9.]+)` at\s+`p = ([0-9.]+)`")


def _p_a_given_c(p, leak):
    """The documents' own formula: (p2 + p(1-p)L) / (p2 + (1-p2)L).

    A definitional node C with two constituents each at probability `p`, given a
    leak `L`, and the question is what observing C says about one constituent.
    """
    return (p * p + p * (1 - p) * leak) / (p * p + (1 - p * p) * leak)


@pytest.mark.parametrize("path", [DOC, README], ids=lambda p: p.name)
def test_the_leak_figures_quoted_in_prose_are_what_the_formula_gives(path):
    text = " ".join(path.read_text().split())      # unwrap, so line breaks
    quoted = _LEAK_FIGURE.findall(text)            # inside the sentence are fine
    assert quoted, f"no leak figures found in {path.name}; did the sentence move?"
    for figure, p in quoted:
        want = _p_a_given_c(float(p), 1e-6)
        # Compared at the precision the prose chose, so rounding to `0.50` is
        # fine and `0.98` is not.
        places = len(figure.split(".")[1])
        assert round(want, places) == float(figure), (
            f"{path.name} says a leak of 1e-6 gives {figure} at p = {p}, but the "
            f"formula in that same section gives {want!r}. Either the prose is "
            f"stale or the formula is."
        )


# -- the cheat sheet, which is the onboarding page ---------------------------
#
# It came in as draft content written beside the paper, and its whole purpose is
# to be the thing Gabe and Dina are pointed at instead of a file somebody sent
# them. A page nobody owns goes stale, so the suite owns this one: EIGHT claims
# in the draft were wrong when checked against the library, and every one of them
# was the kind a reader would have believed.
#
#   "four engines, selected automatically"   there are three, and enumeration is
#                                            never selected for you
#   "edges come in three kinds"              two. Gating is a CPD field, and the
#                                            gate source still needs its own edge
#   "the hypothesis is never definitional"   the canonical example's hypothesis IS
#   "needs at least two constituents"        allowed, so not a guard
#   "never independent evidence"             allowed, so not a guard
#   composite baseline is "the credence"     it is in BITS. 0.7 bits is 0.618976
#   "revealed nodes keep their real CPDs"    only if ALL their parents are revealed
#   rain.evidence["the forecast"]            an Evidence node is not subscriptable
#   g.to_text()                              does not exist. pf.to_text(g) does

CHEAT_SHEET = ROOT / "docs" / "cheat-sheet.md"


#: Public pages whose python blocks are executed. The cheat sheet was the only
#: one for a while, and that was an accident of which page I wrote first: renaming
#: a module broke four import lines on the generation page and nothing failed,
#: because nothing ran them. Any public page with a python block belongs here.
RUNNABLE_PAGES = ["docs/cheat-sheet.md", "docs/generating-graphs.md",
                  "docs/api/index.md", "docs/api/graphs.md",
                  "docs/api/inference.md", "docs/api/serialization.md",
                  "docs/api/reveal.md"]


@pytest.mark.parametrize("rel", RUNNABLE_PAGES)
def test_a_public_pages_code_actually_runs(rel):
    """Executed rather than eyeballed. Running the cheat sheet is what found two
    API errors in it that were not visible by reading, and a module rename is the
    case that makes this general: every import line on a page goes stale at once
    and the page still looks fine.
    """
    page = ROOT / rel
    blocks = re.findall(r"^```python\n(.*?)^```", page.read_text(), re.S | re.M)
    assert blocks, f"{rel} has no python blocks, so this test is vacuous"
    namespace = {"json": __import__("json")}
    for i, block in enumerate(blocks):
        try:
            exec(compile(block, f"<{rel} block {i}>", "exec"), namespace)
        except Exception as e:
            raise AssertionError(
                f"{rel} block {i} raised {type(e).__name__}: {e}\n\n{block}"
            ) from None


def test_the_cheat_sheet_quotes_numbers_the_library_gives():
    """Every number in its prose is measured, so each one is a claim that can rot.

    The ones a reader would act on: the posterior before and after an
    observation. The composite baseline moved to the reveal page along with the
    rest of the reveal game, and it is checked there.
    """
    import probability_flow as pf

    text = CHEAT_SHEET.read_text()

    g = pf.CausalGraph("example")
    rain = g.add_variable("It rained last night")
    wet = g.add_variable("The sidewalk is wet")
    rain.set_prior(0.3)
    g.add_edge(rain, wet)
    wet.set_cpd(pf.IndependentEvidence(baseline=0.05, weights={rain: 3.0}))
    forecast = rain.add_evidence("the forecast", p_if=0.8, p_if_not=0.3)
    for quoted in (f"{float(wet.posterior()):.6f}",
                   f"{float(wet.posterior({forecast: True})):.6f}"):
        assert quoted in text, f"the cheat sheet does not quote {quoted}"


def test_the_reveal_page_quotes_the_composite_baseline_the_library_gives():
    """The pairing the draft got wrong: a number in BITS printed next to the same
    quantity as a probability. Both are measured here, so writing one of them by
    hand fails rather than reading plausibly.

    It lives on the reveal page rather than the cheat sheet because the reveal
    game is an application built on the library, not part of the formalism.
    """
    import probability_flow as pf
    from probability_flow import reveal

    text = (ROOT / "docs" / "api" / "reveal.md").read_text()
    h = pf.CausalGraph("bits")
    p, q = h.add_variable("P"), h.add_variable("Q")
    p.set_prior(0.5)
    q.set_prior(0.5)
    c = h.add_variable("C")
    p.causes(c)
    q.causes(c)
    c.set_cpd(pf.IndependentEvidence(reveal.sigmoid2(-1.0), {p: 2.0, q: 1.4}))
    bits = reveal.composite_baseline(c)
    assert f"{bits:.1f}" in text                      # 0.7, in bits
    assert f"{reveal.sigmoid2(bits):.6f}" in text      # 0.618976, as a credence


#: Every markdown document a reader outside this project can see. Kept here and
#: in `tests/test_nothing_internal_ships.py` because the two tests ask different
#: questions of the same list: that one does not leak, that this one reads right.
OUTWARD_PAGES = ["README.md", "CHANGELOG.md", "docs/index.md",
                 "docs/cheat-sheet.md", "docs/drawing.md",
                 "docs/generating-graphs.md", "docs/api/index.md",
                 "docs/api/graphs.md", "docs/api/inference.md",
                 "docs/api/serialization.md", "docs/api/reveal.md"]


@pytest.mark.parametrize("rel", OUTWARD_PAGES)
def test_a_public_page_keeps_the_house_style(rel):
    """Outward-facing, so Alex's policy applies: no em dashes, no prose
    semicolons.

    EVERY PUBLIC PAGE, not just the cheat sheet. It guarded one page for a
    while, which was an accident of which page I wrote first, and the first
    thing splitting the API reference into five did was put a semicolon on a
    page nothing was watching.
    """
    text = (ROOT / rel).read_text()
    assert "—" not in text, f"em dash in {rel}"
    prose, fenced = [], False
    for line in text.split("\n"):
        if line.startswith("```"):
            fenced = not fenced
            continue
        if not fenced:
            prose.append(line)
    offenders = [line for line in prose if ";" in line]
    assert not offenders, f"semicolon in {rel}:\n  " + "\n  ".join(offenders)


# -- the renderer's page is held complete by the code -----------------------

DRAWING = ROOT / "docs" / "drawing.md"


def test_every_render_keyword_appears_on_the_drawing_page():
    """The framework's teeth. A keyword cannot be added without documenting it.

    `Style` has 35 fields and every one is a keyword to `render`, so the page is
    the only place a reader can find out what they do. Holding it to the dataclass
    means the page cannot quietly fall behind the renderer, which is the failure
    this project has found in five separate sweeps.

    It checks PRESENCE, not prose. Whether the explanation is any good is a
    judgement nobody can automate, and it belongs to whoever made the choices.
    """
    import dataclasses

    from probability_flow import viz

    text = DRAWING.read_text()
    missing = [f.name for f in dataclasses.fields(viz.Style)
               if f"`{f.name}`" not in text]
    assert not missing, (
        f"these `render` keywords are undocumented on docs/drawing.md: {missing}. "
        "Every field of viz.Style is a keyword a reader can pass, so each one "
        "needs a row saying what it selects."
    )


def test_the_drawing_page_quotes_the_REAL_defaults():
    """A documented default that has drifted is worse than an absent one: a reader
    acts on it and gets a different drawing with nothing to explain why."""
    import dataclasses

    from probability_flow import viz

    text = DRAWING.read_text()
    wrong = []
    for f in dataclasses.fields(viz.Style):
        if isinstance(f.default, dataclasses.Field):
            continue                        # a factory default has no literal
        shown = f"`{f.default!r}`" if not isinstance(f.default, str) \
            else f'`"{f.default}"`'
        if f"`{f.name}`" in text and shown not in text:
            wrong.append(f"{f.name} is {f.default!r}")
    assert not wrong, (
        "docs/drawing.md names these keywords and does not quote their actual "
        f"default: {wrong}"
    )


def test_every_keyword_the_drawing_page_PRINTS_is_one_render_ACCEPTS():
    """The third property, and the one the first two could not see.

    The page's premise is that everything in its tables is a keyword to
    `render`. Presence is held by one test and the default's accuracy by
    another, and NEITHER can tell that the NAME does not work. On the first pass
    seventeen of thirty-five rows named something a reader could not pass:
    eleven `Style` fields were not reachable as keywords at all, and six more
    answered only to a different public spelling than the field name the table
    printed.

    So this one copies what a reader would copy. It reads the keyword out of each
    table row and passes it, which is the only way to check a name rather than a
    string.
    """
    import dataclasses

    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from probability_flow import CausalGraph, render, viz

    printed = re.findall(r"^\|\s*`(\w+)`\s*\|", DRAWING.read_text(), re.M)
    assert len(printed) > 30, (
        f"only {len(printed)} keyword rows found, so the parse is wrong rather "
        "than the page being short")

    defaults = {f.name: (f.default if not isinstance(f.default, dataclasses.Field)
                         else None)
                for f in dataclasses.fields(viz.Style)}

    g = CausalGraph("two")
    a, b = g.add_variable("A"), g.add_variable("B")
    a.set_prior(0.3)
    a.causes(b, p_if=0.9, p_if_not=0.1)

    refused = []
    try:
        for name in sorted(set(printed)):
            if name not in defaults:
                refused.append(f"{name}: the page names it and Style has no such field")
                continue
            try:
                render(g, **{name: defaults[name]})
            except TypeError as e:
                refused.append(f"{name}: {e}")
            except Exception:
                pass            # a value error is this test's business, not a name
            finally:
                plt.close("all")
    finally:
        plt.close("all")

    assert not refused, (
        "docs/drawing.md prints keywords `render` will not take, so a reader who "
        "copies a row gets a TypeError:\n  " + "\n  ".join(refused)
    )


# -- the API reference is held complete and accurate by the code -------------

#: THE API REFERENCE IS SEVERAL PAGES, and these guards read all of them as one
#: document. It was a single page until Alex asked for it broken out by part,
#: and the risk the split introduces is precisely that a name moves to a page
#: nothing checks. Joining them means a name counts wherever it landed, and
#: dropping a page from this list is the only way to stop watching one.
API_PAGES = ["docs/api/index.md", "docs/api/graphs.md",
             "docs/api/inference.md", "docs/api/serialization.md",
             "docs/api/reveal.md", "docs/drawing.md",
             "docs/generating-graphs.md"]


#: The subset that quotes SIGNATURES, verbatim from `inspect`. `drawing.md` and
#: `generating-graphs.md` are not in it: they document keywords and knobs, and
#: their prose contains illustrative calls like `render(g)` that are not
#: signatures at all. Checking those as signatures fails the page for writing a
#: readable example. Both have completeness guards of their own.
SIGNATURE_PAGES = ["docs/api/index.md", "docs/api/graphs.md",
                   "docs/api/inference.md", "docs/api/serialization.md",
                   "docs/api/reveal.md"]


def _api_text(pages=None):
    return "\n".join((ROOT / rel).read_text() for rel in (pages or API_PAGES))


def test_every_PUBLIC_NAME_appears_on_the_api_page():
    """`__all__` is the promise, so the page has to cover all of it.

    Curated means grouped by what a reader is doing and honest about which names
    you receive rather than call. It does not mean a name can be left out: an
    exported name a reader cannot find documented is a name they have to read the
    source for.
    """
    import probability_flow
    from probability_flow import reveal

    text = _api_text()
    missing = [n for n in probability_flow.__all__ if f"`{n}`" not in text
               and f"`pf.{n}`" not in text and f"pf.{n}(" not in text]
    missing += [f"reveal.{n}" for n in reveal.__all__
                if f"reveal.{n}" not in text and f"`{n}`" not in text]
    assert not missing, (
        f"these public names are undocumented anywhere in {API_PAGES}: "
        f"{missing}. "
        "Every name in `__all__` is something a reader can import, so each one "
        "needs to appear, even if only in the list of things you receive rather "
        "than construct."
    )


def test_every_SIGNATURE_quoted_on_the_api_page_is_the_real_one():
    """A documented signature that has drifted is worse than an absent one: a
    reader writes the call, it raises TypeError, and the page is where they got
    it. Parsed out of the page and compared against `inspect`.
    """
    import inspect

    import probability_flow as pf
    from probability_flow import logical, noisy, reveal
    from probability_flow.variable import Variable

    owners = {
        "": pf, "pf.": pf, "logical.": logical, "noisy.": noisy,
        "reveal.": reveal, "graph.": pf.CausalGraph, "variable.": Variable,
        "cause.": Variable, "part.": Variable,
    }
    quoted = re.findall(r"`((?:pf\.|logical\.|noisy\.|reveal\.|graph\.|variable\.|"
                        r"cause\.|part\.)?\w+)\(([^`]*)\)`", _api_text(SIGNATURE_PAGES))
    assert len(quoted) > 20, f"only {len(quoted)} signatures parsed, so the parse is wrong"

    wrong = []
    for full, args in quoted:
        prefix, _, name = full.rpartition(".")
        prefix = prefix + "." if prefix else ""
        owner = owners.get(prefix)
        if owner is None or not hasattr(owner, name):
            continue                      # not a call this test can resolve
        try:
            real = inspect.signature(getattr(owner, name))
        except (TypeError, ValueError):
            continue
        real_params = [p for p in real.parameters if p != "self"]
        # SPLIT AT DEPTH ZERO. A default can itself contain a comma:
        # `states=(False, True)` is one parameter and naive splitting read it as
        # two, which failed the page for the parser's reason rather than the
        # page's.
        parts, depth, buf = [], 0, ""
        for ch in args:
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            if ch == "," and depth == 0:
                parts.append(buf)
                buf = ""
            else:
                buf += ch
        parts.append(buf)
        shown = [a.split("=")[0].strip().lstrip("*").strip() for a in parts
                 if a.strip() and a.strip() != "*"]
        shown = [s for s in shown if s and not s.startswith("...")]
        if shown and shown != real_params[:len(shown)]:
            wrong.append(f"{full}({args}) but the real parameters are "
                         f"{real_params}")
    assert not wrong, "the API reference quotes signatures that do not match:\n  " + \
        "\n  ".join(wrong)
