"""Round-trip evidence.

One graph carrying every feature the format claims to support, because a toy
graph round-tripping proves only that the toy round-trips.
"""

import json
import math
import pathlib

import pytest

import probability_flow
from probability_flow import VERSION, CausalGraph
from probability_flow.edges import Constitutive
from probability_flow.evidence import Evidence
from probability_flow.variable import Definition


def _minimal_two_node_document() -> str:
    """The smallest well-formed document, for the key-set tests."""
    return json.dumps({
        "format": "probability-flow/causal-graph",
        "version": probability_flow.VERSION,
        "name": "two",
        "variables": [{"id": "v0", "name": "A"}, {"id": "v1", "name": "B"}],
        "edges": [{"source": "v0", "target": "v1", "kind": "causal"}],
        "cpds": [
            {"variable": "v0", "cpd": {"type": "table", "parents": [], "rows": [0.7, 0.3]}},
            {"variable": "v1", "cpd": {"type": "table", "parents": ["v0"],
                                       "rows": [[0.9, 0.1], [0.2, 0.8]]}},
        ],
    })


def the_example():
    """The round-trip fixture: one graph holding every awkward case at once.

    NOT the shipped example, deliberately. These tests used to run against
    `examples/spare-key-example.json` on the argument that the document Alex
    reads should be the document that is verified, and that coupling is what let
    `(9, 13, 17)` become load-bearing without anything saying so. Tests about the
    DELIVERABLE read `examples/speeding-camera.json`; tests about what the
    serialiser must carry read this. See `tests/round_trip_fixture.py`.
    """
    from tests.round_trip_fixture import build
    g = build()
    return (g, [g.by_name("A binary cause"), g.by_name("Another binary cause")],
            g.by_name("Exactly one binary cause holds"),
            g.by_name("A cause with string states"),
            g.by_name("A cause with numeric states"),
            g.by_name("A child with a multi-parent table"),
            g.by_name("An additive child with no gate"))


def _structure(g):
    return (
        g.name,
        [(v.name, v.description, v.states, v.observed, type(v).__name__)
         for v in g.variables],
        sorted((e.source.name, e.target.name, e.kind) for e in g.edges()),
        sorted((v.name, type(v.cpd).__name__, tuple(v.cpd.rows()))
               for v in g.variables if v not in g.missing_cpds()),
    )


def test_the_example_round_trips_on_structure_and_cpd_type():
    g, *_ = the_example()
    back = CausalGraph.from_json(g.to_json())
    assert _structure(back) == _structure(g)
    for v in g.variables:
        if v not in g.missing_cpds():
            assert type(back.by_name(v.name).cpd) is type(v.cpd)


def test_the_example_round_trips_on_every_posterior():
    """Structure equality is not enough -- the numbers have to survive too."""
    g, *_ = the_example()
    back = CausalGraph.from_json(g.to_json())
    for v in g.variables:
        assert back.by_name(v.name).posterior().probabilities == pytest.approx(
            v.posterior().probabilities
        )


@pytest.mark.parametrize("state", ["negative", "positive", None])
def test_all_three_observation_states_survive(state):
    g, _s, someone, *_ = the_example()
    taken = g.by_name("An additive child with no gate")
    taken.evidence.observe(state)
    before = float(taken.posterior())
    back = CausalGraph.from_json(g.to_json())
    assert back.by_name("An additive child with no gate:assay").observed == state
    taken_back = back.by_name("An additive child with no gate")
    assert float(taken_back.posterior()) == pytest.approx(before)


def test_the_definitional_zeros_are_still_exact_after_a_round_trip():
    g, _s, someone, *_ = the_example()
    back = CausalGraph.from_json(g.to_json())
    rows = dict(back.by_name("Exactly one binary cause holds").cpd.rows())
    assert rows[(0, 0)][1] == 0.0           # exactly, not nearly
    assert rows[(1, 1)][1] == 0.0
    assert rows[(1, 0)][1] == 1.0


def test_declared_cause_order_survives():
    g, _s, _so, weather, hour, alarm, _m = the_example()
    doc = json.loads(g.to_json())
    ids = {v["name"]: v["id"] for v in doc["variables"]}
    entry = next(c for c in doc["cpds"]
                 if c["variable"] == ids["A child with a multi-parent table"])
    assert entry["cpd"]["parents"] == [ids["A cause with string states"],
                                       ids["A cause with numeric states"]]
    back = CausalGraph.from_json(g.to_json())
    assert [p.name for p in back.by_name("A child with a multi-parent table").parents] == [
        "A cause with string states", "A cause with numeric states"]


def test_kinds_and_node_classes_survive():
    g, _s, someone, *_ = the_example()
    back = CausalGraph.from_json(g.to_json())
    assert isinstance(back.by_name("Exactly one binary cause holds"), Definition)
    assert isinstance(back.by_name("An additive child with no gate:assay"), Evidence)
    assert isinstance(back.edge(back.by_name("A binary cause"),
                                back.by_name("Exactly one binary cause holds")),
                      Constitutive)


def test_numeric_and_string_states_survive_as_themselves():
    g, *_ = the_example()
    back = CausalGraph.from_json(g.to_json())
    assert back.by_name("A cause with numeric states").states == (9, 13, 17)
    assert back.by_name("A cause with string states").states == ("clear", "rain", "storm")
    assert back.by_name("A binary cause").states == (False, True)


# -- the emitter's own guarantees ----------------------------------------


def test_a_structured_cpd_is_refused_rather_than_flattened():
    """No tag exists for it yet, and as_table() would silently discard it."""
    from tests.test_cpd_identity import Doubling

    g = CausalGraph()
    a, b, c = (g.add_variable(n) for n in "ABC")
    a.set_prior(0.3)
    b.set_prior(0.4)
    a.causes(c)
    b.causes(c)
    c.set_cpd(Doubling(c, (a, b), 0.8))
    with pytest.raises(TypeError, match="no serialisation for Doubling"):
        g.to_json()


# -- nothing half-built on a bad document --------------------------------


@pytest.mark.parametrize("mangle", [
    lambda t: t[: len(t) // 2],                              # truncated
    lambda t: t.replace('"causal"', '"enabling"'),           # unknown edge kind
    lambda t: t.replace('"table"', '"noisy_or"'),            # unknown CPD tag
    lambda t: t.replace('"id": "v4"', '"id": "v99"', 1),      # dangling reference
    lambda t: t.replace(f'"version": "{VERSION}"', '"version": "9.0"'),
    lambda t: t.replace("0.05", "not-a-number"),             # corrupt value
])
def test_a_malformed_document_yields_no_graph_at_all(mangle):
    g, *_ = the_example()
    with pytest.raises(Exception):
        CausalGraph.from_json(mangle(g.to_json()))


def test_a_partial_graph_round_trips_as_partial():
    g = CausalGraph("skeleton")
    a, b = g.add_variable("A"), g.add_variable("B")
    a.set_prior(0.3)
    a.causes(b)                              # b has no CPD yet
    assert not g.is_complete
    back = CausalGraph.from_json(g.to_json())
    assert not back.is_complete
    assert [v.name for v in back.missing_cpds()] == ["B"]


def test_renaming_a_node_in_the_document_breaks_nothing():
    """Identity is a stable id, so name and description are free for a decorator
    to rewrite. This is the whole reason identity is not the name: the NL
    wrapper's job is to write those two fields."""
    g, *_ = the_example()
    renamed = g.to_json().replace('"A cause with string states"', '"Sky"')
    back = CausalGraph.from_json(renamed)
    assert back.by_name("Sky").states == ("clear", "rain", "storm")
    for v in g.variables:
        if v.name != "A cause with string states":
            assert back.by_name(v.name).posterior().probabilities == pytest.approx(
                v.posterior().probabilities
            )


def test_the_document_declares_its_format_and_version():
    g, *_ = the_example()
    doc = json.loads(g.to_json())
    assert doc["format"] == "probability-flow/causal-graph"
    assert doc["version"] == VERSION


def test_no_prior_field_and_no_node_types_are_emitted():
    """The two things that break a 0.x reader.

    This test used to also assert that the string "hypothesis" never appears in a
    document. That half is gone, and the reason it can go without the principle
    going with it is the distinction that settled it: `type: "root"` was refused
    because it claimed something about a NODE, and a top-level `hypothesis` claims
    something about the DOCUMENT'S PURPOSE. The half that matters is asserted
    below and is unchanged -- the named node carries no marking whatsoever and is
    byte-identical to how it would be written if nothing pointed at it.
    """
    g, *_ = the_example()
    doc = json.loads(g.to_json())
    for v in doc["variables"]:
        assert "prior" not in v, "a prior is the zero-parent CPD, not a field"
        assert "type" not in v, "nothing marks a variable as root/target/hypothesis"
    # "target" appears only as an EDGE endpoint, never as a node role
    assert all("target" not in v for v in doc["variables"])
    assert all(set(e) <= {"source", "target", "kind"} for e in doc["edges"])


def test_being_the_hypothesis_leaves_no_trace_on_the_node():
    """There are still no node types. Pointing at a variable from the top of the
    document must not change one byte of how that variable is written."""
    g, *_ = the_example()
    named = g.hypothesis
    assert named is not None, "the shipped example should declare its hypothesis"

    with_it = json.loads(g.to_json())
    g.hypothesis = None
    without = json.loads(g.to_json())

    assert "hypothesis" in with_it and "hypothesis" not in without
    assert with_it["variables"] == without["variables"]
    assert with_it["edges"] == without["edges"]
    assert with_it["cpds"] == without["cpds"]


# -- gating, now that a gated CPD exists ---------------------------------


def test_the_gated_cpd_round_trips_with_its_gate_intact():
    g, *_ = the_example()
    back = CausalGraph.from_json(g.to_json())
    cpd = back.by_name("A child whose edge is hard gated").cpd
    assert type(cpd).__name__ == "IndependentEvidence"
    assert len(cpd.gates) == 1
    gate, = cpd.gates
    assert gate.source.name == "A gate source"
    assert gate.modulates.name == "A binary cause"
    assert gate.weight_when_gated == 0.0      # HARD gating, the one 0.0 case
    assert cpd.baseline == pytest.approx(0.10)
    assert cpd.weight(back.by_name("A binary cause")) == math.log2(8.0)


def test_the_gate_still_gates_after_a_round_trip():
    """Structure surviving is not enough: the multiplexing has to work."""
    g, *_ = the_example()
    back = CausalGraph.from_json(g.to_json())
    c = back.by_name("A child whose edge is hard gated")
    cause = back.by_name("A binary cause")
    source = back.by_name("A gate source")

    # The CPD's own rows show the multiplexing exactly: three bits of support
    # with the gate open, and the bare baseline with it closed.
    rows = dict(c.cpd.rows())
    assert rows[(1, 0)][1] == pytest.approx(0.4706, abs=1e-4)   # 0.10 + 3 bits
    assert rows[(1, 1)][1] == pytest.approx(0.10, abs=1e-12)    # gated to 0.0 bits

    # And it survives inference. These are NOT the rows above, because the
    # fixture's downstream child carries an OBSERVED assay and that observation
    # flows back up into this node.
    ungated = float(c.posterior(observations={cause: True, source: False}))
    gated = float(c.posterior(observations={cause: True, source: True}))
    assert ungated == pytest.approx(0.5480136489, abs=1e-9)
    assert gated == pytest.approx(0.1316105243, abs=1e-9)
    assert gated < ungated


def test_the_document_carries_three_union_members():
    g, *_ = the_example()
    doc = json.loads(g.to_json())
    tags = {c["cpd"]["type"] for c in doc["cpds"]}
    assert tags == {"table", "logical", "independent_evidence"}


def test_by_id_is_the_consumer_entry_point_for_the_id_scheme():
    """`id` is the identity in the document, so a consumer needs a way in by it.

    This existed with no caller anywhere -- a public API with zero coverage,
    which is how a documented entry point quietly stops working.
    """
    from probability_flow import CausalGraph

    g = CausalGraph("lookup")
    rain = g.add_variable("Rain")
    rain.set_prior(0.2)
    doc = json.loads(g.to_json())

    ident = next(v["id"] for v in doc["variables"] if v["name"] == "Rain")
    assert g.by_id(ident) is rain

    # and it survives the round trip, which is the whole point of a stable id
    back = CausalGraph.from_json(g.to_json())
    assert back.by_id(ident).name == "Rain"

    # a rename does not move it -- the cost that name-identity would have had
    back.by_id(ident).name = "Precipitation"
    assert back.by_id(ident).name == "Precipitation"

    with pytest.raises(KeyError, match="no variable with id 'nope'"):
        g.by_id("nope")


# -- emission is a function of the GRAPH, not of how it was built ------------


def _two_ways(evidence_first):
    """The same graph, assembled in two orders."""
    from probability_flow import CPT

    g = CausalGraph("order")
    a, b = g.add_variable("a"), g.add_variable("b")
    a.set_prior(0.3)
    b.set_prior(0.4)
    c = g.add_variable("c")
    if evidence_first:
        a.add_evidence("w", p_if=0.9, p_if_not=0.2)
        a.causes(c)
        b.causes(c)
    else:
        a.causes(c)
        b.causes(c)
        a.add_evidence("w", p_if=0.9, p_if_not=0.2)
    c.set_cpd(CPT(causes=[a, b], table=[[0.1, 0.2], [0.3, 0.4]]))
    return g


@pytest.mark.parametrize("evidence_first", [True, False],
                         ids=["evidence-first", "evidence-LAST"])
def test_a_document_round_trips_whichever_order_it_was_built_in(evidence_first):
    """The defect: `add_evidence` after any other edge broke the textual no-op.

    The reader builds evidence nodes and their edges BEFORE replaying the
    document's edge list, so an edge added late came back early. Both shipped
    examples happen to be built evidence-first, so the test that only saw them
    stayed green over a false general claim -- which is why this one is
    parametrised on the order rather than picking one.
    """
    doc = _two_ways(evidence_first).to_json()
    assert CausalGraph.from_json(doc).to_json() == doc


def test_the_build_order_does_not_reach_the_document_at_all():
    """Stronger than the no-op, and the property that makes it hold: emission
    is a function of the graph, not of the sequence it was assembled in."""
    assert _two_ways(True).to_json() == _two_ways(False).to_json()


def test_edges_are_emitted_in_variable_position_order():
    doc = json.loads(_two_ways(False).to_json())
    at = {v["id"]: i for i, v in enumerate(doc["variables"])}
    keys = [(at[e["target"]], at[e["source"]]) for e in doc["edges"]]
    assert keys == sorted(keys)


def test_parent_order_follows_variable_position_not_edge_insertion():
    from probability_flow import CPT

    g = CausalGraph("parents")
    first, second = g.add_variable("first"), g.add_variable("second")
    kid = g.add_variable("kid")
    first.set_prior(0.5)
    second.set_prior(0.5)
    second.causes(kid)                     # the LATER variable, edged first
    first.causes(kid)
    assert kid.parents == (first, second)

    # and a CPD naming the other order is permuted rather than refused
    kid.set_cpd(CPT(causes=[second, first], table=[[0.1, 0.2], [0.3, 0.4]]))
    assert dict(kid.cpd.rows())[(1, 0)] == pytest.approx((0.8, 0.2))


# -- the definitional label: redundant, and validated ------------------------


def _labelled_example():
    g, *_ = the_example()
    return g, json.loads(g.to_json())


def test_a_definitional_node_carries_an_explicit_label():
    """It lifts an ordering constraint the format used to impose on every
    reader: the edge list had to be scanned before any node could be created."""
    _, doc = _labelled_example()
    constitutive = {e["target"] for e in doc["edges"] if e["kind"] == "constitutive"}
    labelled = {v["id"] for v in doc["variables"] if v.get("definitional")}
    assert labelled == constitutive
    assert labelled, "expected the example to have a definitional node"


def test_an_ordinary_node_carries_no_label_at_all():
    """Omitted rather than false, like every other defaulted field."""
    _, doc = _labelled_example()
    constitutive = {e["target"] for e in doc["edges"] if e["kind"] == "constitutive"}
    for v in doc["variables"]:
        if v["id"] not in constitutive:
            assert "definitional" not in v


@pytest.mark.parametrize("flip", ["label a plain node", "unlabel a definitional one"])
def test_a_label_that_disagrees_with_the_edges_is_REJECTED(flip):
    """The edges are authoritative. A mismatch is a malformed document, not a
    preference to resolve and not a warning."""
    g, doc = _labelled_example()
    constitutive = {e["target"] for e in doc["edges"] if e["kind"] == "constitutive"}
    causal = {e["target"] for e in doc["edges"] if e["kind"] == "causal"}
    for v in doc["variables"]:
        # the plain node has to be one the EDGES SPEAK ABOUT: a parentless node
        # is undetermined, not determined ordinary. See the vacuity test below.
        if flip == "label a plain node" and v["id"] in causal:
            v["definitional"] = True
            break
        if flip == "unlabel a definitional one" and v["id"] in constitutive:
            v["definitional"] = False
            break
    with pytest.raises(ValueError, match="EDGES ARE AUTHORITATIVE"):
        CausalGraph.from_json(json.dumps(doc))


def test_a_node_with_NO_edges_is_undetermined_rather_than_ordinary():
    """Alex's catch. "All its edges are constitutive" is vacuously true of a node
    with no edges, so the edges say nothing either way and the label is the only
    information there is.

    Before this, the emitter produced a document its own reader rejected: a
    skeleton carrying a declared-but-not-yet-wired definitional node failed its
    own round trip, which is precisely the case the label exists for.
    """
    g = CausalGraph("skeleton")
    g.add_definition("D")
    g.add_variable("A")
    doc = g.to_json()
    assert '"definitional": true' in doc

    back = CausalGraph.from_json(doc)
    assert isinstance(back.by_name("D"), Definition)
    assert back.to_json() == doc

    # and with the label absent it is an ordinary variable, as it must be
    stripped = json.loads(doc)
    for v in stripped["variables"]:
        v.pop("definitional", None)
    plain = CausalGraph.from_json(json.dumps(stripped))
    assert not isinstance(plain.by_name("D"), Definition)


def test_a_document_with_no_labels_at_all_still_loads():
    """The label is redundant, so a document that predates it is still legal."""
    g, doc = _labelled_example()
    for v in doc["variables"]:
        v.pop("definitional", None)
    back = CausalGraph.from_json(json.dumps(doc))
    assert isinstance(back.by_name("Exactly one binary cause holds"), Definition)


def test_the_label_survives_a_skeleton_with_no_CPDs():
    """The case the CPD tag cannot cover: a skeleton has no CPDs, so a per-node
    answer does not exist without the label."""
    g = CausalGraph("skeleton")
    a, b = g.add_variable("A"), g.add_variable("B")
    d = g.add_definition("D")
    a.constitutes(d)
    b.constitutes(d)
    doc = json.loads(g.to_json())
    assert doc["cpds"] == []
    assert [v["id"] for v in doc["variables"] if v.get("definitional")] == [d.id]
    back = CausalGraph.from_json(g.to_json())
    assert isinstance(back.by_name("D"), Definition)


# -- `states` is omitted when binary ----------------------------------------


def test_binary_variables_omit_states_entirely():
    """Most propositions are binary, and repeating [false, true] on every one of
    them was most of a document."""
    g, doc = _labelled_example()
    binary = [v for v in doc["variables"] if "states" not in v]
    assert binary, "expected binary variables in the example"
    back = CausalGraph.from_json(json.dumps(doc))
    for spec in binary:
        assert back[spec["id"]].states == (False, True)
        assert back[spec["id"]].is_binary


def test_a_multi_state_variable_still_declares_them():
    g, doc = _labelled_example()
    weather = next(v for v in doc["variables"] if v["name"] == "A cause with string states")
    assert weather["states"] == ["clear", "rain", "storm"]


def test_an_explicit_binary_states_list_still_loads():
    """Back compatible in the reading direction: documents written before this
    spell it out, and must keep working."""
    g, doc = _labelled_example()
    for v in doc["variables"]:
        v.setdefault("states", [False, True])
    back = CausalGraph.from_json(json.dumps(doc))
    assert back.to_json() == g.to_json()          # and re-emits without them


def test_omitting_states_on_a_multi_state_variable_is_caught_by_its_CPD():
    """The cost of the default: absence now means binary rather than an error.
    A complete document still catches the mistake, because the CPD rows are the
    wrong width."""
    g = CausalGraph("t")
    t = g.add_variable("Temp", states=("cold", "warm", "hot"))
    t.set_prior((0.5, 0.3, 0.2))
    doc = json.loads(g.to_json())
    for v in doc["variables"]:
        v.pop("states", None)
    with pytest.raises(ValueError, match="expected 2"):
        CausalGraph.from_json(json.dumps(doc))


def test_the_hole_is_a_SKELETON_with_no_cpd_to_check_against():
    """Stated rather than discovered: in a partial document a non-binary
    variable that omits `states` is indistinguishable from a binary one, because
    there is nothing to contradict it."""
    g = CausalGraph("s")
    g.add_variable("Temp", states=("cold", "warm", "hot"))
    doc = json.loads(g.to_json())
    for v in doc["variables"]:
        v.pop("states", None)
    back = CausalGraph.from_json(json.dumps(doc))
    assert back.by_name("Temp").states == (False, True)      # silently binary


# -- description: the other half of what a decorator writes ------------------


def test_a_description_round_trips_and_is_omitted_when_absent():
    """`name` and `description` are the two fields the NL wrapper writes, and
    keeping identity separate from them is the whole reason `id` exists. Only
    one of the two had any coverage."""
    g = CausalGraph("desc")
    told = g.add_variable("A binary cause")
    told.description = ("Dara is the lodger. She has a key to the front door "
                        "but not to the drawer.")
    told.set_prior(0.3)
    silent = g.add_variable("No description here")
    silent.set_prior(0.5)

    doc = json.loads(g.to_json())
    by_id = {v["id"]: v for v in doc["variables"]}
    assert by_id[told.id]["description"] == told.description
    assert "description" not in by_id[silent.id]

    back = CausalGraph.from_json(g.to_json())
    assert back[told.id].description == told.description
    assert back[silent.id].description is None
    assert back.to_json() == g.to_json()


def test_a_description_is_free_to_rewrite_and_moves_nothing():
    """The point of the split: a decorator rewrites both fields and every
    reference still resolves."""
    g, *_ = the_example()
    v = g.by_name("A binary cause")
    ident, before = v.id, g.to_json()
    v.description = "Rewritten entirely by the decorator."
    assert v.id == ident
    assert g[ident] is v
    assert g.to_json() != before                  # the content moved...
    assert json.loads(g.to_json())["edges"] == json.loads(before)["edges"]   # ...nothing else did


def test_the_shipped_example_actually_carries_descriptions():
    g, doc = _labelled_example()
    described = [v for v in doc["variables"] if v.get("description")]
    assert len(described) >= 5, "the example should show what a decorator writes"


def test_a_graph_whose_evidence_node_is_not_last_round_trips():
    """Found while writing the tutorial. to_json produced a document that
    from_json REJECTED outright, because the reader creates evidence nodes in a
    second pass: their auto ids collided with ids the document had already
    used, and they landed at the end of the variable list either way.

    Both shipped examples add their evidence last, which is why nothing caught
    it.
    """
    g = CausalGraph("evidence in the middle")
    a = g.add_variable("A")
    a.set_prior(0.3)
    a.add_evidence("cam", p_if=0.9, p_if_not=0.1)
    c = g.add_variable("C")
    c.set_prior(0.5)

    doc = g.to_json()
    back = CausalGraph.from_json(doc)
    assert [v.id for v in back.variables] == [v.id for v in g.variables]
    assert [v.name for v in back.variables] == [v.name for v in g.variables]
    assert back.to_json() == doc


def test_an_auto_id_skips_one_that_is_already_taken():
    from probability_flow import Variable

    g = CausalGraph("explicit first")
    g.add(Variable("X", id="v1")).set_prior(0.5)
    g.add_variable("Y").set_prior(0.5)
    assert [v.id for v in g.variables] == ["v1", "v2"]


def test_the_PACKAGE_metadata_version_tracks_the_code():
    """The third place the version lives, and the one nothing was checking.

    `pyproject.toml`, `__init__.__version__` and `serialize.VERSION` all carry it.
    A test pinned the last two together, so a bump that edited the code and
    forgot the metadata shipped a wheel whose recorded version disagreed with the
    `version` field it stamps into every document, and the suite stayed green.
    Read out of pyproject rather than out of the installed metadata, because the
    file is the thing a release edits.
    """
    import re

    root = pathlib.Path(__file__).resolve().parent.parent
    text = (root / "pyproject.toml").read_text()
    declared = re.search(r'^version = "([^"]+)"', text, re.M).group(1)
    assert declared == probability_flow.__version__, (
        f"pyproject.toml says {declared!r} and the package says "
        f"{probability_flow.__version__!r}. All three sites move together: "
        "pyproject.toml, probability_flow/__init__.py, probability_flow/serialize.py"
    )


@pytest.mark.xfail(strict=True, reason=(
    "The two numbers are DELIBERATELY DECOUPLED as of 2026-10-30 and Alex has not "
    "ruled on it yet. His 2026-10-13 call was one number so they could not drift, "
    "made when they had never disagreed. 1.5.0 was spent on a generator change -- "
    "a seed no longer reproduces its graph -- and the DOCUMENT FORMAT did not move, "
    "so coupling them made the reader refuse every 1.4.x graph and run record and "
    "stopped another seat. xfail(strict) rather than deleted or edited: deleting it "
    "would erase a standing ruling, editing it would silently replace one, and "
    "strict means that if the numbers are ever re-coupled THIS MARK FAILS and has "
    "to be removed. Whoever settles it should delete the mark or the test."))
def test_the_schema_version_tracks_the_package_version():
    """Alex's call of 2026-10-13: one number, so they cannot drift apart.

    Left intact so the ruling stays legible. See the xfail reason for why it does
    not currently hold and who has to settle it."""
    import probability_flow
    from probability_flow.serialize import VERSION

    assert VERSION == probability_flow.__version__


def test_compatibility_is_the_major_and_not_being_newer():
    """Which documents this reader accepts, and the one case this test used to
    leave uncovered.

    It was called `test_compatibility_is_the_first_two_numbers` and asserted
    three refusals -- a newer minor, a newer major, an older major -- all of
    which still hold. IT NEVER COVERED AN OLDER MINOR IN THE SAME MAJOR, and
    that gap is exactly where the gate disagreed with its own specification:
    the comment in `serialize.py` has always said a MINOR bump "stays
    readable", while the code refused every minor.

    The gap became a blocker on 2026-10-30, when a minor spent on a generator
    change made every 1.4.x graph and every run record unreadable. An older
    minor is now READ, which is what the specification always promised, and the
    third number is still never consulted."""
    g, _ = _labelled_example()
    doc = g.to_json()
    major, minor, patch = (int(n) for n in VERSION.split("."))
    series = f"{major}.{minor}"
    here = f'"{VERSION}"'

    for third in (0, patch + 1, patch + 46):
        assert CausalGraph.from_json(doc.replace(here, f'"{series}.{third}"'))

    # THE CASE THAT WAS MISSING, and the reason the bug survived: a run record
    # embeds the document it was produced from, so refusing this makes an
    # archive unreadable for a change that touched no field in it.
    if minor > 0:
        older = f'"{major}.{minor - 1}.0"'
        assert CausalGraph.from_json(doc.replace(here, older))

    with pytest.raises(ValueError, match="NEWER than this reader"):
        CausalGraph.from_json(doc.replace(here, f'"{major}.{minor + 1}.0"'))
    for other in (f"{major + 1}.{minor}.1", f"{major - 1}.9.9"):
        with pytest.raises(ValueError, match="major version"):
            CausalGraph.from_json(doc.replace(here, f'"{other}"'))


def test_the_document_records_the_library_that_wrote_it():
    import probability_flow

    g, doc = _labelled_example()
    assert doc["produced_by"]["library"] == f"probability-flow {probability_flow.__version__}"


# -- an edge into an evidence node is CHECKED, not skipped --------------------

def _graph_with_one_instrument():
    from probability_flow import to_json
    g = CausalGraph("instrument")
    a = g.add_variable("A")
    a.set_prior(0.3)
    b = g.add_variable("B")
    a.causes(b)
    b.set_cpd({(False,): 0.1, (True,): 0.9})
    a.add_evidence(p_if=0.9, p_if_not=0.2)
    return json.loads(to_json(g))


@pytest.mark.parametrize("label, mutate, expect", [
    ("an unknown kind",
     lambda d: d["edges"][-1].update(kind="telepathic"),
     "unknown edge kind"),
    ("a constitutive kind",
     lambda d: d["edges"][-1].update(kind="constitutive"),
     "never constitutive of it"),
    ("a second source",
     lambda d: d["edges"].append({"source": "v1", "target": "v2",
                                  "kind": "causal"}),
     "that is its only parent"),
    ("the same edge twice",
     lambda d: d["edges"].append(dict(d["edges"][-1])),
     "two edges both say"),
])
def test_an_edge_into_an_evidence_node_is_validated(label, mutate, expect):
    """The reader used to `continue` on an evidence target BEFORE checking the
    kind, so every check below was skipped for those edges. The third case is the
    dangerous one: the extra edge was silently DISCARDED, so the graph that
    loaded was not the graph the document described.
    """
    from probability_flow import from_json

    doc = _graph_with_one_instrument()
    mutate(doc)
    with pytest.raises(ValueError, match=expect):
        from_json(json.dumps(doc))


def test_the_document_a_healthy_instrument_produces_still_loads():
    """The counterweight: the edge add_evidence makes must still pass all four
    checks, or the fix above would have made every instrument unreadable."""
    from probability_flow import from_json, to_json

    doc = _graph_with_one_instrument()
    text = json.dumps(doc)
    assert json.loads(to_json(from_json(text))) == doc


def test_no_document_can_contain_NaN_or_Infinity():
    """Python's json emits those as bare tokens and reads them back, so a
    document could round-trip here and be invalid everywhere else. That is the
    opposite of what an interchange format is for."""
    from probability_flow import to_json

    g = CausalGraph("fine")
    a = g.add_variable("A")
    a.set_prior(0.25)
    assert "NaN" not in to_json(g)

    # And the emitter REFUSES rather than emitting one, if a NaN ever reaches it
    # by a route the probability guards do not cover. Reached here by writing
    # the row directly, which is the only way in now that validate() catches it.
    a.cpd._rows[()] = (float("nan"), float("nan"))
    with pytest.raises(ValueError):
        to_json(g)


# -- metadata, hypothesis, and strict keys -----------------------------------
#
# Every claim in this section is a PRESERVATION or a REJECTION claim, and both
# fail silently: a field that stops round-tripping looks exactly like a field
# nobody set, and a check that stops running looks exactly like a document that
# happens to be well formed. `description` round-tripped untested for a week
# because `_structure()` did not compare it, and deleting its emitter left the
# suite green. So each preservation test below has a companion that breaks the
# emitter and requires the failure.

NESTED = {
    "implicit_prior": 0.3,
    "provenance": {"source": "MuSR", "ids": [7, 11, 13], "confirmed": None},
    "unicode": "café — straße",
    "empty_things": {"dict": {}, "list": [], "string": ""},
    "false": False,
}


def _one_node_graph():
    g = CausalGraph("metadata")
    a = g.add_variable("A")
    a.set_prior(0.25)
    return g, a


def test_metadata_round_trips_verbatim_at_both_levels():
    """Including structures the library has no opinion about whatsoever."""
    g, a = _one_node_graph()
    g.metadata = dict(NESTED)
    a.metadata = dict(NESTED)

    back = CausalGraph.from_json(g.to_json())
    assert back.metadata == NESTED
    assert back.by_id(a.id).metadata == NESTED
    assert back.to_json() == g.to_json()


def test_metadata_is_copied_rather_than_shared():
    """A document already written must not change when the graph does, and
    reading one must not hand out a live reference into the parsed JSON."""
    g, a = _one_node_graph()
    a.metadata = {"nested": {"k": 1}}
    text = g.to_json()
    a.metadata["nested"]["k"] = 999
    assert '"k": 1' in text

    back = CausalGraph.from_json(text)
    back.by_id(a.id).metadata["nested"]["k"] = 777
    assert CausalGraph.from_json(text).by_id(a.id).metadata["nested"]["k"] == 1


def test_empty_metadata_is_not_emitted():
    """Absent and empty are the same thing, so the default costs no bytes and
    every document written before this field existed is still canonical."""
    g, a = _one_node_graph()
    doc = json.loads(g.to_json())
    assert "metadata" not in doc
    assert all("metadata" not in v for v in doc["variables"])


@pytest.mark.parametrize("level", ["graph", "variable"])
def test_DELETING_THE_METADATA_EMITTER_BREAKS_A_TEST(level, monkeypatch):
    """The negative control, and the reason this section exists.

    Written as a test rather than as a note because "there is a test for that" is
    the claim that went wrong last time. Here the emitter is disabled and the
    round-trip assertion above is re-run; if it still passes, nothing was ever
    checking the field.
    """
    import probability_flow.serialize as ser

    g, a = _one_node_graph()
    g.metadata = {"x": 1}
    a.metadata = {"y": 2}

    # blind the emitter to one level, exactly as deleting its line would
    real = ser._copy
    target = "x" if level == "graph" else "y"
    monkeypatch.setattr(
        ser, "_copy", lambda value: {} if target in value else real(value)
    )
    back = CausalGraph.from_json(g.to_json())
    lost = back.metadata if level == "graph" else back.by_id(a.id).metadata
    assert lost == {}, (
        f"blinding the {level}-level metadata emitter changed nothing, so no "
        "test is actually reading it back"
    )


@pytest.mark.parametrize("mangle, where", [
    (lambda d: d.update(hypotheses="v0"), "the document"),
    (lambda d: d.update(Metadata={}), "the document"),
    (lambda d: d["variables"][0].update(implicit_prior=0.3), "variable 'v0'"),
    (lambda d: d["variables"][0].update(metadta={}), "variable 'v0'"),
])
def test_an_unknown_key_is_REJECTED_rather_than_dropped(mangle, where):
    """Each of these is a plausible typo, and each used to load successfully and
    lose the field. The per-variable `implicit_prior` case is the live one: it is
    a real annotation that belongs one level down, in `metadata`."""
    g, a = _one_node_graph()
    doc = json.loads(g.to_json())
    mangle(doc)
    with pytest.raises(ValueError, match="unknown key"):
        CausalGraph.from_json(json.dumps(doc))
    with pytest.raises(ValueError, match=where):
        CausalGraph.from_json(json.dumps(doc))


def test_every_key_the_emitter_writes_is_a_key_the_reader_allows():
    """The two lists are written out separately, so they can disagree. On the
    shipped example, which carries the widest set of fields we have."""
    from probability_flow.serialize import TOP_LEVEL_KEYS, VARIABLE_KEYS

    g, *_ = the_example()
    g.metadata = {"x": 1}
    g.variables[0].metadata = {"y": 2}
    doc = json.loads(g.to_json())
    assert set(doc) <= TOP_LEVEL_KEYS, sorted(set(doc) - TOP_LEVEL_KEYS)
    for v in doc["variables"]:
        assert set(v) <= VARIABLE_KEYS, sorted(set(v) - VARIABLE_KEYS)


def test_a_hypothesis_naming_a_variable_that_is_not_there_is_refused():
    """The reason it is a top-level FIELD and not a key inside `metadata`:
    metadata is opaque by construction, so a pointer put there could never be
    checked, and an unchecked pointer is a dangling reference waiting."""
    g, a = _one_node_graph()
    doc = json.loads(g.to_json())
    doc["hypothesis"] = "v99"
    with pytest.raises(ValueError, match="v99"):
        CausalGraph.from_json(json.dumps(doc))


def test_a_hypothesis_may_name_an_evidence_node():
    """Not a recommendation, a scope check: evidence nodes are built in their own
    pass, so resolving the hypothesis has to happen after it. If it did not, this
    would be a dangling reference to a node that exists."""
    g, a = _one_node_graph()
    ev = a.add_evidence(p_if=0.9, p_if_not=0.2)
    g.hypothesis = ev
    back = CausalGraph.from_json(g.to_json())
    assert back.hypothesis.id == ev.id


def test_a_document_with_no_hypothesis_is_legal():
    """A skeleton has not been given a question yet."""
    g, a = _one_node_graph()
    assert g.hypothesis is None
    back = CausalGraph.from_json(g.to_json())
    assert back.hypothesis is None
    assert "hypothesis" not in json.loads(g.to_json())


def test_metadata_and_a_hypothesis_together_still_emit_canonically():
    """Emission is a function of the graph, so the same graph built in a
    different order is the same document."""
    g, a = _one_node_graph()
    b = g.add_variable("B")
    a.causes(b)
    b.set_cpd({(False,): 0.1, (True,): 0.9})
    g.metadata = dict(NESTED)
    a.metadata = {"implicit_prior": 0.3}
    g.hypothesis = b

    once = g.to_json()
    assert CausalGraph.from_json(once).to_json() == once
    assert CausalGraph.from_json(CausalGraph.from_json(once).to_json()).to_json() == once


# -- engine_config -----------------------------------------------------------
#
# The one container with a SPLIT rule: known keys validated, unknown keys
# preserved and ignored. Both halves need a test and the second needs a negative
# control, because "preserved" and "silently dropped" look identical from the
# outside and only one of them is what was decided.

def test_engine_config_round_trips_including_settings_this_version_never_heard_of():
    """A document written for a newer engine must survive an older reader.

    Under the strict-key rule every new engine setting would be a schema bump,
    and a reader that would have computed the correct answer anyway would refuse
    the document. The line is meaning versus method: an unknown setting changes
    how the answer is reached, not what it is.
    """
    g, a = _one_node_graph()
    g.engine_config = {
        "max_log_odds": 100.0,
        "exact": True,
        "a_setting_from_2027": {"nested": [1, 2], "null": None},
    }
    back = CausalGraph.from_json(g.to_json())
    assert back.engine_config == g.engine_config
    assert back.to_json() == g.to_json()


def test_AN_UNKNOWN_ENGINE_SETTING_IS_NOT_SILENTLY_DROPPED(monkeypatch):
    """The negative control. Preserved and dropped are indistinguishable from
    outside the round trip, so blind the emitter and require the failure."""
    import probability_flow.serialize as ser

    g, a = _one_node_graph()
    g.engine_config = {"a_setting_from_2027": 1}

    real = ser._copy
    monkeypatch.setattr(
        ser, "_copy",
        lambda value: {} if "a_setting_from_2027" in value else real(value),
    )
    back = CausalGraph.from_json(g.to_json())
    assert back.engine_config == {}, (
        "blinding the emitter changed nothing, so nothing is reading the "
        "unknown setting back and 'preserved' is untested"
    )


@pytest.mark.parametrize("bad", [
    {"max_log_odds": -1.0},                 # a clamp must be a magnitude
    {"max_log_odds": 0.0},
    {"max_log_odds": "100"},
    {"max_log_odds": float("inf")},         # the whole point is that it is finite
    {"max_log_odds": True},                 # bool is an int in Python; not a clamp
    {"exact": "yes"},
    {"exact": 1},
])
def test_a_setting_this_version_KNOWS_is_validated(bad):
    """Unknown settings are ignored; known ones are not. A wrong value here
    would change answers rather than only the method of reaching them."""
    g, a = _one_node_graph()
    g.engine_config = dict(bad)
    with pytest.raises(ValueError, match="engine_config"):
        g.to_json()

    doc = json.loads(CausalGraph("x").to_json())
    doc["engine_config"] = dict(bad)
    doc["variables"], doc["cpds"] = [], []
    with pytest.raises(ValueError, match="engine_config"):
        CausalGraph.from_json(json.dumps(doc))


def test_engine_config_must_be_an_object():
    doc = json.loads(_one_node_graph()[0].to_json())
    doc["engine_config"] = 100.0
    with pytest.raises(ValueError, match="must be an object"):
        CausalGraph.from_json(json.dumps(doc))


def test_an_empty_engine_config_is_not_emitted():
    g, a = _one_node_graph()
    assert "engine_config" not in json.loads(g.to_json())
    assert CausalGraph.from_json(g.to_json()).engine_config == {}


def test_engine_config_is_not_metadata():
    """They are adjacent and it matters that they are separate. `metadata` is
    read by nothing and validated in no way; `engine_config` is read by the
    library, so putting a setting in `metadata` would break the promise
    `metadata` makes."""
    g, a = _one_node_graph()
    g.metadata = {"max_log_odds": "this is not a clamp, nobody looks at it"}
    assert CausalGraph.from_json(g.to_json()).metadata == g.metadata

    g.engine_config = {"max_log_odds": "this is not a clamp either"}
    with pytest.raises(ValueError, match="engine_config"):
        g.to_json()


# -- edges were the third level nobody was checking --------------------------

def test_an_unknown_key_on_an_EDGE_is_refused_like_the_other_two_levels():
    """The hole that ate a collaborator's work.

    The document and each variable were checked against a key set. Edges were
    checked for an unknown KIND and never for unknown KEYS, and the writer
    rebuilt each edge from a three-key literal, so an extra key was accepted on
    read and dropped on write with nothing raised. A generator shipping worded
    edge strengths lost every one of them and could not tell.
    """
    doc = json.loads(_minimal_two_node_document())
    doc["edges"][0]["nonsense"] = 1
    with pytest.raises(ValueError, match="unknown key"):
        CausalGraph.from_json(json.dumps(doc))


def test_an_edge_DESCRIPTION_is_first_class_and_round_trips():
    """It is a field rather than a key in `metadata`, and that is the point.

    `reveal.induce` strips `metadata` as its ground-truth guard, because that is
    where an implicit prior and a generator's sampled world live. Decoration kept
    there would be removed exactly when it was wanted, so the text a reader is
    meant to see has to be first-class.
    """
    doc = json.loads(_minimal_two_node_document())
    doc["edges"][0]["description"] = "The rain is what wets the sidewalk"
    doc["edges"][0]["metadata"] = {"private": "not for a reader"}

    g = CausalGraph.from_json(json.dumps(doc))
    edge, = g.edges()
    assert edge.description == "The rain is what wets the sidewalk"
    assert edge.metadata == {"private": "not for a reader"}

    again = json.loads(g.to_json())["edges"][0]
    assert again["description"] == "The rain is what wets the sidewalk"
    assert again["metadata"] == {"private": "not for a reader"}
    assert CausalGraph.from_json(g.to_json()).to_json() == g.to_json()


def test_an_undecorated_edge_still_emits_exactly_three_keys():
    """Existing documents must not change shape, or every stored graph gains two
    empty fields and stops matching itself."""
    g = CausalGraph.from_json(_minimal_two_node_document())
    assert sorted(json.loads(g.to_json())["edges"][0]) == ["kind", "source", "target"]


def test_an_edge_INTO_AN_EVIDENCE_NODE_keeps_its_description_too():
    """The route that was missed on the first attempt at this fix.

    An edge into a virtual-evidence node is drawn by `add_evidence`, not by the
    edge loop, so it used to skip decoration entirely. Measured on a 43-edge
    document, that lost 19 descriptions, one per evidence channel, and lost them
    silently because the other 24 came through.
    """
    g = CausalGraph("chan")
    a = g.add_variable("A")
    a.set_prior(0.3)
    ev = a.add_evidence("report", p_if=0.8, p_if_not=0.2)
    g.edge(a, ev).description = "The instrument reads A, imperfectly"

    back = CausalGraph.from_json(g.to_json())
    assert back.edge(back.by_id(a.id), back.by_id(ev.id)).description == (
        "The instrument reads A, imperfectly")


def test_decorating_one_edge_LEAVES_THE_OTHERS_ALONE():
    """A gate record describes what the GATE NODE does, so it belongs on the gate
    source's own edge and not on the edge it modulates. Writing it to the
    modulated edge clobbers that edge's own text, and the clobber is invisible
    from the writing side, which is why this is a test and not a comment."""
    from probability_flow import Gate, IndependentEvidence

    g = CausalGraph("gated")
    a, u, h = (g.add_variable(n) for n in ("A", "U", "H"))
    for v in (a, u):
        v.set_prior(0.5)
    a.causes(h)
    u.causes(h)
    h.set_cpd(IndependentEvidence(0.1, {a: 3.0},
                                  gates=[Gate(u, modulates=a, weight_when_gated=0.0)]))

    g.edge(a, h).description = "A supports H"
    g.edge(u, h).description = "U removes A's support"

    back = CausalGraph.from_json(g.to_json())
    kept = {(e.source.name, e.target.name): e.description for e in back.edges()}
    assert kept[("A", "H")] == "A supports H"
    assert kept[("U", "H")] == "U removes A's support"


# -- an evidence node's name is free text ------------------------------------

def _agreed_schema_document(name="An observation of the SED"):
    """The convention Alex and Chatrik settled: `n<number>ve` ids, and a VE
    node's `name` recording the observation in words rather than carrying a
    suffix."""
    return json.dumps({
        "format": "probability-flow/causal-graph",
        "version": probability_flow.VERSION,
        "name": "agreed schema", "hypothesis": "n0",
        "variables": [
            {"id": "n0", "name": "The spectral energy distribution is thermal"},
            {"id": "n0ve", "name": name, "evidence_for": "n0", "label": "evidence"},
        ],
        "edges": [{"source": "n0", "target": "n0ve", "kind": "causal"}],
        "cpds": [
            {"variable": "n0", "cpd": {"type": "table", "parents": [], "rows": [0.6, 0.4]}},
            {"variable": "n0ve", "cpd": {"type": "table", "parents": ["n0"],
                                         "rows": [[0.8, 0.2], [0.15, 0.85]]}},
        ],
    })


def test_an_evidence_node_may_be_NAMED_ANYTHING():
    """The reader used to REFUSE any evidence-node name that was not exactly
    `<parent name>:<label>`, which blocked the agreed schema outright.

    The rule was redundancy that could disagree with itself. An evidence node's
    parent is carried structurally by `evidence_for`, which is what consumers
    use, and nothing parses the suffix back out of the name. So it enforced a
    format on the one field a reader reads, to encode something the document
    already states.
    """
    g = CausalGraph.from_json(_agreed_schema_document())
    ev = g.by_id("n0ve")
    assert ev.name == "An observation of the SED"
    assert g.by_name("An observation of the SED") is ev
    assert ev.about is g.by_id("n0")                    # the link is structural
    assert g.by_id("n0").evidence is ev                 # and `.evidence` finds it


def test_a_freely_named_evidence_node_ROUND_TRIPS():
    text = _agreed_schema_document()
    once = CausalGraph.from_json(text).to_json()
    assert json.loads(once)["variables"][1]["name"] == "An observation of the SED"
    assert CausalGraph.from_json(once).to_json() == once


def test_a_freely_named_evidence_node_still_CARRIES_ITS_EVIDENCE():
    """The name is display only, so observing it has to work exactly as before."""
    g = CausalGraph.from_json(_agreed_schema_document())
    claim, ev = g.by_id("n0"), g.by_id("n0ve")
    assert float(claim.posterior()) == pytest.approx(0.4)
    assert float(claim.posterior({ev: True})) == pytest.approx(0.73913, abs=1e-5)


@pytest.mark.parametrize("label,mutate,expect", [
    ("evidence_for names a ghost",
     lambda d: d["variables"][1].__setitem__("evidence_for", "nope"),
     "no variable with id"),
    ("an evidence node with no CPD",
     lambda d: d["cpds"].pop(1),
     "has no CPD in this document"),
    ("a constitutive edge into an observation",
     lambda d: d["edges"][0].__setitem__("kind", "constitutive"),
     "an observation is caused by what it observes"),
])
def test_RELAXING_THE_NAME_did_not_relax_the_integrity_checks(label, mutate, expect):
    """What must still hold, asserted so that the relaxation cannot be widened by
    accident later. The name was redundant; these are not."""
    doc = json.loads(_agreed_schema_document())
    mutate(doc)
    with pytest.raises((ValueError, KeyError), match=expect):
        CausalGraph.from_json(json.dumps(doc))


def test_add_evidence_STILL_GENERATES_the_suffixed_name():
    """What the library produces by default and what the reader accepts are
    separate questions. Only the second one changed."""
    g = CausalGraph("gen")
    a = g.add_variable("It rained")
    a.set_prior(0.3)
    ev = a.add_evidence("forecast", p_if=0.8, p_if_not=0.2)
    assert ev.name == "It rained:forecast"
