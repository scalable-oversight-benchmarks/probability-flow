"""Gating: a gate is a multiplexer on ONE EDGE.

Split out when the one-gate-per-node rule was relaxed to one-gate-per-edge.
"""

import math
from math import log2

import pytest

import probability_flow
from probability_flow import CausalGraph, Gate, IndependentEvidence
from probability_flow.cpd import Table

# -- the relaxation: one gate per EDGE, not per node -------------------------


def _two_undercutters(w1=0.0, w2=0.0):
    from probability_flow import Gate, IndependentEvidence

    g = CausalGraph("two undercutters")
    a, b = g.add_variable("A"), g.add_variable("B")
    u1, u2 = g.add_variable("U1"), g.add_variable("U2")
    for v in (a, b, u1, u2):
        v.set_prior(0.5)
    h = g.add_variable("H")
    for v in (a, b, u1, u2):
        v.causes(h)
    h.set_cpd(IndependentEvidence(baseline=0.05,
        weights={a: log2(8.0), b: log2(6.0)},
        gates=[Gate(u1, modulates=a, weight_when_gated=w1),
               Gate(u2, modulates=b, weight_when_gated=w2)]))
    return g, (a, b, u1, u2), h


def test_two_undercutters_on_one_conclusion_need_no_interposed_node():
    """This shape used to require A -> A' -> H. It is written directly now."""
    g, (a, b, u1, u2), h = _two_undercutters()
    on = {a: True, b: True}
    neither = float(h.posterior({**on, u1: False, u2: False}))
    just_u1 = float(h.posterior({**on, u1: True, u2: False}))
    just_u2 = float(h.posterior({**on, u1: False, u2: True}))
    both = float(h.posterior({**on, u1: True, u2: True}))

    assert neither > just_u1 > both                 # U1 removes A's support
    assert neither > just_u2 > both                 # U2 removes B's
    assert just_u1 != just_u2                       # and they are different edges
    assert both == pytest.approx(0.05)              # both removed -> the baseline


def test_each_gate_only_touches_its_own_edge():
    g, (a, b, u1, u2), h = _two_undercutters()
    # with A absent, U1 has nothing to gate and must change nothing
    without_a = {a: False, b: True}
    assert (float(h.posterior({**without_a, u1: False, u2: False}))
            == float(h.posterior({**without_a, u1: True, u2: False})))


def test_two_gates_on_the_SAME_edge_are_refused():
    from probability_flow import Gate, IndependentEvidence

    g = CausalGraph("same edge")
    a, u1, u2 = (g.add_variable(n) for n in ("A", "U1", "U2"))
    for v in (a, u1, u2):
        v.set_prior(0.5)
    h = g.add_variable("H")
    for v in (a, u1, u2):
        v.causes(h)
    with pytest.raises(ValueError, match="One gate per EDGE"):
        IndependentEvidence(baseline=0.05, weights={a: log2(8.0)},
                            gates=[Gate(u1, modulates=a), Gate(u2, modulates=a)])


def test_one_source_may_gate_two_different_edges():
    from probability_flow import Gate, IndependentEvidence

    g = CausalGraph("shared source")
    a, b, u = (g.add_variable(n) for n in ("A", "B", "U"))
    for v in (a, b, u):
        v.set_prior(0.5)
    h = g.add_variable("H")
    for v in (a, b, u):
        v.causes(h)
    h.set_cpd(IndependentEvidence(baseline=0.05, weights={a: log2(8.0), b: log2(6.0)},
        gates=[Gate(u, modulates=a), Gate(u, modulates=b)]))
    on = {a: True, b: True}
    assert float(h.posterior({**on, u: True})) == pytest.approx(0.05)
    assert float(h.posterior({**on, u: False})) > 0.05


def test_a_gate_can_strengthen_and_can_reverse_an_edge():
    """`weight_when_gated` REPLACES the edge's weight, so gating generalises
    undercutting: a gate can strengthen an edge and can reverse it.

    In bits the three cases read off the sign directly, which they did not when
    this was a ratio: 0.0 neutralises, a larger magnitude strengthens, and the
    opposite sign reverses. The numbers below are the same arithmetic as before
    the unit changed -- log2 of 1.0, 30.0 and 0.1 -- so the posteriors are
    unchanged and this test still pins the figures it always did.
    """
    from probability_flow import Gate, IndependentEvidence

    def with_gate(gated_weight):
        g = CausalGraph("strengthen")
        a, u = g.add_variable("A"), g.add_variable("U")
        a.set_prior(0.5)
        u.set_prior(0.5)
        h = g.add_variable("H")
        a.causes(h)
        u.causes(h)
        h.set_cpd(IndependentEvidence(baseline=0.2, weights={a: log2(3.0)},
            gates=[Gate(u, modulates=a, weight_when_gated=gated_weight)]))
        return (float(h.posterior({a: True, u: False})),
                float(h.posterior({a: True, u: True})))

    ungated, _ = with_gate(0.0)
    assert ungated == pytest.approx(0.4286, abs=1e-4)
    assert with_gate(0.0)[1] == pytest.approx(0.2)          # neutralised, w' = 0
    stronger = math.log2(30.0)
    assert with_gate(stronger)[1] == pytest.approx(0.8824, abs=1e-4)  # STRENGTHENED
    assert with_gate(stronger)[1] > ungated
    reversed_ = math.log2(0.1)                              # NEGATIVE bits
    assert reversed_ < 0.0
    assert with_gate(reversed_)[1] == pytest.approx(0.0244, abs=1e-4)  # REVERSED
    assert with_gate(reversed_)[1] < 0.2                    # below the baseline


def test_several_gates_round_trip():
    from probability_flow import from_json, to_json

    g, _, _ = _two_undercutters(w1=0.0, w2=math.log2(12.0))
    doc = to_json(g)
    assert '"gates"' in doc
    assert to_json(from_json(doc)) == doc
    back = from_json(doc)
    cpd = back.by_name("H").cpd
    assert len(cpd.gates) == 2
    assert sorted(g.weight_when_gated for g in cpd.gates) == [
        0.0, math.log2(12.0)]


def test_a_strong_node_does_not_become_absorbing():
    """`1 - sigmoid(x)` subtracts a number near 1 from 1, so past about 37 nats
    the false branch became exactly 0.0 and nothing could move it again. Five
    parents at LR 1e4 is 46 nats, which is not an exotic graph.
    """
    from probability_flow import IndependentEvidence

    g = CausalGraph("strong")
    parents = [g.add_variable(f"r{i}") for i in range(5)]
    for v in parents:
        v.set_prior(0.5)
    h = g.add_variable("H")
    for v in parents:
        v.causes(h)
    h.set_cpd(IndependentEvidence(baseline=0.5,
                                  weights={v: log2(1e4) for v in parents}))

    false_branch, _ = dict(h.cpd.as_table().rows())[(1, 1, 1, 1, 1)]
    assert false_branch > 0.0
    assert false_branch == pytest.approx(1e-20, rel=1e-9)

    # and the node is still reachable by evidence against it
    doubter = h.add_evidence("doubter", p_if=1e-30, p_if_not=1.0)
    obs = {v: True for v in parents}
    obs[doubter] = True
    assert 0.0 < float(h.posterior(obs)) < 1.0


def test_the_usable_range_is_float64_wide():
    """Roughly 740 nats rather than 37.

    Written in nats because the limit is a float64 fact, and converted to the
    weight's own unit at the call. 700 nats is about 1010 bits; stating the bits
    directly would hide which quantity the 740 belongs to.
    """
    from probability_flow import IndependentEvidence

    g = CausalGraph("wide")
    a = g.add_variable("a")
    a.set_prior(0.5)
    h = g.add_variable("H")
    a.causes(h)
    import math
    h.set_cpd(IndependentEvidence(baseline=0.5,
                                  weights={a: 700.0 / math.log(2.0)}))
    false_branch, _ = dict(h.cpd.as_table().rows())[(1,)]
    assert false_branch > 0.0


def test_DECLARING_A_GATE_DRAWS_THE_EDGE_IT_IMPLIES():
    """The authoring papercut, removed. Alex's ruling.

    Declaring a gate and stopping used to raise, and the refusal told the author
    to draw an edge the renderer then HIDES: a gate source carrying no weight of
    its own gets no arrow to the child, it gets a switch wired into the edge it
    modulates. So the author was being asked to write a line whose only visible
    effect was to stop an error.

    This is not a parameters call inventing structure, which is the objection it
    looks like and the one I raised. `Gate(u, modulates=a)` states that u bears on
    this node, so the edge is that statement's consequence rather than a
    relationship nobody mentioned. Structure before parameters still holds for
    everything a CPD does not name.
    """
    g = CausalGraph("undercut")
    a = g.add_variable("A supports H")
    u = g.add_variable("U undercuts A")
    h = g.add_variable("H")
    for v in (a, u):
        v.set_cpd(Table(v, (), {(): 0.5}))
    a.causes(h)                                   # the supporting edge only

    h.set_cpd(IndependentEvidence(                # declare the gate and stop
        0.1, {a: log2(8.0)},
        gates=[Gate(u, modulates=a, weight_when_gated=0.0)]))
    g.check()

    assert [p.name for p in h.parents] == ["A supports H", "U undercuts A"]
    gate, = h.cpd.gates
    assert gate.source is u and gate.modulates is a
    assert h.cpd.weight(u) == 0.0, "a gate source joins at no weight of its own"

    rows = dict(h.cpd.rows())
    assert rows[(1, 0)][1] == pytest.approx(0.4706, abs=1e-4)   # gate open
    assert rows[(1, 1)][1] == pytest.approx(0.10, abs=1e-12)    # gated to baseline


def test_an_edge_the_author_ALREADY_DREW_is_not_duplicated():
    """The other order has to work too, since the README has shown the explicit
    form for as long as it has existed."""
    g = CausalGraph("explicit")
    a, u, h = (g.add_variable(n) for n in ("A", "U", "H"))
    for v in (a, u):
        v.set_cpd(Table(v, (), {(): 0.5}))
    a.causes(h)
    u.causes(h)                                   # drawn by hand, as before
    h.set_cpd(IndependentEvidence(
        0.1, {a: log2(8.0)},
        gates=[Gate(u, modulates=a, weight_when_gated=0.0)]))
    g.check()
    assert len([e for e in g.edges() if e.target is h]) == 2


def test_a_DOCUMENT_whose_gate_source_has_no_edge_is_COMPLETED_not_refused():
    """A consequence of the above that reaches the reader, so it is asserted
    rather than discovered.

    Such a document used to be refused, because the CPD conditioned on something
    the edge list did not contain. It is now completed: the implied edge is drawn
    on load and emitted on write, at a weight of 0.0 so it contributes nothing of
    its own. It stabilises in one pass, which is the property that matters, since
    reading a document and writing it back has to reach a fixed point.
    """
    import json

    doc = {
        "format": "probability-flow/causal-graph",
        "version": probability_flow.VERSION, "name": "implied",
        "variables": [{"id": "v0", "name": "A"}, {"id": "v1", "name": "U"},
                      {"id": "v2", "name": "H"}],
        "edges": [{"source": "v0", "target": "v2", "kind": "causal"}],
        "cpds": [
            {"variable": "v0", "cpd": {"type": "table", "parents": [], "rows": [0.5, 0.5]}},
            {"variable": "v1", "cpd": {"type": "table", "parents": [], "rows": [0.5, 0.5]}},
            {"variable": "v2", "cpd": {"type": "independent_evidence",
                                       "parents": ["v0"], "baseline": 0.1,
                                       "weights": {"v0": 3.0},
                                       "gates": [{"source": "v1", "modulates": "v0",
                                                  "weight_when_gated": 0.0}]}},
        ],
    }
    g = CausalGraph.from_json(json.dumps(doc))
    once = g.to_json()
    emitted = {(e["source"], e["target"]) for e in json.loads(once)["edges"]}
    assert ("v1", "v2") in emitted, "the implied edge was not completed"
    assert CausalGraph.from_json(once).to_json() == once, "it has to reach a fixed point"


def test_a_plain_missing_input_gets_a_different_sentence():
    """The gate explanation would be wrong here, so it is not given."""
    from probability_flow import CausalGraph, IndependentEvidence
    from probability_flow.cpd import Table

    g = CausalGraph("plain")
    x, y, z = (g.add_variable(n) for n in "XYZ")
    for v in (x, y):
        v.set_cpd(Table(v, (), {(): 0.5}))
    x.causes(z)

    with pytest.raises(ValueError) as caught:
        z.set_cpd(IndependentEvidence(0.1, {x: 3.0, y: 1.0}))
    message = str(caught.value)
    assert "has to be an actual cause of the node" in message
    assert "gate" not in message.lower()
