"""Gating: a gate is a multiplexer on ONE EDGE.

Split out when the one-gate-per-node rule was relaxed to one-gate-per-edge.
"""

import pytest

from probability_flow import CausalGraph

# -- the relaxation: one gate per EDGE, not per node -------------------------


def _two_undercutters(w1=1.0, w2=1.0):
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
        likelihood_ratios={a: 8.0, b: 6.0},
        gates=[Gate(u1, modulates=a, lr_when_gated=w1),
               Gate(u2, modulates=b, lr_when_gated=w2)]))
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
        IndependentEvidence(baseline=0.05, likelihood_ratios={a: 8.0},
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
    h.set_cpd(IndependentEvidence(baseline=0.05, likelihood_ratios={a: 8.0, b: 6.0},
        gates=[Gate(u, modulates=a), Gate(u, modulates=b)]))
    on = {a: True, b: True}
    assert float(h.posterior({**on, u: True})) == pytest.approx(0.05)
    assert float(h.posterior({**on, u: False})) > 0.05


def test_a_gate_can_strengthen_and_can_reverse_an_edge():
    """`lr_when_gated` REPLACES the edge's LR, so gating generalises undercutting."""
    from probability_flow import Gate, IndependentEvidence

    def with_gate(gate_lr):
        g = CausalGraph("strengthen")
        a, u = g.add_variable("A"), g.add_variable("U")
        a.set_prior(0.5)
        u.set_prior(0.5)
        h = g.add_variable("H")
        a.causes(h)
        u.causes(h)
        h.set_cpd(IndependentEvidence(baseline=0.2, likelihood_ratios={a: 3.0},
            gates=[Gate(u, modulates=a, lr_when_gated=gate_lr)]))
        return (float(h.posterior({a: True, u: False})),
                float(h.posterior({a: True, u: True})))

    ungated, _ = with_gate(1.0)
    assert ungated == pytest.approx(0.4286, abs=1e-4)
    assert with_gate(1.0)[1] == pytest.approx(0.2)          # neutralised
    assert with_gate(30.0)[1] == pytest.approx(0.8824, abs=1e-4)   # STRENGTHENED
    assert with_gate(30.0)[1] > ungated
    assert with_gate(0.1)[1] == pytest.approx(0.0244, abs=1e-4)    # REVERSED
    assert with_gate(0.1)[1] < 0.2                          # below the baseline


def test_several_gates_round_trip():
    from probability_flow import from_json, to_json

    g, _, _ = _two_undercutters(w1=1.0, w2=12.0)
    doc = to_json(g)
    assert '"gates"' in doc
    assert to_json(from_json(doc)) == doc
    back = from_json(doc)
    cpd = back.by_name("H").cpd
    assert len(cpd.gates) == 2
    assert sorted(g.lr_when_gated for g in cpd.gates) == [1.0, 12.0]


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
                                  likelihood_ratios={v: 1e4 for v in parents}))

    false_branch, _ = dict(h.cpd.as_table().rows())[(1, 1, 1, 1, 1)]
    assert false_branch > 0.0
    assert false_branch == pytest.approx(1e-20, rel=1e-9)

    # and the node is still reachable by evidence against it
    doubter = h.add_evidence("doubter", p_if=1e-30, p_if_not=1.0)
    obs = {v: True for v in parents}
    obs[doubter] = True
    assert 0.0 < float(h.posterior(obs)) < 1.0


def test_the_usable_range_is_float64_wide():
    """Roughly 740 nats rather than 37."""
    from probability_flow import IndependentEvidence

    g = CausalGraph("wide")
    a = g.add_variable("a")
    a.set_prior(0.5)
    h = g.add_variable("H")
    a.causes(h)
    import math
    h.set_cpd(IndependentEvidence(baseline=0.5,
                                  likelihood_ratios={a: math.exp(700)}))
    false_branch, _ = dict(h.cpd.as_table().rows())[(1,)]
    assert false_branch > 0.0
