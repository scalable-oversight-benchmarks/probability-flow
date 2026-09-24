"""Gating: a gate is a multiplexer on ONE EDGE.

Split out when the one-gate-per-node rule was relaxed to one-gate-per-edge.
"""

import pytest

from probability_flow import CausalGraph, posterior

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
    h.set_cpd(IndependentEvidence(
        h, [a, b, u1, u2], baseline=0.05,
        likelihood_ratios={a: 8.0, b: 6.0},
        gates=[Gate(u1, modulates=a, likelihood_ratio_when_gated=w1),
               Gate(u2, modulates=b, likelihood_ratio_when_gated=w2)]))
    return g, (a, b, u1, u2), h


def test_two_undercutters_on_one_conclusion_need_no_interposed_node():
    """This shape used to require A -> A' -> H. It is written directly now."""
    g, (a, b, u1, u2), h = _two_undercutters()
    on = {a: True, b: True}
    neither = float(posterior(g, h, {**on, u1: False, u2: False}))
    just_u1 = float(posterior(g, h, {**on, u1: True, u2: False}))
    just_u2 = float(posterior(g, h, {**on, u1: False, u2: True}))
    both = float(posterior(g, h, {**on, u1: True, u2: True}))

    assert neither > just_u1 > both                 # U1 removes A's support
    assert neither > just_u2 > both                 # U2 removes B's
    assert just_u1 != just_u2                       # and they are different edges
    assert both == pytest.approx(0.05)              # both removed -> the baseline


def test_each_gate_only_touches_its_own_edge():
    g, (a, b, u1, u2), h = _two_undercutters()
    # with A absent, U1 has nothing to gate and must change nothing
    without_a = {a: False, b: True}
    assert (float(posterior(g, h, {**without_a, u1: False, u2: False}))
            == float(posterior(g, h, {**without_a, u1: True, u2: False})))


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
        IndependentEvidence(h, [a, u1, u2], baseline=0.05, likelihood_ratios={a: 8.0},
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
    h.set_cpd(IndependentEvidence(
        h, [a, b, u], baseline=0.05, likelihood_ratios={a: 8.0, b: 6.0},
        gates=[Gate(u, modulates=a), Gate(u, modulates=b)]))
    on = {a: True, b: True}
    assert float(posterior(g, h, {**on, u: True})) == pytest.approx(0.05)
    assert float(posterior(g, h, {**on, u: False})) > 0.05


def test_a_gate_can_strengthen_and_can_reverse_an_edge():
    """`likelihood_ratio_when_gated` REPLACES the edge's LR, so gating generalises undercutting."""
    from probability_flow import Gate, IndependentEvidence

    def with_gate(gate_lr):
        g = CausalGraph("strengthen")
        a, u = g.add_variable("A"), g.add_variable("U")
        a.set_prior(0.5)
        u.set_prior(0.5)
        h = g.add_variable("H")
        a.causes(h)
        u.causes(h)
        h.set_cpd(IndependentEvidence(
            h, [a, u], baseline=0.2, likelihood_ratios={a: 3.0},
            gates=[Gate(u, modulates=a, likelihood_ratio_when_gated=gate_lr)]))
        return (float(posterior(g, h, {a: True, u: False})),
                float(posterior(g, h, {a: True, u: True})))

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
    cpd = back.cpd(back.by_name("H"))
    assert len(cpd.gates) == 2
    assert sorted(g.likelihood_ratio_when_gated for g in cpd.gates) == [1.0, 12.0]
