"""Tests for the ASPIC layer (M4).

Numbers are seeded on docs/aspic.md and old_notebooks/undercut/undercut_connector.tex
(the connector line 0.9 - 0.4u, exact at u=0.5 -> 0.70).
"""
import warnings

import numpy as np
import pytest

from probability_flow.aspic import ArgumentWarning, Axiom, Conclusion, Premise
from probability_flow.core import (
    ExactSolver,
    NoisyAndCPD,
    NoisyOrCPD,
    TabularCPD,
)


def solver_for(target):
    return ExactSolver(target.compile())


# --- basics ---------------------------------------------------------------

def test_premise_is_its_prior():
    p = Premise("p", 0.7)
    assert np.isclose(solver_for(p).prob(p, 1), 0.7)


def test_conclusion_default_prior_is_half():
    c = Conclusion("c")
    with pytest.warns(ArgumentWarning, match="leaf"):   # a bare conclusion is a leaf
        p = solver_for(c).prob(c, 1)
    assert np.isclose(p, 0.5)


def test_support_raises_rebut_lowers():
    up = Conclusion("up", prior=0.5)
    up.support(Premise("e", 0.5), lr=9)
    assert solver_for(up).prob(up, 1) > 0.5

    down = Conclusion("down", prior=0.5)
    down.rebut(Premise("e", 0.5), lr=0.2)
    assert solver_for(down).prob(down, 1) < 0.5


def test_axiom_is_certain():
    a = Axiom("statute")
    assert np.isclose(solver_for(a).prob(a, 1), 1.0)


# --- the undercut connector (undercut_connector.tex) ----------------------

@pytest.mark.parametrize("u, expected", [
    (0.0, 0.900), (0.25, 0.800), (0.5, 0.700), (0.75, 0.600), (1.0, 0.500),
])
def test_undercut_connector_line(u, expected):
    # H <- E (lr 9), E observed; U undercuts the E->H inference with credence u.
    # P(H=1 | E=1) = (1-u) sigma(log 9) + u sigma(0) = 0.9 - 0.4u.
    guilty = Conclusion("H", prior=0.5)
    e = guilty.support(Premise("E", 0.5), lr=9)
    u_node = Premise("U", prior=u)
    guilty.undercut(e, by=u_node)
    p = solver_for(guilty).prob(guilty, 1, evidence={e: 1})
    assert np.isclose(p, expected, atol=1e-9)


def test_undercut_splice_is_present_and_tabular():
    guilty = Conclusion("H", prior=0.5)
    e = guilty.support(Premise("E", 0.5), lr=9)
    guilty.undercut(e, by=Premise("U", 0.5))
    bn = guilty.compile()
    spliced = [n for n in bn.nodes if isinstance(bn.compiled_cpd(n).cpd, TabularCPD)]
    assert len(spliced) == 1 and "spliced" in spliced[0].name


def test_multiple_undercutters_reduce_to_one_when_others_silent():
    # two undercutters OR-combined; with the second's credence 0 it equals one.
    def build(extra_prior):
        h = Conclusion("H", prior=0.5)
        e = h.support(Premise("E", 0.5), lr=9)
        h.undercut(e, by=Premise("U1", 0.5))
        h.undercut(e, by=Premise("U2", extra_prior))
        return h, e
    h2, e2 = build(0.0)
    h1 = Conclusion("H", prior=0.5)
    e1 = h1.support(Premise("E", 0.5), lr=9)
    h1.undercut(e1, by=Premise("U1", 0.5))
    p_two = solver_for(h2).prob(h2, 1, evidence={e2: 1})
    p_one = solver_for(h1).prob(h1, 1, evidence={e1: 1})
    assert np.isclose(p_two, p_one, atol=1e-9)
    assert np.isclose(p_one, 0.7, atol=1e-9)  # single undercut at u=0.5


# --- strict edges ---------------------------------------------------------

def test_strict_forces_and_rebut_cannot_defeat():
    g = Premise("g", 0.5)
    r = Premise("r", 0.5)
    liable = Conclusion("L", prior=0.3)
    liable.strict(g)
    liable.rebut(r, lr=0.1)                # the attack lives on the divorced D
    slv = solver_for(liable)
    assert np.isclose(slv.prob(liable, 1, evidence={g: 1}), 1.0)          # strict forces
    assert np.isclose(slv.prob(liable, 1, evidence={g: 1, r: 1}), 1.0)    # rebut cannot defeat
    # strict off: the defeasible part (prior + rebut) governs, pulled below the bare prior
    assert slv.prob(liable, 1, evidence={g: 0}) < 0.3


def test_strict_with_no_support_falls_to_prior():
    g = Premise("g", 0.5)
    liable = Conclusion("L", prior=0.3)
    liable.strict(g)
    slv = solver_for(liable)
    assert np.isclose(slv.prob(liable, 1, evidence={g: 1}), 1.0)   # forced on
    assert np.isclose(slv.prob(liable, 1, evidence={g: 0}), 0.3)   # falls to its prior


def test_strict_conclusion_divorces_into_noisy_or_over_D():
    g = Premise("g", 0.5)
    liable = Conclusion("L", prior=0.3)
    liable.strict(g)
    bn = liable.compile()
    assert isinstance(bn.compiled_cpd(liable).cpd, NoisyOrCPD)
    assert any(n.name == "L/defeasible" for n in bn.nodes)


@pytest.mark.parametrize("prior, u, expected", [
    (0.0, 0.5, 0.5),    # no backbone -> clean 1 - u
    (0.0, 1.0, 0.0),
    (0.5, 0.5, 0.75),   # default prior -> 1 - 0.5u (decision 7 interaction)
    (0.5, 1.0, 0.5),
])
def test_undercutting_a_strict_edge(prior, u, expected):
    # P(C=1 | E=1) = 1 - u(1 - P(D)), with P(D) = the conclusion's prior.
    g = Premise("g", 0.5)
    c = Conclusion("C", prior=prior)
    c.strict(g)
    c.undercut(g, by=Premise("U", u))
    p = solver_for(c).prob(c, 1, evidence={g: 1})
    assert np.isclose(p, expected, atol=1e-9)


# --- undermine ------------------------------------------------------------

def test_undermine_lowers_a_premise():
    w = Premise("w", 0.8)
    w.undermine(by=Premise("lied", 0.5), lr=0.2)
    # 0.5*sigma(logit 0.8) + 0.5*sigma(logit 0.8 + log 0.2)
    assert np.isclose(solver_for(w).prob(w, 1), 0.62224, atol=1e-4)


# --- validation (raises) --------------------------------------------------

def test_support_sign_enforced():
    with pytest.raises(ValueError, match="support lr must be > 1"):
        Conclusion("c").support(Premise("p", 0.5), lr=0.5)


def test_rebut_sign_enforced():
    with pytest.raises(ValueError, match="rebut lr must be in"):
        Conclusion("c").rebut(Premise("p", 0.5), lr=2.0)


def test_cannot_undermine_an_axiom():
    with pytest.raises(ValueError, match="cannot undermine"):
        Axiom("statute").undermine(by=Premise("p", 0.5), lr=0.3)


def test_undercut_must_attack_an_existing_edge():
    c = Conclusion("c")
    c.support(Premise("e", 0.5), lr=4)
    stranger = Premise("stranger", 0.5)
    c.undercut(stranger, by=Premise("u", 0.5))
    with pytest.raises(ValueError, match="not a source of any edge"):
        c.compile()


# --- validation (warns, still compiles) -----------------------------------

def test_leaf_conclusion_warns():
    c = Conclusion("orphan")
    with pytest.warns(ArgumentWarning, match="leaf"):
        c.compile()


def test_rebutting_a_premise_warns():
    p = Premise("p", 0.6)
    with pytest.warns(ArgumentWarning, match="rebutting"):
        p.rebut(Premise("q", 0.5), lr=0.3)


def test_non_disjoint_undercut_warns():
    shared = Premise("shared", 0.5)
    s = Conclusion("S", 0.5)
    s.support(shared, lr=2)
    ucon = Conclusion("Ucon", 0.3)
    ucon.support(shared, lr=2)              # shares 'shared' with the attacked branch
    t = Conclusion("T", 0.5)
    t.support(s, lr=4)
    t.undercut(s, by=ucon)
    with pytest.warns(ArgumentWarning, match="disjoint"):
        t.compile()


# --- idempotence and a full worked argument -------------------------------

def test_recompile_is_stable():
    h = Conclusion("H", prior=0.5)
    e = h.support(Premise("E", 0.5), lr=9)
    h.undercut(e, by=Premise("U", 0.5))
    p1 = solver_for(h).prob(h, 1, evidence={e: 1})
    p2 = solver_for(h).prob(h, 1, evidence={e: 1})
    assert np.isclose(p1, p2) and np.isclose(p1, 0.7)


def test_full_worked_argument():
    guilty = Conclusion("Guilty", prior=0.5)
    witness = guilty.support(Premise("Witness ID", 0.8), lr=9)
    guilty.rebut(Premise("Alibi", 0.6), lr=0.3)

    liable = Conclusion("Liable")
    liable.strict(guilty)

    lied = Conclusion("Witness lied", prior=0.2)
    lied.support(Premise("Recanted later", 0.7), lr=4)
    witness.undermine(by=lied, lr=0.2)

    directed = Conclusion("Lineup was directed", prior=0.3)
    directed.support(Premise("Officer ran lineup", 0.9), lr=6)
    guilty.undercut(witness, by=directed)

    bn = liable.compile()                       # compile from the downstream-most target
    slv = ExactSolver(bn)
    pg = slv.prob(guilty, 1)
    pl = slv.prob(liable, 1)
    assert 0.0 < pg < 1.0
    assert pl >= pg - 1e-9                       # strict liable is at least as believed as guilty
    assert guilty in bn.nodes and liable in bn.nodes


# --- one edge per pair -------------------------------------------------------

def test_second_edge_between_a_pair_is_rejected():
    # at most one argumentative edge joins a pair of claims: this is what lets an
    # undercut be addressed by endpoints and keeps serialized edge ids unique.
    c = Conclusion("C", prior=0.5)
    src = Premise("Src", 0.6)
    c.support(src, lr=4)
    with pytest.raises(ValueError, match="already has an edge"):
        c.strict(src)
    with pytest.raises(ValueError, match="already has an edge"):
        c.support(src, lr=2)
    with pytest.raises(ValueError, match="already has an edge"):
        c.rebut(src, lr=0.5)

    p = Premise("P", 0.6)
    liar = Conclusion("Liar", prior=0.2)
    p.undermine(by=liar, lr=0.3)
    with pytest.raises(ValueError, match="already has an edge"):
        p.undermine(by=liar, lr=0.2)


# --- conjunctive support: the conclusion IS the noisy-AND ------------------

def test_conjunction_fires_only_when_all_present():
    # C = AND(a, b): both hold -> 1 (leak 0); any absent -> 0. C's prior is ignored.
    c = Conclusion("C", prior=0.5)
    a, b = Premise("a", 0.5), Premise("b", 0.5)
    c.support_all([a, b])
    slv = solver_for(c)
    assert np.isclose(slv.prob(c, 1, evidence={a: 1, b: 1}), 1.0)
    assert np.isclose(slv.prob(c, 1, evidence={a: 1, b: 0}), 0.0)
    assert np.isclose(slv.prob(c, 1, evidence={a: 0, b: 0}), 0.0)


def test_conjunction_requires_every_antecedent():
    # three-way AND: all three present fires; dropping any one turns it off.
    c = Conclusion("C", prior=0.5)
    a, b, d = Premise("a", 0.5), Premise("b", 0.5), Premise("d", 0.5)
    c.support_all([a, b, d])
    slv = solver_for(c)
    assert np.isclose(slv.prob(c, 1, evidence={a: 1, b: 1, d: 1}), 1.0)
    assert np.isclose(slv.prob(c, 1, evidence={a: 1, b: 1, d: 0}), 0.0)


def test_conjunction_marginal_is_leak_times_product():
    # marginal: P(C) = (1 - leak) * P(a) * P(b); the prior plays no part.
    c = Conclusion("C", prior=0.9)
    a, b = Premise("a", 0.6), Premise("b", 0.5)
    c.support_all([a, b], leak=0.2)
    assert np.isclose(solver_for(c).prob(c, 1), 0.8 * 0.6 * 0.5)


def test_conjunction_leak_softens_a_certain_firing():
    # leak=0.5: even with both antecedents certain, C fires w.p. 0.5.
    c = Conclusion("C", prior=0.5)
    a, b = Premise("a", 1.0), Premise("b", 1.0)
    c.support_all([a, b], leak=0.5)
    assert np.isclose(solver_for(c).prob(c, 1), 0.5)


def test_conjunctive_conclusion_lowers_to_noisy_and_itself():
    c = Conclusion("C", prior=0.5)
    c.support_all([Premise("a", 1.0), Premise("b", 1.0)])
    bn = c.compile()
    # the conclusion itself carries the NoisyAnd; there is no hidden gate node.
    assert isinstance(bn.compiled_cpd(c).cpd, NoisyAndCPD)
    assert not [n for n in bn.nodes if "/conj[" in n.name]
    assert len(bn.nodes) == 3


def test_conjunction_only_conclusion_does_not_warn_as_leaf():
    c = Conclusion("C", prior=0.5)
    c.support_all([Premise("a", 1.0), Premise("b", 1.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ArgumentWarning)         # no leaf warning
        solver_for(c).prob(c, 1)


def test_conjunctive_conclusion_takes_only_and_edges():
    # a conjunctive conclusion refuses every other input kind, and a node with
    # ordinary inputs refuses to become conjunctive.
    c = Conclusion("C", prior=0.5)
    c.support_all([Premise("a", 1.0), Premise("b", 1.0)])
    with pytest.raises(ValueError, match="conjunctive"):
        c.support(Premise("e", 1.0), lr=3)
    with pytest.raises(ValueError, match="conjunctive"):
        c.rebut(Premise("r", 1.0), lr=1 / 3)
    with pytest.raises(ValueError, match="conjunctive"):
        c.strict(Premise("S", 0.5))
    with pytest.raises(ValueError, match="conjunctive"):
        c.undermine(by=Premise("u", 0.5), lr=0.3)
    with pytest.raises(ValueError, match="exactly one"):
        c.support_all([Premise("x", 1.0), Premise("y", 1.0)])

    d = Conclusion("D", prior=0.5)
    d.support(Premise("e2", 1.0), lr=3)
    with pytest.raises(ValueError, match="ordinary"):
        d.support_all([Premise("x2", 1.0), Premise("y2", 1.0)])


def test_conjunction_is_complete_without_weights():
    # there is no lr slot: a conjunctive conclusion compiles complete and solves.
    c = Conclusion("C", prior=0.5)
    c.support_all([Premise("a", 0.7), Premise("b", 0.5)])
    bn = c.compile()
    assert bn.is_complete
    assert np.isclose(ExactSolver(bn).prob(c, 1), 0.35)


def test_support_all_validates():
    c = Conclusion("C", prior=0.5)
    a = Premise("a", 1.0)
    with pytest.raises(ValueError, match=">= 2"):
        c.support_all([a])
    with pytest.raises(ValueError, match="distinct"):
        c.support_all([a, a])
    with pytest.raises(ValueError, match="leak"):
        c.support_all([a, Premise("b", 1.0)], leak=1.5)
    # a node with an ordinary edge cannot become conjunctive.
    c.support(a, lr=4)
    with pytest.raises(ValueError, match="ordinary"):
        c.support_all([a, Premise("b2", 1.0)])
