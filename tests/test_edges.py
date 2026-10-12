"""Edge kinds, and the constitutive invariant.

The two rules Alex specified -- a constitutive edge must point into a
definitional node, and a definitional node's incoming edges must all be
constitutive -- amount to one: a node's incoming edges are either all
constitutive or none are.
"""

import pytest

from probability_flow import (
    CPT,
    Causal,
    CausalGraph,
    Constitutive,
    Definition,
    Edge,
    Variable,
)


def definition_over_two():
    """A definitional node over two constituents, for the edge rules."""
    g = CausalGraph("who took it")
    a = g.add_variable("A took it")
    b = g.add_variable("B took it")
    a.set_prior(0.2)
    b.set_prior(0.3)
    someone = g.add_definition("Someone took it")
    a.constitutes(someone)
    b.constitutes(someone)
    someone.set_cpd(CPT(causes=[a, b], table=[[0.0, 1.0], [1.0, 1.0]]))    # OR
    missing = g.add_variable("Key missing")
    someone.causes(missing, p_if=0.95, p_if_not=0.02)
    return g, a, b, someone, missing


# -- the hierarchy --------------------------------------------------------


def test_edge_kinds_are_subclasses_so_the_set_is_open():
    assert issubclass(Causal, Edge) and issubclass(Constitutive, Edge)
    assert issubclass(Definition, Variable)

    class Enabling(Edge):          # nothing tests for "one of exactly three"
        kind = "enabling"

    g = CausalGraph()
    a, b = g.add_variable("A"), g.add_variable("B")
    e = g.add_edge(a, b, Enabling)
    assert isinstance(e, Edge) and e.kind == "enabling"
    assert g.edge(a, b) is e


def test_causes_makes_a_causal_edge_and_constitutes_a_constitutive_one():
    g, a, b, someone, missing = definition_over_two()
    assert isinstance(g.edge(a, someone), Constitutive)
    assert isinstance(g.edge(someone, missing), Causal)
    assert {e.kind for e in g.edges()} == {"constitutive", "causal"}


def test_edges_returns_objects_with_endpoints():
    g, a, b, someone, missing = definition_over_two()
    e = g.edge(a, someone)
    assert e.endpoints == (a, someone)
    assert "A took it" in repr(e) and "Someone took it" in repr(e)
    with pytest.raises(KeyError, match="no edge"):
        g.edge(a, missing)


# -- the invariant --------------------------------------------------------


def test_a_constitutive_edge_must_point_into_a_definitional_node():
    g = CausalGraph()
    a, n = g.add_variable("A"), g.add_variable("N")
    with pytest.raises(ValueError, match="is not definitional"):
        a.constitutes(n)


def test_a_definitional_node_takes_only_constitutive_edges():
    g = CausalGraph()
    a, d = g.add_variable("A"), g.add_definition("D")
    with pytest.raises(ValueError, match="must be constitutive"):
        a.causes(d)


def test_mixing_is_refused_in_either_order():
    g = CausalGraph()
    x, y = g.add_variable("X"), g.add_variable("Y")
    d = g.add_definition("D")
    x.constitutes(d)
    with pytest.raises(ValueError, match="must be constitutive"):
        y.causes(d)

    g2 = CausalGraph()
    x2, y2 = g2.add_variable("X"), g2.add_variable("Y")
    n2 = g2.add_variable("N")
    x2.causes(n2)
    with pytest.raises(ValueError, match="is not definitional"):
        y2.constitutes(n2)


def test_a_definitional_node_has_no_prior():
    g = CausalGraph()
    d = g.add_definition("D")
    with pytest.raises(ValueError, match="is definitional, so it has no prior"):
        d.set_prior(0.5)


def test_a_definitional_node_needs_constituents():
    g = CausalGraph()
    g.add_definition("Empty")
    with pytest.raises(ValueError, match="nothing constitutes it"):
        g.check()


# -- it still computes ----------------------------------------------------


def test_a_definitional_node_behaves_like_any_other_in_inference():
    g, a, b, someone, missing = definition_over_two()
    # OR over two independent takers: 1 - 0.8*0.7
    assert someone.posterior().p_true == pytest.approx(0.44)

    before = a.posterior().p_true
    missing.observe(True)
    assert a.posterior().p_true > before


def test_the_definition_is_exact_not_merely_strong():
    """Both constituents false makes the definitional node false, full stop."""
    g, a, b, someone, missing = definition_over_two()
    a.observe(False)
    b.observe(False)
    assert someone.posterior().p_true == pytest.approx(0.0)
    a.observe(True)
    assert someone.posterior().p_true == pytest.approx(1.0)
