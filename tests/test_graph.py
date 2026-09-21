import pytest

from probability_flow import CausalGraph, Table, Variable


def chain():
    g = CausalGraph("chain")
    a = g.add_variable("A")
    b = g.add_variable("B")
    g.add_edge(a, b)
    g.set_prior(a, 0.3)
    g.set_cpd(b, {(False,): 0.1, (True,): 0.9})
    return g, a, b


def test_roots_means_parentless_and_nothing_else():
    g, a, b = chain()
    assert g.roots() == (a,)


def test_cycles_are_refused_at_the_edge_that_closes_them():
    g = CausalGraph()
    a, b, c = (g.add_variable(n) for n in "ABC")
    g.add_edge(a, b)
    g.add_edge(b, c)
    with pytest.raises(ValueError, match="close a cycle"):
        g.add_edge(c, a)


def test_self_loops_are_refused():
    g = CausalGraph()
    a = g.add_variable("A")
    with pytest.raises(ValueError, match="cannot cause itself"):
        g.add_edge(a, a)


def test_prior_on_a_caused_variable_is_refused():
    g = CausalGraph()
    a, b = g.add_variable("A"), g.add_variable("B")
    g.add_edge(a, b)
    with pytest.raises(ValueError, match="has no prior of its own"):
        g.set_prior(b, 0.5)


def test_structure_comes_before_parameters():
    g = CausalGraph()
    a, b, c = (g.add_variable(n) for n in "ABC")
    g.add_edge(a, c)
    g.set_cpd(c, {(False,): 0.1, (True,): 0.9})
    with pytest.raises(ValueError, match="already has a CPD"):
        g.add_edge(b, c)


def test_cpd_must_condition_on_exactly_the_parents():
    g = CausalGraph()
    a, b, c = (g.add_variable(n) for n in "ABC")
    g.add_edge(a, c)
    stray = Table(c, [a, b], {k: 0.5 for k in
                              [(False, False), (False, True),
                               (True, False), (True, True)]})
    with pytest.raises(ValueError, match="exactly the variable's parents"):
        g.set_cpd(c, stray)


def test_duplicate_names_are_refused():
    g = CausalGraph()
    g.add_variable("A")
    with pytest.raises(ValueError, match="already here"):
        g.add_variable("A")


def test_duplicate_edges_are_refused():
    g = CausalGraph()
    a, b = g.add_variable("A"), g.add_variable("B")
    g.add_edge(a, b)
    with pytest.raises(ValueError, match="already here"):
        g.add_edge(a, b)


def test_foreign_variables_are_refused():
    g, a, b = chain()
    other = Variable("A")
    with pytest.raises(ValueError, match="not in this graph"):
        g.parents(other)


def test_topological_order_puts_causes_first():
    g = CausalGraph()
    a, b, c = (g.add_variable(n) for n in "ABC")
    g.add_edge(b, c)
    g.add_edge(a, b)
    order = g.topological_order()
    assert order.index(a) < order.index(b) < order.index(c)


def test_check_names_what_is_missing():
    g = CausalGraph()
    g.add_variable("A")
    g.add_variable("B")
    assert not g.is_complete
    with pytest.raises(ValueError, match="still need a CPD"):
        g.check()


def test_lookup_by_name():
    g, a, b = chain()
    assert g["A"] is a
    with pytest.raises(KeyError, match="no variable named"):
        g["Nope"]


def test_the_graph_stores_no_hypothesis():
    """Being the hypothesis is a property of the question, not the graph."""
    g, a, b = chain()
    state = repr(g) + repr(g.variables) + repr(g.edges())
    for word in ("hypothesis", "target", "root="):
        assert word not in state.lower()


def test_a_cycle_is_reported_as_a_cycle_even_when_the_node_has_a_cpd():
    """A cycle is structurally impossible; a stale CPD is only a workflow
    complaint. The impossible one has to win, or a genuine cycle gets reported
    as 'build the structure first'."""
    g = CausalGraph()
    x, y, z = (g.add_variable(n) for n in "XYZ")
    x.set_prior(0.5)            # a prior is x's CPD
    x.causes(y)
    y.causes(z)
    with pytest.raises(ValueError, match="would close a cycle"):
        z.causes(x)
