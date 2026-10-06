"""The reachability partial order: `is_effect_of`, `is_cause_of`, and `<` / `>`.

Three outcomes, not two. The third one -- an indeterminate causal relation -- is
what every test here is really about, because it is the case that a two-valued
API gets wrong silently.
"""

import pytest

from probability_flow import CausalGraph, logical


def diamond():
    """A -> B -> D, A -> C -> D. B and C are co-effects: indeterminate."""
    g = CausalGraph("diamond")
    a, b, c, d = (g.add_variable(n) for n in "ABCD")
    a.causes(b)
    a.causes(c)
    b.causes(d)
    c.causes(d)
    return g, a, b, c, d


# -- the predicates ----------------------------------------------------------

def test_a_direct_effect_and_its_cause():
    g, a, b, c, d = diamond()
    assert b.is_effect_of(a)
    assert a.is_cause_of(b)
    assert not a.is_effect_of(b)
    assert not b.is_cause_of(a)


def test_the_order_is_transitive():
    """Two hops, so it is reachability and not adjacency."""
    g, a, b, c, d = diamond()
    assert d.is_effect_of(a)
    assert a.is_cause_of(d)


def test_co_effects_are_indeterminate_and_BOTH_predicates_say_false():
    """The third outcome. A two-valued API reports this as 'B is at least as
    early as C' and as 'C is at least as early as B' at the same time."""
    g, a, b, c, d = diamond()
    assert not b.is_effect_of(c)
    assert not b.is_cause_of(c)
    assert not c.is_effect_of(b)
    assert not c.is_cause_of(b)
    # and that conjunction is how a caller detects it, which is why there is no
    # third method for it
    assert not b.is_effect_of(c) and not b.is_cause_of(c)


def test_a_variable_is_not_its_own_effect():
    """`_reaches` answers its own start with True, which is right for the cycle
    check that uses it and wrong here."""
    g, a, b, c, d = diamond()
    assert not a.is_effect_of(a)
    assert not a.is_cause_of(a)


def test_a_constitutive_edge_counts_as_upstream():
    """A definition is reachable from its constituents. Documented rather than
    obvious: a constituent is not a cause, but the order is a DEPENDENCY order
    and a definition cannot be settled before what it is made of."""
    g = CausalGraph("definitional")
    x, y = g.add_variable("x"), g.add_variable("y")
    d = g.add_definition("D")
    x.constitutes(d)
    y.constitutes(d)
    d.set_cpd(logical.And(over=[x, y]))
    assert d.is_effect_of(x)
    assert x.is_cause_of(d)
    assert not x.is_effect_of(y) and not x.is_cause_of(y)


# -- the operators: TEMPORAL, greater means later ----------------------------

def test_greater_means_LATER_not_the_arrow():
    """`a > b` is b -> ... -> a. Reads backwards against the symbol, taken
    deliberately: `causes` already spells the arrow and creates the edge."""
    g, a, b, c, d = diamond()
    assert d > a
    assert a < d
    assert not (a > d)
    assert not (d < a)


def test_the_strict_operators_are_irreflexive_and_the_loose_ones_are_not():
    g, a, b, c, d = diamond()
    assert not (a > a)
    assert not (a < a)
    assert a >= a
    assert a <= a
    assert d >= a
    assert a <= d


def test_an_indeterminate_pair_RAISES_rather_than_returning_false():
    g, a, b, c, d = diamond()
    for op in (lambda: b > c, lambda: b < c, lambda: c > b, lambda: c < b):
        with pytest.raises(TypeError, match="INDETERMINATE"):
            op()


def test_the_message_points_at_the_two_honest_alternatives():
    g, a, b, c, d = diamond()
    with pytest.raises(TypeError) as e:
        b > c
    text = str(e.value)
    assert "is_effect_of" in text and "topological_order" in text


# -- the whole reason the operators raise ------------------------------------

def test_sorted_REFUSES_a_graph_that_is_not_a_total_order():
    """The diamond has an indeterminate pair, so there is no order to sort into.

    Measured before this was built: with a comparison that returned False on
    indeterminate pairs, a three-node chain plus one unconnected node produced an
    order CONTRADICTING one of its own edges on 6 of 24 input permutations.
    """
    g, a, b, c, d = diamond()
    with pytest.raises(TypeError, match="INDETERMINATE"):
        sorted([d, b, a, c])


def test_sorted_SUCCEEDS_on_a_chain_and_comes_out_earliest_first():
    """Where the order IS total, sorting is meaningful and the direction is the
    one a reader expects from every other order they have met."""
    g = CausalGraph("chain")
    x, y, z = (g.add_variable(n) for n in "XYZ")
    x.causes(y)
    y.causes(z)
    assert [v.name for v in sorted([z, x, y])] == ["X", "Y", "Z"]


def test_topological_order_is_the_lossy_one_and_still_works():
    """It converts indeterminacy into an apparent order, which is correct for a
    consistent sweep and wrong as an answer to 'does A come before B'. Both exist
    on purpose; this pins that they disagree in the expected direction."""
    g, a, b, c, d = diamond()
    order = [v.name for v in g.topological_order()]
    assert order[0] == "A" and order[-1] == "D"
    assert "B" in order and "C" in order        # placed, though unordered
    with pytest.raises(TypeError):
        b > c                                   # the honest query still refuses


# -- what it refuses ---------------------------------------------------------

def test_comparing_across_graphs_is_refused():
    """Not False: there is no path either way, so False would be a true-looking
    answer to a question that does not apply."""
    g, a, _, _, _ = diamond()
    other = CausalGraph("other")
    q = other.add_variable("q")
    with pytest.raises(ValueError, match="different\\s+graphs"):
        a.is_effect_of(q)
    with pytest.raises(ValueError, match="different\\s+graphs"):
        a > q


def test_a_variable_not_yet_in_a_graph_is_refused():
    from probability_flow import Variable

    g, a, _, _, _ = diamond()
    loose = Variable("loose")
    with pytest.raises(ValueError, match="not\\s+in one yet"):
        a.is_effect_of(loose)


def test_comparing_with_a_non_variable_is_a_TypeError():
    g, a, _, _, _ = diamond()
    with pytest.raises(TypeError, match="only be compared with another variable"):
        a.is_effect_of("B")


# -- the generation use case, which is why this exists ----------------------

def test_no_cause_attachment_may_be_a_descendant_of_an_effect_attachment():
    """The check this feature was asked for: attaching a structure to H at some
    points as causes and others as effects can close a directed cycle through H.
    One line with the order, hand-rolled reachability without it."""
    g = CausalGraph("attachment")
    x, y = g.add_variable("X"), g.add_variable("Y")
    x.causes(y)
    h = g.add_variable("H")

    # H -> X and Y -> H would be a cycle, because Y is downstream of X
    effect_attachments, cause_attachments = [x], [y]
    assert any(cause.is_effect_of(effect)
               for effect in effect_attachments
               for cause in cause_attachments), "the cycle should be detected"

    # and the graph itself still refuses it, which is the backstop
    h.causes(x)
    with pytest.raises(ValueError):
        y.causes(h)
