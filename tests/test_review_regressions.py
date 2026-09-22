"""Defects found by the independent review of the observation API, 2026-09-23.

Each of these reproduced before the fix. The two headline ones are first.
"""

import math

import pytest

from probability_flow import CausalGraph, Variable, to_text

# -- 1. a failed add_evidence used to corrupt the graph permanently -------


def test_a_failed_add_evidence_leaves_the_graph_untouched():
    """It mutated in three steps and could fail on the third, leaving the node
    and edge behind with has_evidence already True -- and there is no removal
    API, so the graph could not be repaired."""
    g = CausalGraph()
    v = g.add_variable("Sev", states=("low", "med", "high"))
    v.set_prior((0.5, 0.3, 0.2))

    with pytest.raises(ValueError, match="p_if/p_if_not describe an observation"):
        v.add_evidence("t", p_if=0.9, p_if_not=0.1)

    assert [n.name for n in g.variables] == ["Sev"]
    assert v.has_evidence is False
    assert len(g.edges()) == 0
    g.check()
    assert "Sev" in to_text(g)

    # and the retry that used to be refused now works
    v.add_evidence("t", outcomes=(False, True),
                   table=[(0.9, 0.1), (0.5, 0.5), (0.2, 0.8)])
    assert v.has_evidence


def test_a_failed_causes_shorthand_leaves_no_dangling_edge():
    g = CausalGraph()
    a, b = g.add_variable("A"), g.add_variable("B")
    a.set_prior(0.3)
    with pytest.raises(ValueError):
        a.causes(b, p_if=1.4, p_if_not=0.1)      # not a probability
    assert len(g.edges()) == 0


# -- 2. the binary guards checked the instrument, not the parent ----------


def test_p_if_is_undefined_when_the_PARENT_is_not_binary():
    """A three-state parent with a two-outcome instrument used to sail through
    and return the middle row as though it were 'given it holds'."""
    g = CausalGraph()
    p = g.add_variable("P", states=("lo", "me", "hi"))
    p.set_prior((0.4, 0.3, 0.3))
    e = p.add_evidence("t", outcomes=(False, True),
                       table=[(0.9, 0.1), (0.5, 0.5), (0.5, 0.5)])
    assert e.is_binary                      # the instrument is binary...
    assert not e.about.is_binary            # ...but the thing it reports on is not
    for attr in ("p_if", "p_if_not", "likelihood_ratio"):
        with pytest.raises(ValueError, match="no single 'given P holds'"):
            getattr(e, attr)


# -- the rest --------------------------------------------------------------


def test_to_text_survives_a_categorical_instrument():
    """to_text is the view you reach for when something is wrong, so it must not
    raise on a graph that is wrong."""
    g = CausalGraph()
    x = g.add_variable("X")
    x.set_prior(0.5)
    x.add_evidence("a", outcomes=("neg", "inc", "pos"),
                   table=[(0.9, 0.08, 0.02), (0.05, 0.15, 0.8)])
    assert "observation of X" in to_text(g)


def test_a_deterministic_instrument_has_an_infinite_ratio_not_a_crash():
    g = CausalGraph()
    y = g.add_variable("Y")
    y.set_prior(0.5)
    y.add_evidence("t", p_if=0.9, p_if_not=0.0)
    assert y.evidence.likelihood_ratio == math.inf
    assert float(y.posterior({y.evidence: True})) == pytest.approx(1.0)


def test_a_bare_string_is_not_a_state_sequence():
    with pytest.raises(TypeError, match="not a string"):
        Variable("S", states="yes")


def test_empty_outcomes_does_not_fall_back_to_binary():
    g = CausalGraph()
    z = g.add_variable("Z")
    z.set_prior(0.5)
    with pytest.raises(ValueError, match="at least two states"):
        z.add_evidence("t", outcomes=(), table=[0.9, 0.1])


def test_a_what_if_can_un_observe_without_touching_the_graph():
    """The consistent completion of the three-state scheme: evidence={v: None}
    means 'and nobody looked at this one'."""
    g = CausalGraph()
    w = g.add_variable("W")
    w.set_prior(0.5)
    wit = w.add_evidence("wit", p_if=0.9, p_if_not=0.2)
    wit.observe(True)

    assert float(w.posterior()) == pytest.approx(0.818181, abs=1e-5)
    assert float(g.posterior(w, {wit: None})) == pytest.approx(0.5)
    assert wit.observed is True          # graph untouched


# -- the bool leak, which ran opposite to what was expected ---------------


def test_numeric_two_state_variables_are_not_binary_by_accident():
    """True == 1 and False == 0, so (0, 1) used to report as binary and inherit
    every boolean convenience while holding numbers."""
    assert Variable("N", states=(0, 1)).is_binary is False
    assert Variable("B").is_binary is True


def test_a_bool_does_not_silently_match_a_numeric_state():
    v = Variable("N", states=(0, 1, 2))
    with pytest.raises(ValueError, match="a bool is only meaningful"):
        v.index(False)
    assert v.index(0) == 0               # the value itself still works
