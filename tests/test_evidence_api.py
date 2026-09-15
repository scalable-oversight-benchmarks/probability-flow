"""Declaring that an observation is possible, and recording what it said.

Two steps, and the observation is three-state. The point of the third state is
that UNOBSERVED is not a synonym for observed-False, so most of these tests are
about keeping those two apart.
"""

import pytest

from probability_flow import UNOBSERVED, CausalGraph, Evidence


def one():
    g = CausalGraph()
    x = g.add_variable("X")
    x.set_prior(0.3)
    w = x.add_evidence("witness", p_if=0.9, p_if_not=0.2)
    return g, x, w


# -- the three states -----------------------------------------------------


def test_declaring_the_possibility_changes_nothing():
    g = CausalGraph()
    x = g.add_variable("X")
    y = g.add_variable("Y")
    x.set_prior(0.3)
    x.causes(y, p_if=0.8, p_if_not=0.2)
    before = {v: v.posterior().p_true for v in (x, y)}

    for i in range(5):
        x.add_evidence(f"w{i}", p_if=0.9, p_if_not=0.1)
        y.add_evidence(f"w{i}", p_if=0.7, p_if_not=0.3)

    for v, was in before.items():
        assert v.posterior().p_true == pytest.approx(was, abs=1e-12)


def test_the_three_states_are_three():
    g, x, w = one()
    assert w.observed is UNOBSERVED and not w.is_observed
    unobserved = x.posterior().p_true

    w.observe(True)
    assert w.observed is True and w.is_observed
    positive = x.posterior().p_true

    w.observe(False)
    assert w.observed is False and w.is_observed
    negative = x.posterior().p_true

    assert negative < unobserved < positive
    assert unobserved == pytest.approx(0.3)


def test_unobserved_is_not_observed_false():
    """The distinction the third state exists for."""
    g, x, w = one()
    w.unobserve()
    nobody_looked = x.posterior().p_true
    w.observe(False)
    witness_said_no = x.posterior().p_true
    assert nobody_looked != pytest.approx(witness_said_no)
    assert witness_said_no < nobody_looked


def test_unobserve_restores_exactly():
    g, x, w = one()
    before = x.posterior().p_true
    w.observe(True)
    w.unobserve()
    assert x.posterior().p_true == pytest.approx(before, abs=1e-15)


def test_unobserved_has_no_truth_value():
    g, x, w = one()
    with pytest.raises(TypeError, match="no truth value on purpose"):
        bool(w.observed)
    assert w.is_observed is False        # the safe spelling works


def test_observe_none_means_unobserve():
    g, x, w = one()
    w.observe(True)
    w.observe(None)
    assert w.observed is UNOBSERVED
    w.observe(True)
    w.observe(UNOBSERVED)
    assert w.observed is UNOBSERVED


# -- the numbers ----------------------------------------------------------


def test_a_positive_observation_applies_the_likelihood_ratio():
    g, x, w = one()
    w.observe(True)
    post = x.posterior().p_true
    assert (post / (1 - post)) / (0.3 / 0.7) == pytest.approx(0.9 / 0.2)
    assert w.likelihood_ratio == pytest.approx(4.5)


def test_a_negative_observation_applies_the_complementary_ratio():
    g, x, w = one()
    w.observe(False)
    post = x.posterior().p_true
    assert (post / (1 - post)) / (0.3 / 0.7) == pytest.approx(0.1 / 0.8)


def test_independent_witnesses_compose():
    g = CausalGraph()
    x = g.add_variable("X")
    x.set_prior(0.2)
    a = x.add_evidence("a", p_if=0.8, p_if_not=0.4)     # LR 2
    b = x.add_evidence("b", p_if=0.9, p_if_not=0.3)     # LR 3
    a.observe(True)
    b.observe(True)
    post = x.posterior().p_true
    assert (post / (1 - post)) / (0.2 / 0.8) == pytest.approx(6.0)


def test_an_observation_propagates_through_the_graph():
    g = CausalGraph()
    x = g.add_variable("X")
    y = g.add_variable("Y")
    x.set_prior(0.3)
    x.causes(y, p_if=0.8, p_if_not=0.2)
    w = x.add_evidence("witness", p_if=0.9, p_if_not=0.2)
    before = y.posterior().p_true
    w.observe(True)
    assert y.posterior().p_true > before


# -- addressing -----------------------------------------------------------


def test_the_node_is_addressable_by_name_after_the_fact():
    g, x, w = one()
    assert g["X:witness"] is w
    assert x.evidence == (w,)
    assert w.about is x
    assert w.label == "witness"


def test_several_observations_are_kept_in_order_and_named_apart():
    g = CausalGraph()
    x = g.add_variable("X")
    x.set_prior(0.5)
    a = x.add_evidence("a", p_if=0.9, p_if_not=0.1)
    b = x.add_evidence("b", p_if=0.8, p_if_not=0.2)
    assert x.evidence == (a, b)
    assert g["X:a"] is a and g["X:b"] is b
    with pytest.raises(ValueError, match="already has an observation labelled"):
        x.add_evidence("a", p_if=0.5, p_if_not=0.5)


def test_an_observation_cannot_cause_anything():
    g, x, w = one()
    z = g.add_variable("Z")
    with pytest.raises(ValueError, match="cannot cause anything"):
        w.causes(z)


# -- interaction with explicit evidence -----------------------------------


def test_explicit_evidence_overrides_the_recorded_state_without_changing_it():
    g, x, w = one()
    w.observe(False)
    whatif = x.posterior({w: True}).p_true
    assert w.observed is False
    w.observe(True)
    assert x.posterior().p_true == pytest.approx(whatif)


def test_marginal_of_an_unobserved_observation_is_still_available():
    """It is dropped from the joint, so it has to be recovered from its parent."""
    g, x, w = one()
    assert w.posterior().p_true == pytest.approx(0.3 * 0.9 + 0.7 * 0.2)

    from probability_flow import marginals
    assert marginals(g)[w].p_true == pytest.approx(0.41)


def test_dropping_unobserved_nodes_is_exact_not_an_approximation():
    """The same graph with the node forced into the joint must agree."""
    g = CausalGraph()
    x = g.add_variable("X")
    y = g.add_variable("Y")
    x.set_prior(0.3)
    x.causes(y, p_if=0.8, p_if_not=0.2)
    w = x.add_evidence("witness", p_if=0.9, p_if_not=0.2)

    from probability_flow.inference import _enumerate
    _, totals, total, dropped = _enumerate(g, None)
    assert dropped == (w,)

    # force it in by observing both ways and recombining by the law of total
    # probability: P(X) = sum_s P(X | w=s) P(w=s)
    p_w = w.posterior().p_true
    recombined = (x.posterior({w: True}).p_true * p_w
                  + x.posterior({w: False}).p_true * (1 - p_w))
    assert recombined == pytest.approx(x.posterior().p_true, abs=1e-12)


def test_declared_possibilities_do_not_consume_the_enumeration_budget():
    g = CausalGraph()
    core = [g.add_variable(f"V{i}") for i in range(14)]
    for v in core:
        v.set_prior(0.5)
        for j in range(5):
            v.add_evidence(f"w{j}", p_if=0.9, p_if_not=0.1)
    assert len(g) == 84
    core[0].posterior()          # 2**14 enumerated, not 2**84


def test_an_evidence_node_is_a_variable_but_knows_it_is_one():
    g, x, w = one()
    assert isinstance(w, Evidence)
    assert "unobserved" in repr(w)
    w.observe(True)
    assert "observed True" in repr(w)
