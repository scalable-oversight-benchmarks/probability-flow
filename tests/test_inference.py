import math

import pytest

from probability_flow import CausalGraph


def alarm():
    """Pearl's alarm network. Textbook P(Burglary | Alarm) = 0.3736."""
    g = CausalGraph("alarm")
    b = g.add_variable("Burglary")
    q = g.add_variable("Earthquake")
    a = g.add_variable("Alarm")
    g.add_edge(b, a)
    g.add_edge(q, a)
    b.set_prior(0.001)
    q.set_prior(0.002)
    a.set_cpd({
        (False, False): 0.001,
        (False, True): 0.290,
        (True, False): 0.940,
        (True, True): 0.950,
    })
    return g, b, q, a


def test_matches_the_textbook_alarm_value():
    g, b, q, a = alarm()
    assert b.posterior({a: True}).p_true == pytest.approx(0.3736, abs=5e-5)


def test_prior_is_recovered_with_no_evidence():
    g, b, q, a = alarm()
    assert b.posterior().p_true == pytest.approx(0.001)


def test_explaining_away():
    """A confirmed earthquake should explain the alarm and lower the burglary."""
    g, b, q, a = alarm()
    alone = b.posterior({a: True}).p_true
    with_quake = b.posterior({a: True, q: True}).p_true
    assert with_quake < alone


def test_evidence_on_a_descendant_moves_an_ancestor():
    """The direction of the arrow must not matter to the arithmetic."""
    g = CausalGraph()
    cause = g.add_variable("Cause")
    effect = g.add_variable("Effect")
    g.add_edge(cause, effect)
    cause.set_prior(0.4)
    effect.set_cpd({(False,): 0.1, (True,): 0.8})

    assert cause.posterior().p_true == pytest.approx(0.4)
    up = cause.posterior({effect: True}).p_true
    assert up > 0.4
    # Bayes by hand: .4*.8 / (.4*.8 + .6*.1)
    assert up == pytest.approx(0.32 / (0.32 + 0.06))


def test_observed_variable_is_a_point_mass():
    g, b, q, a = alarm()
    assert a.posterior({a: True}).p_true == pytest.approx(1.0)


def test_marginals_agree_with_posterior_for_every_variable():
    g, b, q, a = alarm()
    ev = {a: True}
    every = g.marginals(ev)
    for v in g.variables:
        assert every[v].probabilities == pytest.approx(
            v.posterior(ev).probabilities
        )


def test_marginals_sum_to_one():
    g, b, q, a = alarm()
    for d in g.marginals().values():
        assert sum(d.probabilities) == pytest.approx(1.0)


def test_d_separation_shows_up_as_independence():
    """Two causes of a common effect are independent until it is observed."""
    g, b, q, a = alarm()
    assert q.posterior().p_true == pytest.approx(
        q.posterior({b: True}).p_true
    )
    assert q.posterior({a: True}).p_true != pytest.approx(
        q.posterior({a: True, b: True}).p_true
    )


def test_chain_screens_off():
    """A -> B -> C: observing B makes C independent of A."""
    g = CausalGraph()
    a, b, c = (g.add_variable(n) for n in "ABC")
    g.add_edge(a, b)
    g.add_edge(b, c)
    a.set_prior(0.3)
    b.set_cpd({(False,): 0.2, (True,): 0.9})
    c.set_cpd({(False,): 0.1, (True,): 0.7})
    assert c.posterior({b: True}).p_true == pytest.approx(
        c.posterior({b: True, a: True}).p_true
    )


def test_multi_state_variables():
    g = CausalGraph()
    sev = g.add_variable("Severity", states=("none", "mild", "severe"))
    call = g.add_variable("Call")
    g.add_edge(sev, call)
    sev.set_prior((0.5, 0.3, 0.2))
    call.set_cpd({("none",): 0.01, ("mild",): 0.4, ("severe",): 0.95})
    d = sev.posterior({call: True})
    assert sum(d.probabilities) == pytest.approx(1.0)
    assert d.p("severe") > d.p("none")


def test_impossible_evidence_is_refused():
    g = CausalGraph()
    a, b = g.add_variable("A"), g.add_variable("B")
    g.add_edge(a, b)
    a.set_prior(0.5)
    b.set_cpd({(False,): 0.0, (True,): 0.0})
    with pytest.raises(ValueError, match="probability zero"):
        a.posterior({b: True})


def test_incomplete_graph_is_refused():
    g = CausalGraph()
    a = g.add_variable("A")
    with pytest.raises(ValueError, match="still need a CPD"):
        a.posterior()


def test_enumeration_refuses_graphs_it_cannot_size():
    g = CausalGraph()
    for i in range(23):
        v = g.add_variable(f"V{i}")
        v.set_prior(0.5)
    with pytest.raises(ValueError, match="joint states"):
        g.by_name("V0").posterior(engine="enumeration")


def test_the_ceiling_counts_free_variables_and_not_observed_ones():
    """The guard used to multiply over every variable and then pin the observed
    ones a line later, so it measured a quantity nothing computed. A 23-node
    chain with 18 observed was refused quoting 8,388,608 states; the real cost is
    2**5 = 32 rows. Always an over-estimate, so nothing that worked could break."""
    g = CausalGraph("chain")
    previous = None
    for i in range(23):
        v = g.add_variable(f"V{i}")
        if previous is None:
            v.set_prior(0.3)
        else:
            previous.causes(v)
            v.set_cpd({(False,): 0.2, (True,): 0.8})
        previous = v

    every = list(g.variables)
    assert 0.0 < every[-1].posterior(
        {v: True for v in every[:18]}, engine="enumeration").p_true < 1.0

    # and it still refuses when they really are free
    with pytest.raises(ValueError, match="23 unobserved variables"):
        every[-1].posterior(engine="enumeration")

    # the message says what to do about it
    with pytest.raises(ValueError, match="Observing more of them shrinks it"):
        every[-1].posterior(engine="enumeration")


def test_results_report_exactness():
    g, b, q, a = alarm()
    assert b.posterior({a: True}).is_exact is True


def test_distribution_accessors():
    g, b, q, a = alarm()
    d = b.posterior({a: True})
    assert d.p(True) == d.p_true
    assert math.isclose(sum(d.as_dict().values()), 1.0)


def test_float_of_a_binary_distribution_is_p_true():
    g, b, q, a = alarm()
    d = b.posterior({a: True})
    assert float(d) == d.p_true


def test_float_of_a_multi_state_distribution_raises():
    g = CausalGraph()
    sev = g.add_variable("Severity", states=("none", "mild", "severe"))
    sev.set_prior((0.5, 0.3, 0.2))
    with pytest.raises(TypeError, match="no single probability"):
        float(sev.posterior())


def test_graph_level_posterior_and_marginals():
    g, b, q, a = alarm()
    assert b.posterior({a: True}).p_true == b.posterior({a: True}).p_true
    assert set(g.marginals()) == set(g.variables)
