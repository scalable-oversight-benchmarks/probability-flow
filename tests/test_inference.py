import math

import pytest

from probability_flow import CausalGraph, marginals, posterior


def alarm():
    """Pearl's alarm network. Textbook P(Burglary | Alarm) = 0.3736."""
    g = CausalGraph("alarm")
    b = g.add_variable("Burglary")
    q = g.add_variable("Earthquake")
    a = g.add_variable("Alarm")
    g.add_edge(b, a)
    g.add_edge(q, a)
    g.set_prior(b, 0.001)
    g.set_prior(q, 0.002)
    g.set_cpd(a, {
        (False, False): 0.001,
        (False, True): 0.290,
        (True, False): 0.940,
        (True, True): 0.950,
    })
    return g, b, q, a


def test_matches_the_textbook_alarm_value():
    g, b, q, a = alarm()
    assert posterior(g, b, {a: True}).p_true == pytest.approx(0.3736, abs=5e-5)


def test_prior_is_recovered_with_no_evidence():
    g, b, q, a = alarm()
    assert posterior(g, b).p_true == pytest.approx(0.001)


def test_explaining_away():
    """A confirmed earthquake should explain the alarm and lower the burglary."""
    g, b, q, a = alarm()
    alone = posterior(g, b, {a: True}).p_true
    with_quake = posterior(g, b, {a: True, q: True}).p_true
    assert with_quake < alone


def test_evidence_on_a_descendant_moves_an_ancestor():
    """The direction of the arrow must not matter to the arithmetic."""
    g = CausalGraph()
    cause = g.add_variable("Cause")
    effect = g.add_variable("Effect")
    g.add_edge(cause, effect)
    g.set_prior(cause, 0.4)
    g.set_cpd(effect, {(False,): 0.1, (True,): 0.8})

    assert posterior(g, cause).p_true == pytest.approx(0.4)
    up = posterior(g, cause, {effect: True}).p_true
    assert up > 0.4
    # Bayes by hand: .4*.8 / (.4*.8 + .6*.1)
    assert up == pytest.approx(0.32 / (0.32 + 0.06))


def test_observed_variable_is_a_point_mass():
    g, b, q, a = alarm()
    assert posterior(g, a, {a: True}).p_true == pytest.approx(1.0)


def test_marginals_agree_with_posterior_for_every_variable():
    g, b, q, a = alarm()
    ev = {a: True}
    every = marginals(g, ev)
    for v in g.variables:
        assert every[v].probabilities == pytest.approx(
            posterior(g, v, ev).probabilities
        )


def test_marginals_sum_to_one():
    g, b, q, a = alarm()
    for d in marginals(g).values():
        assert sum(d.probabilities) == pytest.approx(1.0)


def test_d_separation_shows_up_as_independence():
    """Two causes of a common effect are independent until it is observed."""
    g, b, q, a = alarm()
    assert posterior(g, q).p_true == pytest.approx(
        posterior(g, q, {b: True}).p_true
    )
    assert posterior(g, q, {a: True}).p_true != pytest.approx(
        posterior(g, q, {a: True, b: True}).p_true
    )


def test_chain_screens_off():
    """A -> B -> C: observing B makes C independent of A."""
    g = CausalGraph()
    a, b, c = (g.add_variable(n) for n in "ABC")
    g.add_edge(a, b)
    g.add_edge(b, c)
    g.set_prior(a, 0.3)
    g.set_cpd(b, {(False,): 0.2, (True,): 0.9})
    g.set_cpd(c, {(False,): 0.1, (True,): 0.7})
    assert posterior(g, c, {b: True}).p_true == pytest.approx(
        posterior(g, c, {b: True, a: True}).p_true
    )


def test_multi_state_variables():
    g = CausalGraph()
    sev = g.add_variable("Severity", states=("none", "mild", "severe"))
    call = g.add_variable("Call")
    g.add_edge(sev, call)
    g.set_prior(sev, (0.5, 0.3, 0.2))
    g.set_cpd(call, {("none",): 0.01, ("mild",): 0.4, ("severe",): 0.95})
    d = posterior(g, sev, {call: True})
    assert sum(d.probabilities) == pytest.approx(1.0)
    assert d.p("severe") > d.p("none")


def test_impossible_evidence_is_refused():
    g = CausalGraph()
    a, b = g.add_variable("A"), g.add_variable("B")
    g.add_edge(a, b)
    g.set_prior(a, 0.5)
    g.set_cpd(b, {(False,): 0.0, (True,): 0.0})
    with pytest.raises(ValueError, match="probability zero"):
        posterior(g, a, {b: True})


def test_incomplete_graph_is_refused():
    g = CausalGraph()
    a = g.add_variable("A")
    with pytest.raises(ValueError, match="still need a CPD"):
        posterior(g, a)


def test_enumeration_refuses_graphs_it_cannot_size():
    g = CausalGraph()
    for i in range(23):
        v = g.add_variable(f"V{i}")
        g.set_prior(v, 0.5)
    with pytest.raises(ValueError, match="joint states"):
        posterior(g, g["V0"])


def test_results_report_exactness():
    g, b, q, a = alarm()
    assert posterior(g, b, {a: True}).is_exact is True


def test_distribution_accessors():
    g, b, q, a = alarm()
    d = posterior(g, b, {a: True})
    assert d.p(True) == d.p_true == d.p(1)
    assert math.isclose(sum(d.as_dict().values()), 1.0)


def test_float_of_a_binary_distribution_is_p_true():
    g, b, q, a = alarm()
    d = posterior(g, b, {a: True})
    assert float(d) == d.p_true


def test_float_of_a_multi_state_distribution_raises():
    g = CausalGraph()
    sev = g.add_variable("Severity", states=("none", "mild", "severe"))
    sev.set_prior((0.5, 0.3, 0.2))
    with pytest.raises(TypeError, match="no single probability"):
        float(sev.posterior())


def test_graph_level_posterior_and_marginals():
    g, b, q, a = alarm()
    assert g.posterior(b, {a: True}).p_true == posterior(g, b, {a: True}).p_true
    assert set(g.marginals()) == set(g.variables)
