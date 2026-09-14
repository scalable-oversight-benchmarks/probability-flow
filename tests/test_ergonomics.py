"""The variable-level spellings, and the CPT builder."""

import pytest

from probability_flow import BINARY, CPT, CausalGraph, Variable


def alarm_via_cpt():
    g = CausalGraph("alarm")
    b = g.add_variable("Burglary")
    q = g.add_variable("Earthquake")
    a = g.add_variable("Alarm")
    b.causes(a)
    q.causes(a)
    b.set_prior(0.001)
    q.set_prior(0.002)
    a.set_cpd(CPT()
              .when({b: True, q: True}, 0.950)
              .when({b: True, q: False}, 0.940)
              .when({b: False, q: True}, 0.290)
              .otherwise(0.001))
    return g, b, q, a


def test_binary_states_are_python_bools():
    assert BINARY == (False, True)
    assert Variable("X").states == (False, True)


def test_the_three_spellings_agree():
    g, b, q, a = alarm_via_cpt()
    from_cpt = b.posterior({a: True}).p_true

    g2 = CausalGraph()
    b2, q2, a2 = (g2.add_variable(n) for n in ("B", "Q", "A"))
    b2.causes(a2)
    q2.causes(a2)
    b2.set_prior(0.001)
    q2.set_prior(0.002)
    g2.set_cpd(a2, {(True, True): 0.950, (True, False): 0.940,
                    (False, True): 0.290, (False, False): 0.001})
    positional = b2.posterior({a2: True}).p_true

    g3 = CausalGraph()
    b3, q3, a3 = (g3.add_variable(n) for n in ("B", "Q", "A"))
    b3.causes(a3)
    q3.causes(a3)
    b3.set_prior(0.001)
    q3.set_prior(0.002)
    a3.set_cpd([({b3: True, q3: True}, 0.950),
                ({b3: True, q3: False}, 0.940),
                ({b3: False, q3: True}, 0.290),
                ({b3: False, q3: False}, 0.001)])
    pairs = b3.posterior({a3: True}).p_true

    assert from_cpt == positional == pairs == pytest.approx(0.3736, abs=5e-5)


def test_causes_returns_the_effect_so_chains_read_forward():
    g = CausalGraph()
    a, b, c = (g.add_variable(n) for n in "ABC")
    assert a.causes(b) is b
    b.causes(c)
    assert a.children == (b,)
    assert c.parents == (b,)


def test_causes_with_strengths_sets_a_single_parent_cpd():
    g = CausalGraph()
    rain = g.add_variable("Rain")
    wet = g.add_variable("Wet")
    rain.set_prior(0.3)
    rain.causes(wet, p_if=0.95, p_if_not=0.01)
    assert wet.cpd.distribution((1,)) == pytest.approx((0.05, 0.95))
    assert rain.posterior({wet: True}).p_true == pytest.approx(
        0.3 * 0.95 / (0.3 * 0.95 + 0.7 * 0.01)
    )


def test_causes_with_strengths_refuses_a_second_cause():
    g = CausalGraph()
    a, b, c = (g.add_variable(n) for n in "ABC")
    a.causes(c)
    with pytest.raises(ValueError, match="also caused by"):
        b.causes(c, p_if=0.9, p_if_not=0.1)


def test_causes_wants_both_strengths_or_neither():
    g = CausalGraph()
    a, b = g.add_variable("A"), g.add_variable("B")
    with pytest.raises(ValueError, match="both p_if and p_if_not"):
        a.causes(b, p_if=0.9)


def test_cpt_rejects_a_condition_on_a_non_cause():
    g = CausalGraph()
    a, b, c = (g.add_variable(n) for n in "ABC")
    a.causes(c)
    with pytest.raises(ValueError, match="not among its causes"):
        c.set_cpd(CPT().when({a: True, b: True}, 0.9).otherwise(0.1))


def test_cpt_rejects_an_underspecified_condition():
    g, b, q, a = alarm_via_cpt()
    g2 = CausalGraph()
    b2, q2, a2 = (g2.add_variable(n) for n in ("B", "Q", "A"))
    b2.causes(a2)
    q2.causes(a2)
    with pytest.raises(ValueError, match="does not say what"):
        a2.set_cpd(CPT().when({b2: True}, 0.9).otherwise(0.1))


def test_cpt_rejects_two_rows_for_the_same_condition():
    g = CausalGraph()
    a, b = g.add_variable("A"), g.add_variable("B")
    a.causes(b)
    with pytest.raises(ValueError, match="two rows both describe"):
        b.set_cpd(CPT().when({a: True}, 0.9).when({a: True}, 0.8).otherwise(0.1))


def test_cpt_without_otherwise_must_cover_every_row():
    g = CausalGraph()
    a, b = g.add_variable("A"), g.add_variable("B")
    a.causes(b)
    with pytest.raises(ValueError, match="missing 1 row"):
        b.set_cpd(CPT().when({a: True}, 0.9))


def test_otherwise_must_come_last():
    with pytest.raises(ValueError, match="must come last"):
        CPT().otherwise(0.1).when({}, 0.9)


def test_a_variable_belongs_to_one_graph():
    g1, g2 = CausalGraph(), CausalGraph()
    v = g1.add_variable("X")
    with pytest.raises(ValueError, match="already belongs to another graph"):
        g2.add(v)


def test_unbound_variable_says_so():
    v = Variable("X")
    with pytest.raises(ValueError, match="not been added to a graph"):
        v.set_prior(0.5)
