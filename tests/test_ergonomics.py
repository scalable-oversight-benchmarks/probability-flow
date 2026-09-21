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


# -- the ordered causes= / table= form ------------------------------------


def test_table_form_matches_the_other_spellings():
    g = CausalGraph()
    b, q, a = (g.add_variable(n) for n in ("B", "Q", "A"))
    b.causes(a)
    q.causes(a)
    b.set_prior(0.001)
    q.set_prior(0.002)
    a.set_cpd(CPT(causes=[b, q], table=[[0.001, 0.290],
                                        [0.940, 0.950]]))
    assert b.posterior({a: True}).p_true == pytest.approx(0.3736, abs=5e-5)


def test_naming_the_causes_makes_edge_order_irrelevant():
    """The table is permuted into the graph's parent order, so the order the
    edges happened to be added in cannot change the answer."""
    def build(transposed):
        g = CausalGraph()
        b, q, a = (g.add_variable(n) for n in ("B", "Q", "A"))
        b.causes(a)
        q.causes(a)          # parent order is always (b, q)
        b.set_prior(0.001)
        q.set_prior(0.002)
        if transposed:
            a.set_cpd(CPT(causes=[q, b], table=[[0.001, 0.940],
                                                [0.290, 0.950]]))
        else:
            a.set_cpd(CPT(causes=[b, q], table=[[0.001, 0.290],
                                                [0.940, 0.950]]))
        return b.posterior({a: True}).p_true

    assert build(False) == build(True)


def test_table_form_with_no_causes_is_a_prior():
    g = CausalGraph()
    x = g.add_variable("X")
    x.set_cpd(CPT(causes=[], table=0.25))
    assert x.posterior().p_true == pytest.approx(0.25)


def test_table_form_with_a_multi_state_child():
    """Nesting depth is fixed by the number of causes, so a leaf may itself be
    a distribution without being mistaken for another level."""
    g = CausalGraph()
    switch = g.add_variable("Switch")
    light = g.add_variable("Light", states=("off", "dim", "bright"))
    switch.causes(light)
    switch.set_prior(0.5)
    light.set_cpd(CPT(causes=[switch], table=[(0.9, 0.08, 0.02),
                                              (0.05, 0.15, 0.80)]))
    d = light.posterior({switch: True})
    assert d.p("bright") == pytest.approx(0.80)


def test_table_form_with_a_multi_state_cause():
    g = CausalGraph()
    sev = g.add_variable("Severity", states=("none", "mild", "severe"))
    call = g.add_variable("Call")
    sev.causes(call)
    sev.set_prior((0.5, 0.3, 0.2))
    call.set_cpd(CPT(causes=[sev], table=[0.01, 0.4, 0.95]))
    assert sev.posterior({call: True}).p("severe") > 0.5


def test_table_form_checks_the_causes_it_was_given():
    g = CausalGraph()
    b, q, a, d = (g.add_variable(n) for n in ("B", "Q", "A", "D"))
    b.causes(a)
    q.causes(a)
    with pytest.raises(ValueError, match="'D' is not a cause; 'Q' is missing"):
        a.set_cpd(CPT(causes=[b, d], table=[[0.1, 0.2], [0.3, 0.4]]))
    with pytest.raises(ValueError, match="'Q' is missing"):
        a.set_cpd(CPT(causes=[b], table=[0.1, 0.2]))


def test_table_form_checks_its_shape():
    g = CausalGraph()
    b, q, a = (g.add_variable(n) for n in ("B", "Q", "A"))
    b.causes(a)
    q.causes(a)
    with pytest.raises(ValueError, match="has 1 entry, but 'Q' has 2 states"):
        a.set_cpd(CPT(causes=[b, q], table=[[0.1, 0.2], [0.3]]))
    with pytest.raises(ValueError, match="1 more level of nesting was expected"):
        a.set_cpd(CPT(causes=[b, q], table=[0.1, 0.2]))


def test_table_and_when_are_not_mixed():
    g = CausalGraph()
    b, a = g.add_variable("B"), g.add_variable("A")
    b.causes(a)
    with pytest.raises(ValueError, match="two ways of saying the same thing"):
        CPT(causes=[b], table=[0.1, 0.2]).when({b: True}, 0.5)
    with pytest.raises(ValueError, match="needs both"):
        CPT(table=[0.1, 0.2])
    with pytest.raises(ValueError, match="same cause twice"):
        CPT(causes=[b, b], table=[[0.1, 0.2], [0.3, 0.4]])


def test_the_two_causes_error_is_the_one_you_actually_meet():
    """The informative message used to be unreachable: adding the second
    shorthand edge hit the structure-before-parameters guard first."""
    g = CausalGraph()
    rain, spr, wet = (g.add_variable(n) for n in ("rain", "sprinkler", "wet"))
    rain.set_prior(0.2)
    spr.set_prior(0.4)
    rain.causes(wet, p_if=0.8, p_if_not=0.05)
    with pytest.raises(ValueError, match="Two causes need a rule for how they combine"):
        spr.causes(wet, p_if=0.9, p_if_not=0.05)
