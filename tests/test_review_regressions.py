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
    """The consistent completion of the three-state scheme: observations={v: None}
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


# -- the ruling: positions are not an input ------------------------------


def test_a_position_is_never_an_accepted_input():
    """`when({dose: 1})` and `posterior({dose: 1})` used to mean "the state at
    position 1", i.e. dose=20, silently. Now they name the states and raise."""
    from probability_flow import CPT

    g = CausalGraph()
    dose = g.add_variable("Dose", states=(10, 20, 30))
    dose.set_prior((0.5, 0.3, 0.2))
    eff = g.add_variable("Eff")
    dose.causes(eff)
    eff.set_cpd(CPT(causes=[dose], table=[0.1, 0.4, 0.8]))

    assert float(g.posterior(eff, {dose: 20})) == pytest.approx(0.4)
    with pytest.raises(KeyError, match="never by position"):
        g.posterior(eff, {dose: 1})
    with pytest.raises(KeyError, match="never by position"):
        eff.set_cpd(CPT().when({dose: 1}, 0.5).otherwise(0.2))


def test_integer_states_are_still_legal():
    """The ban that was considered and rejected: dose levels, counts and grades
    stay expressible. Forbidding the POSITION removed the ambiguity instead."""
    dose = Variable("Dose", states=(10, 20, 30))
    assert dose.index(10) == 0 and dose.index(30) == 2

    grade = Variable("Grade", states=(1, 2, 3, 4, 5))
    assert grade.index(3) == 2           # the value 3, not the 4th position


def test_as_table_survives_without_the_positional_fallback():
    """CPD.rows() yields INDEX tuples while Table() reads keys as VALUES, so
    as_table() on a non-Table CPD only worked while a position was accepted."""
    from tests.test_cpd_identity import Doubling

    child, a, b = Variable("C"), Variable("A"), Variable("B")
    cpd = Doubling(child, (a, b), 0.8)
    table = cpd.as_table()
    for assignment, dist in cpd.rows():
        assert table.distribution(assignment) == pytest.approx(dist)


# -- the work order: naming, and the remaining reviewer items -------------


def test_the_query_keyword_is_observations_with_no_alias():
    """`observe` is the verb throughout and `evidence` is the noun for the Pearl
    channel, so the keyword that takes observed states is `observations`. No
    alias, deliberately -- one would put both words back in the API."""
    g = CausalGraph()
    x = g.add_variable("X")
    x.set_prior(0.5)
    e = x.add_evidence("a", p_if=0.9, p_if_not=0.1)

    assert float(g.posterior(x, observations={e: True})) == pytest.approx(0.9)
    assert float(x.posterior(observations={e: False})) == pytest.approx(0.1)
    assert set(g.marginals(observations={e: True})) == set(g.variables)
    assert "observed" in to_text(g, observations={e: True})

    with pytest.raises(TypeError, match="unexpected keyword argument 'evidence'"):
        x.posterior(evidence={e: True})


def test_the_handle_and_its_spellings_are_unchanged():
    """Only the keyword moved. The channel keeps the Pearl noun."""
    g = CausalGraph()
    x = g.add_variable("X")
    x.set_prior(0.5)
    e = x.add_evidence("a", p_if=0.9, p_if_not=0.1)
    assert x.evidence is e and x.has_evidence and e.name == "X:a"


def test_a_prior_on_a_categorical_variable_explains_itself():
    """It used to fail in CPD jargon: 'row () is a single number'."""
    g = CausalGraph()
    s = g.add_variable("Sev", states=("low", "med", "high"))
    with pytest.raises(ValueError, match="one probability per state"):
        s.set_prior(0.3)
    s.set_prior((0.5, 0.3, 0.2))          # and the right thing works


def test_an_evidence_node_cannot_be_added_by_hand():
    """The one-per-variable rule is a modelling constraint, so it is enforced
    structurally rather than left to whoever reads the docstring."""
    from probability_flow.evidence import Evidence

    g = CausalGraph()
    y = g.add_variable("Y")
    y.set_prior(0.5)
    y.add_evidence("a", p_if=0.9, p_if_not=0.1)
    with pytest.raises(ValueError, match="add it with Y.add_evidence"):
        g.add(Evidence(y, "b", "Y:b"))
    assert y.evidence.label == "a"


def test_any_falsy_outcome_breaks_the_truthiness_test_not_just_False():
    """Which is why is_observed exists and why the docs no longer single out
    False."""
    g = CausalGraph()
    x = g.add_variable("X")
    x.set_prior(0.5)
    e = x.add_evidence("t", outcomes=(0, 1), table=[(0.9, 0.1), (0.2, 0.8)])
    e.observe(0)
    assert e.is_observed and not e.observed      # a real observation, falsy
    e.observe(None)
    assert not e.is_observed and not e.observed  # and nobody looked, also falsy


# -- second review, HIGH: the mutation leak that was NOT closed ----------


def test_add_evidence_on_an_evidence_node_leaves_the_graph_untouched():
    """The guard that refuses this lived in add_edge, which runs AFTER the node
    is inserted -- so the failure left an orphan behind, permanently, with no
    removal API. Reported as closed by me; it was not. Checked here by full
    state comparison rather than by the error alone."""
    g = CausalGraph()
    z = g.add_variable("z")
    z.set_prior(0.5)
    w = z.add_evidence("witness", p_if=0.9, p_if_not=0.1)

    before = ([n.name for n in g.variables], len(g.edges()))
    with pytest.raises(ValueError, match="cannot carry one of its own"):
        w.add_evidence("meta", p_if=0.8, p_if_not=0.2)

    assert ([n.name for n in g.variables], len(g.edges())) == before
    g.check()
    assert float(z.posterior()) == pytest.approx(0.5)

    w.observe(True)
    assert float(z.posterior()) == pytest.approx(0.9)


def test_the_leaf_rule_is_stated_where_the_caller_can_act_on_it():
    """The message has to say what to do instead, because the reach is
    plausible: uncertainty about an instrument is a real thing to model."""
    g = CausalGraph()
    z = g.add_variable("z")
    z.set_prior(0.5)
    w = z.add_evidence("witness", p_if=0.9, p_if_not=0.1)
    with pytest.raises(ValueError, match="new explicit variable"):
        w.add_evidence("meta", p_if=0.8, p_if_not=0.2)


# -- second review, MEDIUM: the display must not contradict the semantics --


def _line(text, name):
    return next(ln.strip() for ln in text.splitlines() if ln.strip().startswith(name))


def clinic_with_detector():
    g = CausalGraph()
    x = g.add_variable("X")
    x.set_prior(0.5)
    f = g.add_variable("F")
    x.causes(f, p_if=0.8, p_if_not=0.2)
    e = x.add_evidence("det", p_if=0.9, p_if_not=0.1)
    e.observe(True)
    return g, x, f, e


def test_a_none_override_displays_as_unobserved():
    """to_text printed [observed] for a {v: None} entry while inference treated
    it as unobserved -- the display contradicting the exact semantics the
    feature was added to provide."""
    g, x, f, e = clinic_with_detector()
    text = to_text(g, observations={e: None})
    assert "unobserved" in _line(text, "X:det")
    assert float(g.posterior(x, observations={e: None})) == pytest.approx(0.5)


def test_a_plainly_observed_variable_is_marked():
    """It got no marker at all, despite the printed beliefs being conditioned
    on it."""
    g, x, f, e = clinic_with_detector()
    f.observe(True)
    assert "[observed True]" in _line(to_text(g), "F")
    assert float(x.posterior()) == pytest.approx(0.973, abs=1e-3)


def test_the_note_reports_the_state_in_force_not_the_recorded_one():
    """A third, separate divergence: _evidence_note read v.observed directly,
    so a per-query override never reached it."""
    g, x, f, e = clinic_with_detector()
    assert "observed False" in _line(to_text(g, observations={e: False}), "X:det")
    assert e.observed is True          # the graph is untouched


def test_display_and_inference_share_one_derivation():
    """The guarantee, rather than three agreeing implementations: viz derives
    its marked set from inference._observations."""
    from probability_flow.inference import _observations
    from probability_flow.viz import _observed_states

    g, x, f, e = clinic_with_detector()
    f.observe(True)
    for obs in ({}, {e: None}, {e: False}, {f: None}, {e: False, f: None}):
        assert set(_observed_states(g, obs)) == set(_observations(g, obs))


# -- second review, LOW and judgement items ------------------------------


def test_the_evidence_guard_cannot_be_bypassed_positionally():
    """It was a private keyword argument on a public signature, so add(ev, True)
    defeated it -- and left an orphan, which is the same mutation-leak class the
    guard exists to prevent. There is now no flag to pass."""
    import inspect

    from probability_flow.evidence import Evidence

    assert "_from_add_evidence" not in str(inspect.signature(CausalGraph.add))

    g = CausalGraph()
    y = g.add_variable("Y")
    y.set_prior(0.5)
    y.add_evidence("a", p_if=0.9, p_if_not=0.1)
    before = [n.name for n in g.variables]
    with pytest.raises(TypeError):
        g.add(Evidence(y, "c", "Y:c"), True)
    assert [n.name for n in g.variables] == before


def test_otherwise_on_a_table_form_is_refused_not_ignored():
    """when() raised; otherwise() was accepted and silently dropped."""
    from probability_flow import CPT

    g = CausalGraph()
    a, b = g.add_variable("A"), g.add_variable("B")
    a.causes(b)
    with pytest.raises(ValueError, match="nothing for otherwise"):
        b.set_cpd(CPT(causes=[a], table=[0.1, 0.9]).otherwise(0.5))


def test_a_repeated_causes_says_what_to_do_instead():
    g = CausalGraph()
    a, b = g.add_variable("A"), g.add_variable("B")
    a.set_prior(0.3)
    a.causes(b)
    with pytest.raises(ValueError, match="only creates the edge and its CPD together"):
        a.causes(b, p_if=0.8, p_if_not=0.2)


def test_duplicate_states_explains_the_bool_collision():
    """(True, 1) is a duplicate by ==, which is surprising given that lookups
    treat bools and numbers as distinct."""
    with pytest.raises(ValueError, match="True == 1"):
        Variable("X", states=(True, 1))


def test_a_ready_made_cpd_is_permuted_rather_than_refused():
    """This test used to assert the opposite, and the opposite was wrong.

    A ready-made CPD naming its parents in a different order used to raise,
    on the reasoning that only `CPT(causes=..., table=...)` names its own order.
    But every CPD class here names its own parents, and parent order is now the
    graph's (variable position) rather than edge-insertion order -- so matching
    it by hand would be a puzzle with no answer in the model. It is permuted.
    """
    from probability_flow import Table

    g = CausalGraph()
    x, y, z = (g.add_variable(n) for n in "XYZ")
    x.causes(z)
    y.causes(z)
    rows = {(True, True): 0.9, (True, False): 0.5,
            (False, True): 0.5, (False, False): 0.1}

    g.set_cpd(z, Table(z, [y, x], rows))               # reversed
    got = dict(g.cpd(z).rows())
    assert g.parents(z) == (x, y)
    assert got[(1, 0)] == pytest.approx((0.5, 0.5))     # x=True, y=False
    assert got[(0, 1)] == pytest.approx((0.5, 0.5))
    assert got[(1, 1)] == pytest.approx((0.1, 0.9))
    assert got[(0, 0)] == pytest.approx((0.9, 0.1))


def test_a_cpd_over_the_wrong_parents_is_still_refused():
    """Permuting is not the same as accepting anything."""
    from probability_flow import Table

    g = CausalGraph()
    x, y, z = (g.add_variable(n) for n in "XYZ")
    x.causes(z)
    rows = {(True, True): 0.9, (True, False): 0.5,
            (False, True): 0.5, (False, False): 0.1}
    with pytest.raises(ValueError, match="condition on exactly the variable's parents"):
        g.set_cpd(z, Table(z, [x, y], rows))


# -- second review of the storage question: a live underflow bug ---------


def _independent_observations(n, prior=1e-30):
    """n variables each ~100 bits surprising, and a query independent of them."""
    g = CausalGraph()
    watched = []
    for i in range(n):
        v = g.add_variable(f"V{i}")
        v.set_prior(prior)
        watched.append(v)
    q = g.add_variable("Q")
    q.set_prior(0.4)
    return g, q, {v: True for v in watched}


@pytest.mark.parametrize("n", [10, 11, 12, 15, 20])
def test_many_surprising_observations_do_not_underflow(n):
    """Eleven simultaneous ~100-bit-surprising observations took the joint
    product below 2**-1074, so it became exactly 0.0 and the engine reported
    "the evidence has probability zero" -- which was false. Ten were fine and
    eleven raised.

    ASSERTS THE POSTERIOR, NOT THE ABSENCE OF THE ERROR. A clamp would stop the
    exception and still give a wrong number; only checking the value catches
    that. Q is independent of every observation, so the answer is its prior.
    """
    g, q, obs = _independent_observations(n)
    assert float(g.posterior(q, observations=obs)) == pytest.approx(0.4)


def test_surprising_observations_that_bear_on_the_query_are_still_right():
    """The same depth, but where the evidence actually moves the answer -- so
    the test cannot pass by ignoring the observations."""
    g = CausalGraph()
    c = g.add_variable("C")
    c.set_prior(0.5)
    kids = []
    for i in range(11):
        k = g.add_variable(f"K{i}")
        c.causes(k, p_if=1e-28, p_if_not=1e-32)
        kids.append(k)

    odds = 1.0 * (1e-28 / 1e-32) ** 11          # hand Bayes
    expected = odds / (1 + odds)
    got = float(g.posterior(c, observations={k: True for k in kids}))
    assert got == pytest.approx(expected)


def test_a_genuine_zero_evidence_case_still_raises():
    """The fix must not turn a real impossibility into a number."""
    g = CausalGraph()
    a, b = g.add_variable("A"), g.add_variable("B")
    a.set_prior(0.5)
    a.causes(b)
    b.set_cpd({(True,): 0.0, (False,): 0.0})
    with pytest.raises(ValueError, match="probability zero"):
        g.posterior(a, observations={b: True})


def test_the_textbook_value_is_unchanged_by_the_log_domain():
    from probability_flow import CPT

    g = CausalGraph()
    b, q, a = (g.add_variable(n) for n in ("B", "Q", "A"))
    b.set_prior(0.001)
    q.set_prior(0.002)
    b.causes(a)
    q.causes(a)
    a.set_cpd(CPT(causes=[b, q], table=[[0.001, 0.29], [0.94, 0.95]]))
    assert float(g.posterior(b, observations={a: True})) == 0.373551228281836
