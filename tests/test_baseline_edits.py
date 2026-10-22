"""Setting and shifting a baseline, and holding a node's starting credence fixed.

CHATRIK'S REQUEST, 2026-10-22: "Can we also have a `shift_baseline` function in
pf? It'll be very useful to balance out changes to relation numbers and keep the
starting credence for nodes unchanged."

THE UNIT FOLLOWS THE OPERATION, which is the design decision these pin down.
`set_baseline` is absolute and takes a PROBABILITY, the same unit `set_prior`
takes and the same unit the file format stores. `shift_baseline` is relative and
takes BITS, because a shift has no single meaning in probability space: adding
0.1 to a baseline of 0.9 and to one of 0.5 are different operations and one of
them leaves the interval. No `bits=True` flag anywhere, because `0.7` is a valid
probability AND a valid number of bits, so a flag would make the same literal
mean two different things with nothing able to object.
"""

import pytest

import probability_flow as pf
from probability_flow import logical, reveal


def sidewalk(baseline=0.05, w=3.0):
    g = pf.CausalGraph("x")
    rain = g.add_variable("It rained")
    sprinkler = g.add_variable("Sprinkler")
    wet = g.add_variable("The sidewalk is wet")
    rain.set_prior(0.3)
    sprinkler.set_prior(0.4)
    rain.causes(wet)
    sprinkler.causes(wet)
    wet.set_cpd(pf.IndependentEvidence(baseline, {rain: w, sprinkler: 1.5}))
    return g, rain, sprinkler, wet


# -- the silent no-ops this closes -------------------------------------------

@pytest.mark.parametrize("attribute", ["baseline", "gates"])
def test_a_derived_field_cannot_be_assigned_SILENTLY(attribute):
    """Each of these used to accept an assignment, change nothing, and report
    nothing, because the value every query reads is a derived copy.

    `baseline` was the worst of them: it read back as the number you assigned,
    so the object agreed with you while answering the old question.
    """
    g, rain, sprinkler, wet = sidewalk()
    with pytest.raises(AttributeError):
        setattr(wet.cpd, attribute, 0.5 if attribute == "baseline" else ())


def test_a_gates_weight_cannot_be_assigned_silently_either():
    g = pf.CausalGraph("g")
    a = g.add_variable("A")
    u = g.add_variable("U")
    c = g.add_variable("C")
    a.set_prior(0.3)
    u.set_prior(0.3)
    a.causes(c)
    c.set_cpd(pf.IndependentEvidence(
        0.05, {a: 3.0}, gates=[pf.Gate(u, modulates=a, weight_when_gated=0.0)]))
    with pytest.raises(AttributeError):
        c.cpd.gates[0].weight_when_gated = 9.0


# -- absolute, in probabilities ----------------------------------------------

def test_set_baseline_takes_a_probability_and_moves_the_answer():
    g, rain, sprinkler, wet = sidewalk()
    before = float(wet.posterior())
    wet.set_baseline(0.2)
    assert wet.cpd.baseline == 0.2
    assert float(wet.posterior()) != before
    assert json_baseline(g, wet) == 0.2


def json_baseline(graph, node):
    import json
    document = json.loads(graph.to_json())
    return next(c for c in document["cpds"]
                if c["variable"] == node.id)["cpd"]["baseline"]


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.5, "0.2", True])
def test_set_baseline_refuses_what_is_not_a_probability(bad):
    """0 and 1 are excluded on purpose: the log-odds of either is infinite, and
    a baseline of 0 is a child no evidence could ever raise."""
    g, rain, sprinkler, wet = sidewalk()
    with pytest.raises(ValueError, match="probability"):
        wet.set_baseline(bad)


# -- relative, in bits -------------------------------------------------------

def test_shift_baseline_is_additive_in_log_odds():
    """The property that makes bits the right unit for a shift: the same shift
    means the same thing wherever it starts, and two shifts compose."""
    g, rain, sprinkler, wet = sidewalk(baseline=0.5)
    assert wet.shift_baseline(1.0) == pytest.approx(2 / 3)
    assert wet.shift_baseline(-1.0) == pytest.approx(0.5)

    g, rain, sprinkler, wet = sidewalk(baseline=0.1)
    once = wet.shift_baseline(2.5)
    g, rain, sprinkler, wet = sidewalk(baseline=0.1)
    wet.shift_baseline(1.0)
    twice = wet.shift_baseline(1.5)
    assert once == pytest.approx(twice)


def test_shift_baseline_cannot_leave_the_interval():
    """The reason a shift is not in probabilities: +0.3 from 0.9 is not a
    probability, and no amount of bits can take you out of (0, 1)."""
    g, rain, sprinkler, wet = sidewalk(baseline=0.9)
    assert 0.0 < wet.shift_baseline(50.0) < 1.0
    assert 0.0 < wet.shift_baseline(-200.0) < 1.0
    # and the document a saturated baseline writes is still one we can read
    assert pf.from_json(g.to_json()).by_id(wet.id).cpd.baseline == wet.cpd.baseline


# -- what Chatrik actually asked for -----------------------------------------

def test_hold_composite_keeps_the_starting_credence_EXACTLY():
    """"Balance out changes to relation numbers and keep the starting credence
    for nodes unchanged."

    The composite baseline is `logit2(baseline) + sum_i q_i * w_i`, linear in
    the weights, so moving one weight by `d` moves it by `q * d` and shifting
    the baseline by `-q * d` puts it back. Closed form, not a search.
    """
    g, rain, sprinkler, wet = sidewalk()
    start = reveal.composite_baseline(wet)

    for new_weight in (5.0, 0.5, -2.0, 3.0):
        g, rain, sprinkler, wet = sidewalk()
        reveal.rebalance(wet, rain, new_weight)
        assert reveal.composite_baseline(wet) == pytest.approx(start, abs=1e-12)
        assert wet.cpd.weight(rain) == new_weight


def test_hold_composite_moves_the_baseline_the_right_way():
    """Raising a weight has to LOWER the baseline, or it is not compensating."""
    g, rain, sprinkler, wet = sidewalk()
    before = wet.cpd.baseline
    reveal.rebalance(wet, rain, 5.0)
    assert wet.cpd.baseline < before

    g, rain, sprinkler, wet = sidewalk()
    reveal.rebalance(wet, rain, 0.5)
    assert wet.cpd.baseline > before


def test_holding_the_composite_does_NOT_hold_the_marginal():
    """These are two different quantities and it matters which one is meant.

    The composite baseline is what a reader sees before anything is revealed.
    The marginal is what the node is worth with nothing observed, which depends
    on the rest of the graph. Compensating one moves the other, so a test that
    did not say which would pass for the wrong reason.
    """
    g, rain, sprinkler, wet = sidewalk()
    marginal_before = float(wet.posterior())
    reveal.rebalance(wet, rain, 5.0)
    assert float(wet.posterior()) != pytest.approx(marginal_before)


def test_rebalance_refuses_a_family_with_no_per_parent_weight():
    g = pf.CausalGraph("t")
    a = g.add_variable("A")
    c = g.add_variable("C")
    a.set_prior(0.5)
    a.causes(c)
    c.set_cpd(pf.CPT(causes=[a], table=[0.1, 0.9]))
    with pytest.raises(ValueError, match="additive family"):
        reveal.rebalance(c, a, 1.0)


def test_an_edited_baseline_round_trips():
    g, rain, sprinkler, wet = sidewalk()
    wet.set_baseline(0.33)
    wet.shift_baseline(-0.75)
    text = g.to_json()
    assert pf.from_json(text).to_json() == text
    assert pf.from_json(text).by_id(wet.id).cpd.baseline == wet.cpd.baseline


# -- the families that have no baseline --------------------------------------

def test_a_family_without_a_baseline_says_so_and_names_its_leak():
    g = pf.CausalGraph("l")
    a, b = g.add_variable("A"), g.add_variable("B")
    a.set_prior(0.3)
    b.set_prior(0.3)
    d = g.add_definition("D")
    a.constitutes(d)
    b.constitutes(d)
    d.set_cpd(logical.And(over=[a, b], leak=0.01))

    with pytest.raises(ValueError, match="leak"):
        d.set_baseline(0.2)


def test_a_table_has_no_baseline_to_set():
    g = pf.CausalGraph("t")
    a = g.add_variable("A")
    c = g.add_variable("C")
    a.set_prior(0.5)
    a.causes(c)
    c.set_cpd(pf.CPT(causes=[a], table=[0.1, 0.9]))
    with pytest.raises(ValueError, match="no baseline"):
        c.set_baseline(0.2)
