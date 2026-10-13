"""Declaring that an observation is possible, and recording what it said.

Two steps, and the observation is three-state. The point of the third state is
that UNOBSERVED is not a synonym for observed-False, so most of these tests are
about keeping those two apart.
"""

import json

import pytest

from probability_flow import CausalGraph, Evidence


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

    x.add_evidence("w", p_if=0.9, p_if_not=0.1)
    y.add_evidence("w", p_if=0.7, p_if_not=0.3)

    for v, was in before.items():
        assert v.posterior().p_true == pytest.approx(was, abs=1e-12)


def test_the_three_states_are_three():
    g, x, w = one()
    assert w.observed is None and not w.is_observed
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
    w.observe(None)
    nobody_looked = x.posterior().p_true
    w.observe(False)
    witness_said_no = x.posterior().p_true
    assert nobody_looked != pytest.approx(witness_said_no)
    assert witness_said_no < nobody_looked


def test_unobserve_restores_exactly():
    g, x, w = one()
    before = x.posterior().p_true
    w.observe(True)
    w.observe(None)
    assert x.posterior().p_true == pytest.approx(before, abs=1e-15)



def test_observe_none_means_unobserve():
    g, x, w = one()
    w.observe(True)
    w.observe(None)
    assert w.observed is None
    w.observe(True)
    w.observe(None)
    assert w.observed is None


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


def test_independent_effects_of_one_variable_compose():
    """Independent effects of a variable compose multiplicatively in odds.

    Note this is NOT how two witnesses should be modelled. Virtual evidence
    models the uncertainty of OBSERVING a variable, not additional facts, so two
    eyewitnesses are two explicitly modelled eyewitness variables each with its
    own channel -- what you know is that they SAID they saw it. This test is
    about the arithmetic of independent effects, nothing more.
    """
    g = CausalGraph()
    x = g.add_variable("X")
    x.set_prior(0.2)
    a = x.add_evidence("a", p_if=0.8, p_if_not=0.4)     # LR 2
    b = g.add_variable("B")
    x.causes(b, p_if=0.9, p_if_not=0.3)                 # LR 3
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
    assert g.by_name("X:witness") is w
    assert x.evidence is w
    assert w.about is x
    assert w.label == "witness"


def test_only_one_virtual_evidence_node_per_variable():
    g = CausalGraph()
    x = g.add_variable("X")
    x.set_prior(0.5)
    a = x.add_evidence("a", p_if=0.9, p_if_not=0.1)
    assert x.evidence is a and g.by_name("X:a") is a
    with pytest.raises(ValueError, match="already has virtual evidence"):
        x.add_evidence("b", p_if=0.8, p_if_not=0.2)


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

    assert g.marginals()[w].p_true == pytest.approx(0.41)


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
        v.add_evidence("w", p_if=0.9, p_if_not=0.1)
    assert len(g) == 28
    core[0].posterior()          # 2**14 enumerated, not 2**28


def test_an_evidence_node_is_a_variable_but_knows_it_is_one():
    g, x, w = one()
    assert isinstance(w, Evidence)
    assert "unobserved" in repr(w)
    w.observe(True)
    assert "observed True" in repr(w)


# -- the integer view, and categorical observations -----------------------




def test_a_categorical_observation_uses_the_same_three_state_machinery():
    g = CausalGraph()
    ill = g.add_variable("Ill")
    ill.set_prior(0.05)
    assay = ill.add_evidence(
        "assay",
        outcomes=("negative", "inconclusive", "positive"),
        table=[(0.90, 0.08, 0.02),       # given Ill is False
               (0.05, 0.15, 0.80)],      # given Ill is True
    )
    assert assay.states == ("negative", "inconclusive", "positive")

    assay.observe(None)
    assert assay.observed is None and not assay.is_observed
    assert ill.posterior().p_true == pytest.approx(0.05)

    seen = {}
    for outcome in assay.states:
        assay.observe(outcome)
        assert assay.observed == outcome
        seen[outcome] = ill.posterior().p_true

    assert seen["negative"] < 0.05 < seen["inconclusive"] < seen["positive"]


def test_a_categorical_observation_has_no_single_likelihood_ratio():
    g = CausalGraph()
    x = g.add_variable("X")
    x.set_prior(0.5)
    e = x.add_evidence("t", outcomes=("a", "b", "c"),
                       table=[(0.5, 0.3, 0.2), (0.1, 0.3, 0.6)])
    with pytest.raises(ValueError, match="not a single number"):
        e.likelihood_ratio


def test_add_evidence_wants_one_parameterisation_or_the_other():
    g = CausalGraph()
    x = g.add_variable("X")
    x.set_prior(0.5)
    with pytest.raises(ValueError, match="not both and not neither"):
        x.add_evidence("a")
    with pytest.raises(ValueError, match="not both and not neither"):
        x.add_evidence("b", p_if=0.9, p_if_not=0.1, outcomes=("x", "y"))
    with pytest.raises(ValueError, match="both p_if and p_if_not"):
        x.add_evidence("c", p_if=0.9)




def test_none_is_reserved_so_it_can_never_collide_with_an_outcome():
    """The library is agnostic about what outcomes are -- booleans, strings,
    numbers -- with exactly one exception, and it is enforced rather than
    assumed."""
    from probability_flow import Variable

    with pytest.raises(ValueError, match="None is reserved"):
        Variable("X", states=("yes", None))

    g = CausalGraph()
    x = g.add_variable("X")
    x.set_prior(0.5)
    with pytest.raises(ValueError, match="None is reserved"):
        x.add_evidence("t", outcomes=("a", None), table=[(0.5, 0.5), (0.5, 0.5)])


def test_outcomes_can_be_anything_else_including_numbers():
    g = CausalGraph()
    x = g.add_variable("X")
    x.set_prior(0.5)
    dial = x.add_evidence("dial", outcomes=(10, 20, 30),
                          table=[(0.7, 0.2, 0.1), (0.1, 0.2, 0.7)])
    dial.observe(10)
    assert dial.observed == 10           # the value, not a position
    assert x.posterior().p_true < 0.5
    dial.observe(30)
    assert x.posterior().p_true > 0.5


def test_add_evidence_TAKES_AN_ID_for_a_producer_with_its_own_convention():
    """An id is read-only once a variable is in a graph, by design, because the
    format references it. So it has to be given at construction or not at all.

    The alternative a producer is left with is rewriting ids in an emitted
    document, which means mirroring every id-valued field of the format: edges,
    `cpds.variable`, `cpd.parents`, the KEYS of `weights`, and both ends of a
    gate. That mirror breaks silently the day the format grows another such
    field, so the parameter belongs here.

    `Evidence` already accepted `id`; `add_evidence` simply did not pass one.
    """
    g = CausalGraph("ids")
    claim = g.add_variable("A claim")
    claim.set_prior(0.3)
    g._reassign_id(claim, "n0")

    ev = claim.add_evidence("observation", p_if=0.8, p_if_not=0.2, id="n0-ve")
    assert ev.id == "n0-ve"
    # THE NAME IS UNTOUCHED. What the library generates and what a reader accepts
    # are separate questions, and only the id was asked for.
    assert ev.name == "A claim:observation"

    doc = g.to_json()
    assert [v["id"] for v in json.loads(doc)["variables"]] == ["n0", "n0-ve"]
    assert CausalGraph.from_json(doc).to_json() == doc
    back = CausalGraph.from_json(doc)
    assert back.by_id("n0-ve").about is back.by_id("n0")


def test_a_categorical_channel_takes_an_id_too():
    g = CausalGraph("cat")
    v = g.add_variable("C")
    v.set_prior(0.4)
    ev = v.add_evidence("assay", outcomes=("neg", "inc", "pos"),
                        table=[(0.8, 0.15, 0.05), (0.2, 0.25, 0.55)],
                        id="n9-ve")
    assert ev.id == "n9-ve"
    assert ev.states == ("neg", "inc", "pos")


def test_a_DUPLICATE_id_is_refused_and_leaves_no_orphan():
    """Everything that can fail has to precede the first mutation, or a failure
    leaves a node and an edge behind with `has_evidence` already true, and there
    is no removal API to undo it."""
    g = CausalGraph("dup")
    a, b = g.add_variable("A"), g.add_variable("B")
    for v in (a, b):
        v.set_prior(0.3)
    a.add_evidence("obs", p_if=0.8, p_if_not=0.2, id="shared")

    before = len(g.variables)
    with pytest.raises(ValueError, match="already here"):
        b.add_evidence("obs", p_if=0.8, p_if_not=0.2, id="shared")
    assert len(g.variables) == before, "a failed call left an orphan behind"
    # and B is still able to take one, so nothing was half-registered
    assert b.add_evidence("obs", p_if=0.8, p_if_not=0.2).about is b


def test_omitting_the_id_still_auto_assigns():
    g = CausalGraph("auto")
    v = g.add_variable("C")
    v.set_prior(0.4)
    assert v.add_evidence("obs", p_if=0.8, p_if_not=0.2).id is not None
