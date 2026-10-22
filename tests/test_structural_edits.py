"""Removing and editing structure on a built graph.

WHY THIS EXISTS AT ALL. Until now the library could only grow a graph: `add`,
`add_variable`, `add_edge`, `add_definition`, and nothing that takes anything
away. So every consumer who needed to drop a node did it by editing the
SERIALISED form and reading it back, and a script doing that was measured
against this document on 2026-10-21 and found to delete an edge that came
straight back.

THE CASE THAT MOTIVATES THE WHOLE FILE is `test_a_removed_gated_edge_STAYS_removed`.
A dict-patching caller has to know that `weights` is a dict and `gates` is a
list and that a logical CPD keeps its inputs under `constituents` with no
`parents` key at all. Miss the gate and the document still loads, because
reading a gate back DRAWS the edge it names: so the file says two parents, the
graph has three, every posterior is unchanged, and nothing anywhere reports a
problem. That is the failure this surface exists to make impossible, and it is
why removal asks the CPD rather than rewriting its serialised form.
"""

import json
import warnings

import pytest

import probability_flow as pf
from probability_flow import from_json, logical, noisy, reveal


def wet_graph():
    """Two causes and a gate on one of them, built here so the test is readable."""
    g = pf.CausalGraph("example")
    rain = g.add_variable("It rained")
    sprinkler = g.add_variable("The sprinkler ran")
    working = g.add_variable("The sprinkler was working")
    wet = g.add_variable("The sidewalk is wet")
    for v in (rain, sprinkler, working):
        v.set_prior(0.3)
    for v in (rain, sprinkler, working):
        v.causes(wet)
    wet.set_cpd(pf.IndependentEvidence(
        baseline=0.05,
        weights={rain: 3.0, sprinkler: 2.0},
        gates=[pf.Gate(working, modulates=sprinkler, weight_when_gated=0.0)],
    ))
    g.hypothesis = rain
    return g, rain, sprinkler, working, wet


# -- the regression that motivates the surface -------------------------------

def test_a_removed_gated_edge_STAYS_removed():
    """The exact shape that defeated the round-trip script.

    Removing the gate SOURCE's edge must take the gate with it. If it does not,
    the serialised document names a gate source that is not a parent, and
    reading it back re-creates the edge, so the removal silently did not happen.
    """
    g, rain, sprinkler, working, wet = wet_graph()
    before = float(rain.posterior({wet: True}))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        g.remove_edge(working, wet)

    assert [p.name for p in wet.parents] == ["It rained", "The sprinkler ran"]
    assert list(wet.cpd.gates) == [], "the gate outlived the edge it was driven by"
    assert any("gate" in str(w.message) for w in caught), (
        "losing a gate is not something a caller expects from removing an edge, "
        "so it has to be said"
    )

    document = json.loads(g.to_json())
    spec = next(c for c in document["cpds"] if c["variable"] == wet.id)["cpd"]
    assert spec.get("gates", []) == []
    assert working.id not in spec["parents"]

    back = from_json(g.to_json())
    assert working.id not in [p.id for p in back.by_id(wet.id).parents], (
        "the round trip put the edge back, which is the silent-no-op bug"
    )
    assert float(rain.posterior({wet: True})) != before, (
        "removing a gate that was suppressing an edge has to change an answer"
    )


# -- Alex's ruling -----------------------------------------------------------

def test_dropping_a_parent_moves_the_composite_baseline_NOT_the_actual_one():
    """"On dropping a parent edge, the target composite baseline should be
    affected, but the actual baseline should be untouched." -- Alex, 2026-10-21.

    The design already honours it because the composite is a FUNCTION of the
    weights that remain and is stored nowhere. This test is what keeps it that
    way: cache the composite anywhere and a removal leaves a stale one.
    """
    g, rain, sprinkler, working, wet = wet_graph()
    actual_before = wet.cpd.baseline
    composite_before = reveal.composite_baseline(wet)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g.remove_edge(sprinkler, wet)

    assert wet.cpd.baseline == actual_before, "the actual baseline moved"
    assert reveal.composite_baseline(wet) != composite_before
    assert "composite" not in g.to_json(), (
        "the composite baseline reached the document, so a removal can now "
        "leave a stale one behind"
    )


def test_ids_are_never_renumbered_or_reused():
    """The n0...nX convention is the schema settled with Chatrik on 2026-10-13,
    and the decorations and every external reference are keyed by it."""
    g = pf.CausalGraph("ids")
    kept, doomed = g.add_variable("kept"), g.add_variable("doomed")
    third = g.add_variable("third")
    for v in (kept, doomed, third):
        v.set_prior(0.5)
    assert [v.id for v in g.variables] == ["v0", "v1", "v2"]

    g.remove_variable(doomed)
    assert [v.id for v in g.variables] == ["v0", "v2"], "a removal renumbered"

    fresh = g.add_variable("fresh")
    assert fresh.id == "v3", "a new variable reused the hole a removal left"


def test_a_removed_id_is_RETIRED_even_when_it_was_the_last_one():
    """The case the test above misses, and the one that actually bit.

    Removing a variable from the MIDDLE leaves a hole, and the next auto id
    steps past it because the later ids are still taken. Removing the LAST one
    leaves no hole: its id simply became free, and the next variable took it
    back. A decoration keyed to the old `v2` would then attach to a different
    proposition, silently, which is the whole failure the id convention exists
    to prevent.
    """
    g = pf.CausalGraph("ids")
    kept = g.add_variable("kept")
    last = g.add_variable("last")
    for v in (kept, last):
        v.set_prior(0.5)
    assert last.id == "v1"

    g.remove_variable(last)
    replacement = g.add_variable("replacement")
    assert replacement.id != "v1", (
        "a trailing id was handed out again, so anything still referring to "
        "the removed variable now points at this one"
    )


# -- what goes with what -----------------------------------------------------

def test_removing_a_variable_takes_its_virtual_evidence():
    """Evidence models the uncertainty of OBSERVING its variable, so keeping it
    would leave a node that is evidence about nothing."""
    g, rain, sprinkler, working, wet = wet_graph()
    witness = rain.add_evidence("the forecast", p_if=0.8, p_if_not=0.3)
    assert witness in g.variables

    g.hypothesis = wet
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g.remove_variable(rain)

    assert witness not in g.variables
    assert witness.id not in g.to_json()


def test_removing_the_hypothesis_is_refused_and_says_what_to_do():
    g, rain, sprinkler, working, wet = wet_graph()
    with pytest.raises(ValueError, match="hypothesis"):
        g.remove_variable(rain)
    assert rain in g.variables, "the refusal still removed something"


def test_removing_an_evidence_nodes_own_edge_is_refused():
    """That edge is what makes it evidence at all."""
    g, rain, sprinkler, working, wet = wet_graph()
    witness = rain.add_evidence("the forecast", p_if=0.8, p_if_not=0.3)
    with pytest.raises(ValueError, match="virtual-evidence"):
        g.remove_edge(rain, witness)


def test_an_edge_that_is_not_there_names_the_direction():
    """Edges are directed and the commonest mistake is giving them backwards."""
    g, rain, sprinkler, working, wet = wet_graph()
    with pytest.raises(ValueError, match="DOES exist"):
        g.remove_edge(wet, rain)


# -- per family --------------------------------------------------------------

def test_a_table_is_CLEARED_rather_than_silently_resliced():
    """A table is indexed by the full assignment, so dropping a parent means
    choosing which slice survives and nothing in the table says which."""
    g = pf.CausalGraph("table")
    a, b = g.add_variable("A"), g.add_variable("B")
    c = g.add_variable("C")
    a.set_prior(0.5)
    b.set_prior(0.5)
    a.causes(c)
    b.causes(c)
    c.set_cpd(pf.CPT(causes=[a, b], table=[[0.1, 0.4], [0.6, 0.9]]))

    with pytest.warns(UserWarning, match="CLEARED"):
        g.remove_edge(b, c)

    with pytest.raises(ValueError, match="need a CPD"):
        g.check()


def test_a_counted_predicate_is_cleared_but_an_and_is_not():
    """Every `k` counts against a particular `n`. Re-reading `AtLeast(2)` of
    three against two inputs would silently change the claim."""
    g = pf.CausalGraph("counted")
    parts = [g.add_variable(f"part {i}") for i in range(3)]
    for p in parts:
        p.set_prior(0.5)
    counted = g.add_definition("at least two")
    whole = g.add_definition("all of them")
    for p in parts:
        p.constitutes(counted)
        p.constitutes(whole)
    counted.set_cpd(logical.AtLeast(2, over=parts))
    whole.set_cpd(logical.And(over=parts))

    with pytest.warns(UserWarning, match="CLEARED"):
        g.remove_edge(parts[2], counted)
    assert whole.cpd is not None
    # The cleared node is re-stated, as a caller would have to: until it is,
    # `check()` and every query fail, which is the guard doing its job.
    counted.set_cpd(logical.AtLeast(2, over=parts[:2]))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        g.remove_edge(parts[2], whole)
    assert not any("CLEARED" in str(w.message) for w in caught)
    assert len(whole.cpd.parents) == 2
    assert float(whole.posterior({parts[0]: True, parts[1]: True})) == 1.0


def test_a_noisy_family_just_loses_the_factor():
    g = pf.CausalGraph("noisy")
    a, b = g.add_variable("A"), g.add_variable("B")
    c = g.add_variable("C")
    a.set_prior(0.5)
    b.set_prior(0.5)
    a.causes(c)
    b.causes(c)
    c.set_cpd(noisy.Or({a: 0.8, b: 0.6}, leak=0.02))
    before_leak = c.cpd.leak

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        g.remove_edge(b, c)
    assert not any("CLEARED" in str(w.message) for w in caught)
    assert c.cpd.leak == before_leak, "the leak moved when only an input went"
    assert float(c.posterior({a: True})) == pytest.approx(0.8 + 0.02 - 0.8 * 0.02)


# -- editing -----------------------------------------------------------------

def test_set_weight_edits_an_edge_and_direct_mutation_cannot():
    """`_log_w` is what every query reads, so assigning into `weights` used to
    change nothing and report nothing."""
    g, rain, sprinkler, working, wet = wet_graph()
    before = float(rain.posterior({wet: True}))

    with pytest.raises(TypeError):
        wet.cpd.weights[id(rain)] = 9.0

    wet.cpd.set_weight(rain, 9.0)
    assert wet.cpd.weight(rain) == 9.0
    assert float(rain.posterior({wet: True})) != before

    back = from_json(g.to_json())
    assert back.by_id(wet.id).cpd.weight(back.by_id(rain.id)) == 9.0


def test_set_weight_refuses_a_non_parent_and_a_non_number():
    g, rain, sprinkler, working, wet = wet_graph()
    with pytest.raises(ValueError, match="not a parent"):
        wet.cpd.set_weight(g.hypothesis if False else pf.Variable("stranger"), 1.0)
    with pytest.raises(ValueError, match="finite number of bits"):
        wet.cpd.set_weight(rain, float("inf"))


def test_an_edited_graph_still_round_trips_as_a_textual_no_op():
    """The property the whole format rests on, after structure has moved."""
    g, rain, sprinkler, working, wet = wet_graph()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g.remove_edge(working, wet)
    wet.cpd.set_weight(rain, 1.25)
    text = g.to_json()
    assert from_json(text).to_json() == text
