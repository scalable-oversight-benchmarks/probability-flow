"""Setting a baseline, and the derived fields that used to take a silent no-op.

CHATRIK'S REQUEST, 2026-10-22, as Alex put it: "we take a node/variable like
sidewalk_wet and we can say sidewalk_wet.set_baseline(0.2) or something".

ONE FUNCTION, AND IT TAKES A PROBABILITY. That is the unit `set_prior` takes
and the unit the file format stores, and a baseline is the same kind of claim:
what the node is worth before any of its causes do anything.

THERE IS DELIBERATELY NO `shift_baseline`, AND NO `bits=` FLAG. Both were built
and both were taken out. `shift_baseline(0.2)` sitting beside
`set_baseline(0.2)` is two calls that read the same and mean different things,
because 0.2 is a plausible probability AND a plausible number of bits. That is
the ambiguity the flag would have introduced, spread over two names instead of
one keyword. A caller who wants a relative move reads `cpd.baseline`, works out
what they want, and sets it.
"""

import json

import pytest

import probability_flow as pf
from probability_flow import logical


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

@pytest.mark.parametrize("attribute,value", [("baseline", 0.5), ("gates", ())])
def test_a_derived_field_cannot_be_assigned_SILENTLY(attribute, value):
    """Each of these used to accept an assignment, change nothing, and report
    nothing, because the value every query reads is a derived copy.

    `baseline` was the worst: it read back as the number you assigned, so the
    object agreed with you while going on answering the old question.
    """
    g, rain, sprinkler, wet = sidewalk()
    with pytest.raises(AttributeError):
        setattr(wet.cpd, attribute, value)


def test_a_gates_weight_cannot_be_assigned_silently_either():
    g = pf.CausalGraph("g")
    a, u, c = g.add_variable("A"), g.add_variable("U"), g.add_variable("C")
    a.set_prior(0.3)
    u.set_prior(0.3)
    a.causes(c)
    c.set_cpd(pf.IndependentEvidence(
        0.05, {a: 3.0}, gates=[pf.Gate(u, modulates=a, weight_when_gated=0.0)]))
    with pytest.raises(AttributeError):
        c.cpd.gates[0].weight_when_gated = 9.0


# -- the one setter ----------------------------------------------------------

def test_set_baseline_takes_a_probability_and_moves_the_answer():
    g, rain, sprinkler, wet = sidewalk()
    before = float(wet.posterior())
    wet.set_baseline(0.2)
    assert wet.cpd.baseline == 0.2
    assert float(wet.posterior()) != before


def test_set_baseline_reaches_the_document():
    g, rain, sprinkler, wet = sidewalk()
    wet.set_baseline(0.2)
    document = json.loads(g.to_json())
    written = next(c for c in document["cpds"]
                   if c["variable"] == wet.id)["cpd"]["baseline"]
    assert written == 0.2


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.5, "0.2", True])
def test_set_baseline_refuses_what_is_not_a_probability(bad):
    """0 and 1 are excluded on purpose: the log-odds of either is infinite, and
    a baseline of 0 is a child no evidence could ever raise."""
    g, rain, sprinkler, wet = sidewalk()
    with pytest.raises(ValueError, match="probability"):
        wet.set_baseline(bad)


def test_an_edited_baseline_round_trips():
    g, rain, sprinkler, wet = sidewalk()
    wet.set_baseline(0.33)
    text = g.to_json()
    assert pf.from_json(text).to_json() == text
    assert pf.from_json(text).by_id(wet.id).cpd.baseline == 0.33


def test_setting_a_baseline_leaves_every_weight_alone():
    """The baseline is P(child) with every parent absent, so it is orthogonal to
    what the parents carry. Nothing about an edge moves when it does."""
    g, rain, sprinkler, wet = sidewalk()
    weights = {p.name: wet.cpd.weight(p) for p in wet.parents}
    wet.set_baseline(0.4)
    assert {p.name: wet.cpd.weight(p) for p in wet.parents} == weights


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
    a, c = g.add_variable("A"), g.add_variable("C")
    a.set_prior(0.5)
    a.causes(c)
    c.set_cpd(pf.CPT(causes=[a], table=[0.1, 0.9]))
    with pytest.raises(ValueError, match="no baseline"):
        c.set_baseline(0.2)


def test_a_node_with_no_cpd_yet_says_that_instead():
    g = pf.CausalGraph("n")
    a, c = g.add_variable("A"), g.add_variable("C")
    a.set_prior(0.5)
    a.causes(c)
    with pytest.raises(ValueError, match="no CPD yet"):
        c.set_baseline(0.2)
