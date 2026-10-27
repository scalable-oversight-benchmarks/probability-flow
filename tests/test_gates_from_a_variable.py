"""Asking a variable about its gates, without reaching through its CPD.

`parents` includes a gate source, because the arithmetic needs it to be a
parent, and nothing in that list says which of them are there to gate. The only
route was `v.cpd.gates`, and the problem with it is not depth, it is that it
only exists on one family:

    IndependentEvidence   ()
    logical.And           AttributeError: 'And' object has no attribute 'gates'
    noisy.Or              AttributeError
    Table                 AttributeError
    no CPD yet            KeyError

So a caller walking a graph to find its gates needed a try/except or an
isinstance check at every node, and most nodes walked past are not additive.
`v.gates` answers `()` for all of those instead.
"""

import pytest

import probability_flow as pf
from probability_flow import logical, noisy


def camera():
    g = pf.CausalGraph("camera")
    speed = g.add_variable("The car was speeding")
    cal = g.add_variable("The camera was calibrated")
    other = g.add_variable("A second vehicle")
    read = g.add_variable("The camera recorded a violation")
    for v in (speed, cal, other):
        v.set_prior(0.3)
    speed.causes(read)
    other.causes(read)
    read.set_cpd(pf.IndependentEvidence(
        0.02, {speed: 5.0, other: -1.0},
        gates=[pf.Gate(cal, modulates=speed, weight_when_gated=0.6)]))
    return g, speed, cal, other, read


def test_a_variable_reports_its_gates_and_what_they_modulate():
    g, speed, cal, other, read = camera()
    assert [(x.source.id, x.modulates.id) for x in read.gates] == [(cal.id, speed.id)]


def test_gate_sources_are_the_half_that_parents_cannot_answer():
    """A gate source is a parent and belongs in `parents`. What was missing is
    which of them are there to gate."""
    g, speed, cal, other, read = camera()
    assert cal in read.parents, "a gate source is a parent, and must stay one"
    assert list(read.gate_sources) == [cal]

    gating = {id(p) for p in read.gate_sources}
    assert [p.id for p in read.parents if id(p) not in gating] == [speed.id, other.id]


def test_gates_is_a_tuple_on_every_family_and_before_there_is_a_CPD():
    """The reason this lives on the variable. Each of these raises through
    `v.cpd.gates`."""
    g = pf.CausalGraph("families")
    a, b = g.add_variable("A"), g.add_variable("B")
    a.set_prior(0.3)
    b.set_prior(0.3)

    definition = g.add_definition("D")
    a.constitutes(definition)
    b.constitutes(definition)
    definition.set_cpd(logical.And(over=[a, b]))

    noisy_child = g.add_variable("N")
    a.causes(noisy_child)
    noisy_child.set_cpd(noisy.Or({a: 0.8}))

    tabular = g.add_variable("T")
    a.causes(tabular)
    tabular.set_cpd(pf.CPT(causes=[a], table=[0.1, 0.9]))

    bare = g.add_variable("no CPD yet")

    for node in (a, definition, noisy_child, tabular, bare):
        assert node.gates == ()
        assert node.gate_sources == ()


def test_a_gate_source_does_not_report_the_gate_as_its_own():
    """`gates` is about the node whose edges are modulated, not the driver.
    The gate lives on the child's CPD and that is whose question it answers."""
    g, speed, cal, other, read = camera()
    assert cal.gates == ()
    assert read.gates != ()


def test_one_source_driving_two_gates_is_listed_once():
    g = pf.CausalGraph("two")
    a, b, u = g.add_variable("A"), g.add_variable("B"), g.add_variable("U")
    for v in (a, b, u):
        v.set_prior(0.3)
    c = g.add_variable("C")
    a.causes(c)
    b.causes(c)
    c.set_cpd(pf.IndependentEvidence(
        0.05, {a: 3.0, b: 2.0},
        gates=[pf.Gate(u, modulates=a, weight_when_gated=0.0),
               pf.Gate(u, modulates=b, weight_when_gated=0.0)]))
    assert len(c.gates) == 2
    assert list(c.gate_sources) == [u]


def test_the_gate_attribute_is_modulates_and_there_is_no_target():
    """Named here because `target` is the word a reader reaches for, and
    getting it wrong is an AttributeError rather than a wrong answer."""
    g, speed, cal, other, read = camera()
    gate = read.gates[0]
    assert gate.modulates is speed
    assert not hasattr(gate, "target")


def test_removing_the_gate_source_edge_empties_both():
    g, speed, cal, other, read = camera()
    with pytest.warns(UserWarning, match="gate"):
        g.remove_edge(cal, read)
    assert read.gates == ()
    assert read.gate_sources == ()


def test_many_gates_give_one_entry_each_with_both_ids():
    """The shape a consumer asked for: a list of gates, and from each one the
    source and the parent whose edge it modulates.

    The CHILD is already in hand, since it is the variable being asked, so the
    gated edge is fully named by `modulates -> this node`. That is why the gate
    carries the parent rather than an edge object: the other end is the node
    you are already holding.
    """
    g = pf.CausalGraph("many")
    speed = g.add_variable("The car was speeding")
    night = g.add_variable("It was night")
    cal = g.add_variable("The camera was calibrated")
    lens = g.add_variable("The lens was clean")
    read = g.add_variable("The camera recorded a violation")
    for v in (speed, night, cal, lens):
        v.set_prior(0.3)
    speed.causes(read)
    night.causes(read)
    read.set_cpd(pf.IndependentEvidence(
        0.02, {speed: 5.0, night: -1.5},
        gates=[pf.Gate(cal, modulates=speed, weight_when_gated=0.6),
               pf.Gate(lens, modulates=night, weight_when_gated=0.0)]))

    assert len(read.gates) == 2
    assert [(x.source.id, x.modulates.id) for x in read.gates] == [
        (cal.id, speed.id), (lens.id, night.id)]
    assert [x.weight_when_gated for x in read.gates] == [0.6, 0.0]
    assert list(read.gate_sources) == [cal, lens]

    # every gated edge runs from `modulates` into this node, and both ends exist
    for gate in read.gates:
        assert gate.modulates in read.parents
        assert gate.source in read.parents
        assert g.edge(gate.modulates, read) is not None
