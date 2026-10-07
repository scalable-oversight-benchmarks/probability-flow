"""noisy.And and noisy.Or: what they force that a Table does not, and the asymmetry."""

import json

import pytest

from probability_flow import (
    CausalGraph,
    from_json,
    logical,
    noisy,
    to_json,
)


def three(cpd_for, priors=(0.6, 0.5, 0.4)):
    g = CausalGraph("noisy")
    a, b, c = (g.add_variable(n) for n in "ABC")
    for v, p in zip((a, b, c), priors):
        v.set_prior(p)
    h = g.add_variable("H")
    for v in (a, b, c):
        v.causes(h)
    h.set_cpd(cpd_for([a, b, c]))
    return g, (a, b, c), h


# -- they must equal the tables they abbreviate ------------------------------

def test_noisy_and_is_the_product_over_satisfied_inputs():
    acts = {"A": 0.95, "B": 0.9, "C": 0.99}
    g, (a, b, c), h = three(
        lambda ps: noisy.And({p: acts[p.name] for p in ps}))
    for assignment, dist in h.cpd.as_table().rows():
        want = 0.0 if not all(assignment) else 0.95 * 0.9 * 0.99
        assert dist[1] == pytest.approx(want)


def test_noisy_or_is_one_minus_the_product_of_failures():
    g, (a, b, c), h = three(
        lambda ps: noisy.Or({ps[0]: 0.9, ps[1]: 0.3, ps[2]: 0.0}, leak=0.001))
    acts = [0.9, 0.3, 0.0]
    for assignment, dist in h.cpd.as_table().rows():
        q = 0.999
        for on, act in zip(assignment, acts):
            if on:
                q *= 1 - act
        assert dist[1] == pytest.approx(1 - q)


def test_all_activations_one_reproduces_the_deterministic_operator():
    """The one corner where a noisy CPD and a logical one agree."""
    for noisy_cls, logical_cls in ((noisy.And, logical.And),
                                   (noisy.Or, logical.Or)):
        g = CausalGraph("corner")
        a, b = g.add_variable("A"), g.add_variable("B")
        a.set_prior(0.5)
        b.set_prior(0.5)
        h = g.add_variable("H")
        a.causes(h)
        b.causes(h)
        acts = {a: 1.0, b: 1.0}
        h.set_cpd(noisy_cls(acts))
        noisy_rows = dict(h.cpd.as_table().rows())

        d = CausalGraph("det")
        x, y = d.add_variable("A"), d.add_variable("B")
        x.set_prior(0.5)
        y.set_prior(0.5)
        dh = d.add_definition("H")
        x.constitutes(dh)
        y.constitutes(dh)
        dh.set_cpd(logical_cls(over=[x, y]))
        det_rows = dict(dh.cpd.as_table().rows())

        assert noisy_rows == det_rows, noisy_cls.__name__


# -- necessity, and what it buys under partial reveal ------------------------

@pytest.mark.parametrize("activations", [
    {"A": 1.0, "B": 1.0, "C": 1.0},
    {"A": 0.5, "B": 0.5, "C": 0.5},
    {"A": 0.01, "B": 0.99, "C": 0.3},
])
def test_necessity_is_hard_at_every_activation(activations):
    """An unsatisfied conjunct forces exactly 0.0 -- so a revealed unsatisfied
    conjunct REFUTES EXACTLY, whatever else is hidden."""
    g, (a, b, c), h = three(
        lambda ps: noisy.And({p: activations[p.name] for p in ps}))
    for assignment, dist in h.cpd.as_table().rows():
        if not all(assignment):
            assert dist == (1.0, 0.0)
    assert float(h.posterior({a: False})) == 0.0


def test_a_noisy_or_is_exact_on_neither_side():
    """The asymmetry: noise costs the disjunction its half of the count rule.

    A deterministic logical.Or is settled by one satisfied constituent. Here a
    satisfied input gives only a LOWER bound, because unseen inputs could also
    be firing; and an unsatisfied input contributes a factor of 1, i.e. nothing.
    """
    g, (a, b, c), h = three(
        lambda ps: noisy.Or({ps[0]: 0.6, ps[1]: 0.5, ps[2]: 0.4}))

    satisfied = float(h.posterior({a: True}))
    assert satisfied > 0.6                     # a lower bound, not the value
    assert satisfied < 1.0                     # and not settled

    # the deterministic sibling IS settled by the same observation
    d = CausalGraph("det")
    xs = [d.add_variable(n) for n in "ABC"]
    for v, p in zip(xs, (0.6, 0.5, 0.4)):
        v.set_prior(p)
    dh = d.add_definition("H")
    for v in xs:
        v.constitutes(dh)
    dh.set_cpd(logical.Or(over=xs))
    assert float(dh.posterior({xs[0]: True})) == 1.0

    # and an unsatisfied input tells a noisy.Or nothing about the rest
    unsatisfied = float(h.posterior({a: False}))
    without_a = float(h.posterior({a: False, b: False, c: False}))
    assert unsatisfied > without_a


# -- extend or clear, by the identity rule -----------------------------------

def test_noisy_or_extends_because_activation_zero_is_the_identity():
    g = CausalGraph("ext")
    a, b = g.add_variable("A"), g.add_variable("B")
    a.set_prior(0.5)
    b.set_prior(0.5)
    h = g.add_variable("H")
    a.causes(h)
    h.set_cpd(noisy.Or({a: 0.8}, leak=0.01))
    before = float(h.posterior())

    with pytest.warns(UserWarning, match="was EXTENDED"):
        b.causes(h)

    g.check()
    # To TOLERANCE rather than to the bit, and the distinction is the point. The
    # claim is exact in arithmetic: a new parent at the identity contributes
    # exactly zero to the sum, so the answer does not move. The BITS matched only
    # while one engine summed one fixed set of terms; adding a parent gives
    # elimination another factor to multiply, which reorders the summation and
    # moves the last digit. Pinning the bits would be pinning the engine.
    assert float(h.posterior()) == pytest.approx(before, abs=1e-14)
    assert h.cpd.activation(b) == 0.0
    assert h.cpd.leak == 0.01


def test_noisy_and_CLEARS_because_necessity_destroys_the_identity():
    """activation=1.0 is NOT the identity: the new conjunct still refutes when
    it is unsatisfied. Measured here rather than asserted."""
    g = CausalGraph("clear")
    a, b, c = (g.add_variable(n) for n in "ABC")
    for v in (a, b, c):
        v.set_prior(0.5)
    h = g.add_variable("H")
    a.causes(h)
    b.causes(h)
    h.set_cpd(noisy.And({a: 0.9, b: 0.95}))
    both_on = dict(h.cpd.as_table().rows())[(1, 1)][1]
    assert both_on == pytest.approx(0.855)

    with pytest.warns(UserWarning, match="And was CLEARED"):
        c.causes(h)

    # what it WOULD have been, had it extended at activation 1.0
    h.set_cpd(noisy.And({a: 0.9, b: 0.95, c: 1.0}))
    rows = dict(h.cpd.as_table().rows())
    assert rows[(1, 1, 1)][1] == pytest.approx(0.855)     # unchanged...
    assert rows[(1, 1, 0)][1] == 0.0                      # ...but this one is not


# -- the format --------------------------------------------------------------

def test_both_gates_round_trip_as_themselves():
    for build in (
        lambda ps: noisy.And({ps[0]: 0.95, ps[1]: 0.9, ps[2]: 0.99}),
        lambda ps: noisy.Or({ps[0]: 0.6, ps[1]: 0.5, ps[2]: 0.0}, leak=0.02),
    ):
        g, _, h = three(build)
        doc = to_json(g)
        tag = json.loads(doc)["cpds"][-1]["cpd"]["type"]
        assert tag in ("noisy_and", "noisy_or")
        assert to_json(from_json(doc)) == doc


def test_a_noisy_and_may_define_a_definitional_node_without_tripping_the_backstop():
    """Its zeros are structural, like a logical CPD's."""
    g = CausalGraph("def")
    a, b = g.add_variable("A"), g.add_variable("B")
    a.set_prior(0.5)
    b.set_prior(0.5)
    d = g.add_definition("D")
    a.constitutes(d)
    b.constitutes(d)
    d.set_cpd(noisy.And({a: 0.9, b: 0.9}))
    assert '"type": "noisy_and"' in to_json(g)


def test_negated_and_multi_state_inputs_survive():
    g = CausalGraph("mixed")
    a = g.add_variable("A")
    t = g.add_variable("T", states=("cold", "warm", "hot"))
    a.set_prior(0.5)
    t.set_prior((0.5, 0.3, 0.2))
    h = g.add_variable("H")
    a.causes(h)
    t.causes(h)
    h.set_cpd(noisy.And({(a, False): 0.9, (t, ("warm", "hot")): 0.8}))
    rows = dict(h.cpd.as_table().rows())
    assert rows[(0, 1)][1] == pytest.approx(0.72)      # A False, T warm
    assert rows[(1, 1)][1] == 0.0                      # A True -> not satisfied
    doc = to_json(g)
    assert to_json(from_json(doc)) == doc


# -- what it refuses ---------------------------------------------------------

def test_an_activation_must_be_a_probability():
    g = CausalGraph("bad")
    a = g.add_variable("A")
    with pytest.raises(ValueError, match="must be a probability"):
        noisy.And({a: 1.5})


def test_a_noisy_or_leak_of_one_is_refused():
    g = CausalGraph("bad")
    a = g.add_variable("A")
    with pytest.raises(ValueError, match=r"leak must be in \[0, 1\)"):
        noisy.Or({a: 0.5}, leak=1.0)


def test_a_multi_state_child_is_refused():
    g = CausalGraph("bad")
    a = g.add_variable("A")
    a.set_prior(0.5)
    h = g.add_variable("H", states=("lo", "mid", "hi"))
    a.causes(h)
    with pytest.raises(ValueError, match="true/false mechanism"):
        h.set_cpd(noisy.And({a: 0.9}))


def test_a_noisy_and_has_no_leak_parameter():
    """Deliberate: the only leak a conjunction can carry without losing
    necessity is the anonymous exception that was ruled out of logical."""
    with pytest.raises(TypeError):
        noisy.And({}, 0.1)
