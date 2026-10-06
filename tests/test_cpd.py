import pytest

from probability_flow import CausalGraph, Table, Variable


def test_prior_is_the_zero_parent_case():
    x = Variable("X")
    cpd = Table.prior(x, 0.25)
    assert cpd.parents == ()
    assert cpd.distribution(()) == (0.75, 0.25)


def test_scalar_shorthand_means_p_of_last_state():
    x, y = Variable("X"), Variable("Y")
    cpd = Table(y, [x], {(False,): 0.1, (True,): 0.8})
    assert cpd.distribution((0,)) == pytest.approx((0.9, 0.1))
    assert cpd.distribution((1,)) == pytest.approx((0.2, 0.8))


def test_missing_rows_are_named():
    x, y, z = Variable("X"), Variable("Y"), Variable("Z")
    with pytest.raises(ValueError, match="missing 2 row"):
        Table(z, [x, y], {(False, False): 0.1, (True, True): 0.9})


def test_rows_must_be_distributions():
    x, y = Variable("X"), Variable("Y")
    with pytest.raises(ValueError, match="sums to"):
        Table(y, [x], {(False,): (0.3, 0.3), (True,): (0.5, 0.5)})
    with pytest.raises(ValueError, match="outside"):
        Table(y, [x], {(False,): (1.5, -0.5), (True,): (0.5, 0.5)})


def test_scalar_shorthand_refused_for_multi_state_child():
    sev = Variable("Severity", states=("none", "mild", "severe"))
    with pytest.raises(ValueError, match="probability per state"):
        Table.prior(sev, 0.5)


def test_multi_state_parent_enumerates_every_row():
    sev = Variable("Severity", states=("none", "mild", "severe"))
    y = Variable("Y")
    cpd = Table(y, [sev], {("none",): 0.0, ("mild",): 0.5, ("severe",): 1.0})
    assert len(list(cpd.rows())) == 3


def test_key_arity_is_checked():
    x, y, z = Variable("X"), Variable("Y"), Variable("Z")
    with pytest.raises(ValueError, match="has 1 entry but there are 2"):
        Table(z, [x, y], {(False,): 0.1})


def test_as_table_is_identity_for_a_table():
    x = Variable("X")
    cpd = Table.prior(x, 0.4)
    assert cpd.as_table() is cpd


def test_NaN_is_refused_like_any_other_non_probability():
    """Every comparison against NaN is False, so a range test written as two
    comparisons waves it through. `inf` was always caught by the same line, so
    the asymmetry was unintended: a NaN prior passed check(), reached every
    posterior, and was emitted as the bare token NaN, which is not JSON."""
    g = CausalGraph("nan")
    a = g.add_variable("A")
    with pytest.raises(ValueError, match="not a number"):
        a.set_prior(float("nan"))

    b = g.add_variable("B")
    a.set_prior(0.5)
    a.causes(b)
    with pytest.raises(ValueError, match="not a number"):
        b.set_cpd({(False,): 0.2, (True,): float("nan")})


def test_structured_cpds_really_are_valid_in_every_row():
    """The claim the cheap `validate()` overrides rest on, measured.

    IndependentEvidence, logical.* and noisy.* each skip the row-by-row walk,
    because their rows are valid by construction. That is an assertion about
    arithmetic, and an assertion about arithmetic is worth a test: here the full
    walk is run against small instances of every form, including the awkward
    parameters -- a leak at the top of its range, activations at both ends, and
    weights of both signs.

    If any of these ever stops being true, the cheap override becomes a hole
    rather than an optimisation, and this is the only thing that would say so.
    """
    from probability_flow import IndependentEvidence, logical, noisy
    from probability_flow.cpd import CPD

    def built(make, n=3, definitional=False):
        g = CausalGraph("structured")
        ps = [g.add_variable(f"P{i}") for i in range(n)]
        for p in ps:
            p.set_prior(0.5)
        h = g.add_definition("H") if definitional else g.add_variable("H")
        for p in ps:
            (p.constitutes if definitional else p.causes)(h)
        h.set_cpd(make(ps))
        return h.cpd

    cases = [
        (lambda ps: IndependentEvidence(0.5, {ps[0]: 0.0, ps[1]: 9.9, ps[2]: -9.9}), False),
        (lambda ps: IndependentEvidence(0.001, {p: 40.0 for p in ps}), False),
        (lambda ps: IndependentEvidence(0.999, {p: -40.0 for p in ps}), False),
        (lambda ps: noisy.And({p: 1.0 for p in ps}), False),
        (lambda ps: noisy.And({p: 0.0 for p in ps}), False),
        (lambda ps: noisy.Or({ps[0]: 0.0, ps[1]: 1.0, ps[2]: 0.5}, leak=0.999), False),
        (lambda ps: logical.And(over=ps), True),
        (lambda ps: logical.Or(over=ps, leak=0.999), True),
        (lambda ps: logical.Exactly(2, over=ps), True),
        (lambda ps: logical.AtMost(0, over=ps, leak=0.5), True),
    ]
    for make, definitional in cases:
        cpd = built(make, definitional=definitional)
        # the FULL walk, the one the override skips
        CPD.validate(cpd)
        for assignment, dist in cpd.rows():
            assert len(dist) == 2
            assert all(0.0 <= p <= 1.0 for p in dist), (cpd, assignment, dist)
            assert sum(dist) == pytest.approx(1.0, abs=1e-12), (cpd, assignment)


def test_a_thirty_parent_additive_node_is_constructible():
    """set_cpd used to call the row-by-row validate, so attaching an additive CPD
    cost 2**parents -- two seconds at eighteen parents and hours at thirty. The
    one representation whose purpose is to describe a wide node without a table
    was building one on the way in."""
    from probability_flow import IndependentEvidence

    g = CausalGraph("wide")
    parents = [g.add_variable(f"P{i}") for i in range(30)]
    for p in parents:
        p.set_prior(0.5)
    h = g.add_variable("H")
    for p in parents:
        p.causes(h)
    h.set_cpd(IndependentEvidence(0.1, {p: 1.0 for p in parents}))
    assert len(h.cpd.parents) == 30
    # and it still answers for one assignment without materialising the rest
    assert sum(h.cpd.distribution(tuple([1] * 30))) == pytest.approx(1.0)
