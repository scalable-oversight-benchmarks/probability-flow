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
