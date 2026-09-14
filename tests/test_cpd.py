import pytest

from probability_flow import Table, Variable


def test_prior_is_the_zero_parent_case():
    x = Variable("X")
    cpd = Table.prior(x, 0.25)
    assert cpd.parents == ()
    assert cpd.distribution(()) == (0.75, 0.25)


def test_scalar_shorthand_means_p_of_last_state():
    x, y = Variable("X"), Variable("Y")
    cpd = Table(y, [x], {("false",): 0.1, ("true",): 0.8})
    assert cpd.distribution((0,)) == pytest.approx((0.9, 0.1))
    assert cpd.distribution((1,)) == pytest.approx((0.2, 0.8))


def test_missing_rows_are_named():
    x, y, z = Variable("X"), Variable("Y"), Variable("Z")
    with pytest.raises(ValueError, match="missing 2 row"):
        Table(z, [x, y], {("false", "false"): 0.1, ("true", "true"): 0.9})


def test_rows_must_be_distributions():
    x, y = Variable("X"), Variable("Y")
    with pytest.raises(ValueError, match="sums to"):
        Table(y, [x], {("false",): (0.3, 0.3), ("true",): (0.5, 0.5)})
    with pytest.raises(ValueError, match="outside"):
        Table(y, [x], {("false",): (1.5, -0.5), ("true",): (0.5, 0.5)})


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
    with pytest.raises(ValueError, match="has 1 entries but there are 2"):
        Table(z, [x, y], {("false",): 0.1})


def test_as_table_is_identity_for_a_table():
    x = Variable("X")
    cpd = Table.prior(x, 0.4)
    assert cpd.as_table() is cpd
