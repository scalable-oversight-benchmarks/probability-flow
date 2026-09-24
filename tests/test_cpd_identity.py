"""A round-trip must preserve the CPD's authored form.

There is no serialiser yet. This pins the invariant one will have to satisfy,
and demonstrates the specific trap, because the trap is invisible today:

    Table.as_table() returns SELF.

So a serialiser written as `cpd.as_table()` is indistinguishable from correct on
a corpus that contains only Tables -- every test passes, every round-trip is
exact -- and stays that way until the first structured CPD class lands, at which
point it silently flattens every one of them. It is dormant by construction
rather than catchable by testing, which is why the invariant is asserted here
before the serialiser exists rather than after.

`{"type": "table"}` must mean AUTHORED as an explicit table, never COMPILED to
one. A tag that means the latter is the same failure as a field named `lr`
holding an odds ratio: one name, two meanings, no error raised.
"""

import pytest

from probability_flow import CPD, CausalGraph, Table, Variable


class Doubling(CPD):
    """A stand-in for a structured CPD (noisy.Or and friends, when they land).

    It is parameterised rather than tabulated -- one number, whatever the fan-in
    -- which is exactly the structure a serialiser must not throw away.
    """

    def __init__(self, child, parents, strength):
        self.child = child
        self.parents = tuple(parents)
        self.strength = strength

    def distribution(self, assignment):
        p = self.strength if any(assignment) else 1 - self.strength
        return (1 - p, p)


# -- the two candidate serialisers ---------------------------------------


def naive_round_trip(cpd):
    """What a serialiser reaches for. Correct-looking, and wrong."""
    t = cpd.as_table()
    return Table(t.child, t.parents, dict(t.rows()), _keys_are_indices=True)


def faithful_round_trip(cpd):
    """Preserves the authored form."""
    if isinstance(cpd, Doubling):
        return Doubling(cpd.child, cpd.parents, cpd.strength)
    t = cpd.as_table()
    return Table(t.child, t.parents, dict(t.rows()), _keys_are_indices=True)


# -- the invariant --------------------------------------------------------


def structured():
    child = Variable("C")
    parents = (Variable("A"), Variable("B"))
    return Doubling(child, parents, 0.8)


def tabular():
    child = Variable("C")
    parent = Variable("A")
    return Table(child, [parent], {(True,): 0.8, (False,): 0.2})


@pytest.mark.parametrize("make", [tabular, structured], ids=["table", "structured"])
def test_a_round_trip_must_preserve_the_cpd_type(make):
    cpd = make()
    assert type(faithful_round_trip(cpd)) is type(cpd)


def test_the_naive_serialiser_looks_correct_on_tables():
    """Which is the whole problem: this passes."""
    cpd = tabular()
    assert type(naive_round_trip(cpd)) is type(cpd)


def test_the_naive_serialiser_silently_flattens_a_structured_cpd():
    """And this is what it does the day a structured class lands."""
    cpd = structured()
    assert type(naive_round_trip(cpd)) is not type(cpd)
    assert isinstance(naive_round_trip(cpd), Table)


def test_flattening_preserves_the_numbers_which_is_why_it_is_missable():
    """The values survive intact. Only the structure is lost, so nothing that
    checks probabilities would notice."""
    cpd = structured()
    flat = naive_round_trip(cpd)
    for assignment, dist in cpd.rows():
        assert flat.distribution(assignment) == pytest.approx(dist)


def test_as_table_returns_self_for_a_table():
    """The mechanism that hides the bug."""
    cpd = tabular()
    assert cpd.as_table() is cpd


def test_a_structured_cpd_works_in_a_real_graph():
    """So the stand-in is not a strawman -- it computes."""
    g = CausalGraph()
    a, b = g.add_variable("A"), g.add_variable("B")
    c = g.add_variable("C")
    a.set_prior(0.3)
    b.set_prior(0.4)
    a.causes(c)
    b.causes(c)
    g.set_cpd(c, Doubling(c, (a, b), 0.8))
    assert 0.0 < float(c.posterior()) < 1.0
