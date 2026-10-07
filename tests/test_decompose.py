"""D6: wide structured CPDs as chains, and the thing that must not change.

THE SUITE DOES NOT OTHERWISE TEST THIS. `random_graphs` caps a node at three
parents, which is below the threshold where a chain is cheaper than the table, so
every other test in the repo passed while both conjunctive chains were wrong by
0.55 and 0.48. These tests exist because that happened.

The only claim worth making is that a chain gives the SAME answer as the table it
replaces, so that is what is measured, per family, across widths.
"""

import random
import time

import pytest

from probability_flow import (
    CausalGraph,
    IndependentEvidence,
    eliminate,
    junction,
    logical,
    noisy,
)
from probability_flow.decompose import (
    MIN_PARENTS_TO_DECOMPOSE,
    Auxiliary,
    factors_for,
    scopes_for,
)

FAMILIES = ("noisy.Or", "noisy.And", "logical.Or", "logical.And")


def wide(family, k, seed=0, leak=0.1):
    rng = random.Random(seed)
    g = CausalGraph("wide")
    parents = [g.add_variable(f"P{i}") for i in range(k)]
    for p in parents:
        p.set_prior(round(rng.uniform(0.2, 0.8), 3))
    definitional = family.startswith("logical")
    h = g.add_definition("H") if definitional else g.add_variable("H")
    for p in parents:
        (p.constitutes if definitional else p.causes)(h)
    acts = {p: round(rng.uniform(0.05, 0.95), 3) for p in parents}
    h.set_cpd({
        "noisy.Or": lambda: noisy.Or(acts, leak=leak),
        "noisy.And": lambda: noisy.And(acts),
        "logical.Or": lambda: logical.Or(over=parents, leak=leak),
        "logical.And": lambda: logical.And(over=parents, leak=leak),
    }[family]())
    return g, parents, h


# -- the only claim that matters ---------------------------------------------

@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("k", [4, 5, 7, 10])
def test_the_chain_gives_THE_SAME_ANSWER_as_the_table(family, k):
    """Against enumeration, which still builds the 2**k table. This is the test
    that caught the inverted conjunctive rule: a disjunction fires out of the
    not-yet-fired state and a conjunction continues out of the still-holding one,
    and a signature that took a fire value and a carry value encoded the first
    shape for both."""
    g, parents, h = wide(family, k, seed=k)
    rng = random.Random(k)
    for trial in range(3):
        obs = {p: rng.choice((True, False))
               for p in parents if rng.random() < 0.4}
        table = h.posterior(obs, engine="enumeration").p_true
        chain = eliminate.posterior(g, h, obs).p_true
        assert chain == pytest.approx(table, abs=1e-12), (family, k, trial)


@pytest.mark.parametrize("family", FAMILIES)
def test_a_LEAK_AT_BOTH_ENDS_survives_the_chain(family):
    """A leaky conjunction lands on its leak rather than on zero, which is why the
    output link exists for every family even where it is the identity."""
    for leak in (0.0, 0.5, 0.999):
        g, parents, h = wide(family, 5, seed=3, leak=leak)
        table = h.posterior({}, engine="enumeration").p_true
        assert eliminate.posterior(g, h).p_true == pytest.approx(
            table, abs=1e-12), (family, leak)


@pytest.mark.parametrize("family", FAMILIES)
def test_the_junction_tree_agrees_too_and_answers_only_real_variables(family):
    g, parents, h = wide(family, 6, seed=6)
    tree = junction.marginals(g)
    assert set(tree) == set(g.variables), "an auxiliary reached the answer"
    assert not any(isinstance(v, Auxiliary) for v in tree)
    for v in g.variables:
        assert tree[v].probabilities == pytest.approx(
            v.posterior(engine="enumeration").probabilities, abs=1e-12), v.name


# -- what it buys, and where it stops ---------------------------------------

def test_a_thirty_parent_noisy_or_is_answerable_at_all():
    """2**31 entries as a table, eight as a chain. Enumeration refuses it."""
    g, parents, h = wide("noisy.Or", 30, seed=1)
    assert eliminate.cost(g, h) == 8
    with pytest.raises(ValueError, match="unobserved variables"):
        h.posterior(engine="enumeration")
    start = time.perf_counter()
    answer = eliminate.posterior(g, h).p_true
    assert 0.0 < answer < 1.0
    assert time.perf_counter() - start < 1.0


def test_an_ADDITIVE_node_is_NOT_decomposed_and_that_is_not_a_gap():
    """Its running state is the partial sum of the weights, and with weights in
    general position all 2**k subset sums are distinct -- so an auxiliary carrying
    that sum needs one state per value and the chain IS the table. Noisy-OR
    decomposes because it is a causal-independence model; a logistic form is not
    one. A wide additive node stays exponential, and making one cheap is a
    modelling decision rather than an implementation one.
    """
    g = CausalGraph("additive")
    parents = [g.add_variable(f"P{i}") for i in range(12)]
    for p in parents:
        p.set_prior(0.5)
    h = g.add_variable("H")
    for p in parents:
        p.causes(h)
    h.set_cpd(IndependentEvidence(0.1, {p: 1.0 + i for i, p in enumerate(parents)}))

    assert len(factors_for(h, h.cpd)) == 1, "an additive node was chained"
    assert eliminate.cost(g, h) == 2 ** 13


def test_a_COUNTED_predicate_falls_back_rather_than_being_chained_wrong():
    """Its running state is the COUNT, not one bit, so its chain needs k+1 states
    per link. Polynomial and worth having; not built, so it takes the table and
    stays correct."""
    g = CausalGraph("counted")
    parents = [g.add_variable(f"P{i}") for i in range(6)]
    for p in parents:
        p.set_prior(0.5)
    d = g.add_definition("D")
    for p in parents:
        p.constitutes(d)
    d.set_cpd(logical.Exactly(2, over=parents))

    assert len(factors_for(d, d.cpd)) == 1, "a counted predicate was chained"
    assert eliminate.posterior(g, d).p_true == pytest.approx(
        d.posterior(engine="enumeration").p_true, abs=1e-12)


def test_the_threshold_is_where_a_chain_stops_being_cheaper():
    """Below it the table is smaller than the chain that would replace it, so
    decomposing would cost rather than save."""
    for k in range(1, MIN_PARENTS_TO_DECOMPOSE):
        g, parents, h = wide("noisy.Or", k, seed=k) if k > 1 else (None, None, None)
        if g is None:
            continue
        assert len(factors_for(h, h.cpd)) == 1, k
    g, parents, h = wide("noisy.Or", MIN_PARENTS_TO_DECOMPOSE, seed=9)
    assert len(factors_for(h, h.cpd)) > 1


# -- the two builders must not drift apart ----------------------------------

@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("k", [3, 4, 8])
def test_scopes_for_AGREES_with_factors_for_on_every_shape(family, k):
    """`scopes_for` exists because `factors_for` materialises 2**k entries, so
    asking it merely for variable sets reintroduced the defect #28 and cost() both
    were. Two functions, one answer, and this is what keeps them honest -- the
    same relationship the three min-fill copies had before `ordering` existed."""
    g, parents, h = wide(family, k, seed=k)
    built = [f.variables for f in factors_for(h, h.cpd)]
    declared = scopes_for(h, h.cpd)
    assert len(built) == len(declared)
    for a, b in zip(built, declared):
        assert [len(v.states) for v in a] == [len(v.states) for v in b]
        assert [type(v).__name__ for v in a] == [type(v).__name__ for v in b]


def test_cost_reports_the_chain_and_not_the_table():
    """Measured before the fix: cost() called factors_for and so built the thing
    it was asked to price."""
    g, parents, h = wide("noisy.Or", 20, seed=2)
    start = time.perf_counter()
    answer = eliminate.cost(g, h)
    assert answer == 8
    assert time.perf_counter() - start < 1.0
