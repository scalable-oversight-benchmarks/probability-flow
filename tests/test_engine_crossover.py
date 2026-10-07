"""The two ceilings disagree in opposite directions, and that is the regression.

Enumeration costs the JOINT: the product over every unobserved variable.
Elimination costs the LARGEST CLIQUE: whatever the densest neighbourhood is.
These are unrelated numbers, and the pair below is the cheapest demonstration:

    narrow_cliques()   30 variables, in-degree 2, largest factor         8
    wide_clique()      14 variables, one 10-parent node, factor     2,048

Enumeration REFUSES the first and ACCEPTS the second. Elimination finds the first
trivial and the second its hardest case here. More variables is the easy graph
for a factor engine and impossible for the enumerator; fewer variables is
comfortable for the enumerator and the harder one for the factor engines.

Anyone reintroducing a variable-count ceiling on the new engines breaks this file.

DEFINED HERE rather than loaded from a shipped document, deliberately. The shapes
are what matter and the prose is not: a graph built to stress a solver is not a
graph whose causal links anyone has stood behind, and an example in the repo
implies someone has. Alex's call, and the right one -- these are test fixtures
wearing no story at all.
"""

import pytest

from probability_flow import CausalGraph, IndependentEvidence, eliminate, junction

TOLERANCE = 1e-12


def narrow_cliques():
    """30 variables, each taking its parent AND its grandparent.

    In-degree 2, and the treewidth stays at 2 because those two are already
    adjacent, so moralising adds no edge anybody did not already have. The
    largest clique is a node with its parent and grandparent: 8 entries. The
    joint is 2**30.
    """
    g = CausalGraph("narrow")
    made = []
    for i in range(30):
        v = g.add_variable(f"N{i}")
        parents = [made[j] for j in (i - 1, i - 2) if j >= 0]
        if not parents:
            v.set_prior(0.3)
        else:
            for p in parents:
                p.causes(v)
            v.set_cpd(IndependentEvidence(
                0.25, {p: 1.6 - 0.5 * k for k, p in enumerate(parents)}))
        made.append(v)
    g.hypothesis = made[-1]
    return g


def wide_clique(parents=10):
    """14 variables, one of which has ten parents: an 11-clique on its own.

    The joint is 2**14, which enumeration accepts comfortably. The largest factor
    is 2**11, which is what elimination pays. Node count deliberately modest: the
    cost here is clique WIDTH, and the two want separating.
    """
    g = CausalGraph("wide")
    roots = []
    for i in range(parents):
        v = g.add_variable(f"R{i}")
        v.set_prior(0.25 + 0.4 * (i % 2))      # stays in range at any width
        roots.append(v)
    hub = g.add_variable("HUB")
    for p in roots:
        p.causes(hub)
    hub.set_cpd(IndependentEvidence(
        0.1, {p: 2.0 - 0.3 * (i % 5) for i, p in enumerate(roots)}))

    tail = [hub]
    for i in range(3):
        v = g.add_variable(f"T{i}")
        source = tail[-1]
        source.causes(v)
        v.set_cpd(IndependentEvidence(0.2, {source: 1.1}))
        tail.append(v)
    g.hypothesis = tail[-1]
    return g


# -- the crossover -----------------------------------------------------------

def test_the_two_ceilings_disagree_in_opposite_directions():
    narrow, wide = narrow_cliques(), wide_clique()

    assert len(narrow) > len(wide)
    assert eliminate.cost(narrow, narrow.hypothesis) < eliminate.cost(
        wide, wide.hypothesis)

    with pytest.raises(ValueError, match="unobserved variables"):
        narrow.hypothesis.posterior(engine="enumeration")       # 2**30
    assert 0.0 < wide.hypothesis.posterior(engine="enumeration").p_true < 1.0   # 2**14

    for g in (narrow, wide):
        assert 0.0 < eliminate.posterior(g, g.hypothesis).p_true < 1.0
        assert len(junction.marginals(g)) == len(g)


def test_the_costs_are_what_the_shapes_predict():
    assert eliminate.cost(narrow_cliques(), narrow_cliques().hypothesis) == 8
    assert eliminate.cost(wide_clique(), wide_clique().hypothesis) == 2048


def test_the_two_factor_engines_agree_to_machine_epsilon():
    """Tighter than the 1e-12 bar on purpose: they share the triangulation and
    the arithmetic, so a gap between them is a bug in the tree or the second pass
    rather than a rounding difference."""
    for g in (narrow_cliques(), wide_clique()):
        tree = junction.marginals(g)
        for v in g.variables:
            assert tree[v].probabilities == pytest.approx(
                eliminate.posterior(g, v).probabilities, abs=1e-14), v.name


def test_both_engines_agree_with_the_enumerator_where_it_can_run():
    g = wide_clique()
    expected = g.marginals(engine="enumeration")
    tree = junction.marginals(g)
    for v in g.variables:
        assert tree[v].probabilities == pytest.approx(
            expected[v].probabilities, abs=TOLERANCE), v.name
        assert eliminate.posterior(g, v).probabilities == pytest.approx(
            expected[v].probabilities, abs=TOLERANCE), v.name


# -- cost() must be answerable on the graphs most likely to need it ----------

def test_cost_is_cheap_where_the_ANSWER_is_astronomical():
    """The one consumer asks `cost` precisely when a graph looks expensive, so
    the call cannot itself be expensive in the same parameter. It was: it built
    every factor before walking the order, and materialisation is 2**k in a
    node's parent count. Measured at 2.24 s for twenty parents against 0.0014 for
    the walk, so the graphs most likely to refuse were the ones where asking why
    hung the caller."""
    import time

    g = wide_clique(parents=30)
    start = time.perf_counter()
    answer = eliminate.cost(g, g.hypothesis)
    elapsed = time.perf_counter() - start

    assert answer == 2 ** 31, answer
    assert answer > eliminate.MAX_FACTOR_ENTRIES
    assert elapsed < 1.0, (
        f"cost() took {elapsed:.2f}s on a 30-parent node; it is materialising "
        "factors again rather than walking scopes"
    )


def test_cost_agrees_with_what_elimination_actually_builds():
    from probability_flow.eliminate import _factors_for, largest_factor

    for g in (narrow_cliques(), wide_clique()):
        from_factors = largest_factor(
            g, [f.variables for f in _factors_for(g, {}, set())],
            keep=(g.hypothesis,))
        assert eliminate.cost(g, g.hypothesis) == from_factors


# -- what the bar means at scale ---------------------------------------------

def test_the_ORACLE_is_the_least_accurate_of_the_three_on_a_large_joint():
    """Measured against exact rational arithmetic, not inferred.

    The enumerator is the most obviously correct implementation, which is what an
    oracle is for. It is not the most accurate one: it sums the whole joint into
    a single accumulator under one global scale, where the factor engines sum far
    fewer terms per operation and rescale per factor.

    This sets what the 1e-12 bar means. Below about 2**18 terms it is a statement
    about the engines. Above it, it becomes a statement about the oracle, and a
    disagreement there gets checked against exact arithmetic before anyone calls
    it a defect. The first time the bar was exceeded, this was why.
    """
    import itertools
    from fractions import Fraction

    g = wide_clique()
    h = g.hypothesis
    variables = list(g.variables)
    position = {id(v): i for i, v in enumerate(variables)}
    observed = {id(v): 0 for v in variables[:3]}
    obs = {variables[i]: variables[i].states[0] for i in range(3)}

    ranges = [(observed[id(v)],) if id(v) in observed else range(len(v.states))
              for v in variables]
    totals, grand = [Fraction(0), Fraction(0)], Fraction(0)
    for assignment in itertools.product(*ranges):
        weight = Fraction(1)
        for i, v in enumerate(variables):
            key = tuple(assignment[position[id(p)]] for p in g._parents(v))
            weight *= Fraction(g._cpd(v).distribution(key)[assignment[i]])
            if weight == 0:
                break
        if weight == 0:
            continue
        grand += weight
        totals[assignment[position[id(h)]]] += weight
    exact = float(totals[1] / grand)

    errors = {
        "enumerator": abs(h.posterior(obs, engine="enumeration").p_true - exact),
        "elimination": abs(eliminate.posterior(g, h, obs).p_true - exact),
        "junction tree": abs(junction.marginals(g, obs)[h].p_true - exact),
    }
    assert errors["enumerator"] >= errors["elimination"], errors
    assert errors["enumerator"] >= errors["junction tree"], errors
    for name, err in errors.items():
        assert err < 1e-13, f"{name} is off by {err:.3e}"
