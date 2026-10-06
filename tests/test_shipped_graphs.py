"""The renderer's hand-built graphs, as a crossover regression.

These live outside the repo, in a shared assets directory, so every test here
skips when they are absent rather than failing. They earn their place because
they are the one pair where the two ceilings disagree in OPPOSITE directions:

    forgery-30     30 structural nodes, largest factor     16
    diversion-21   21 structural nodes, largest factor  2,048

Enumeration refuses the first and accepts the second. Elimination finds the first
trivial and the second its hardest case so far. A graph with MORE variables is the
easy one for a factor engine and impossible for the enumerator; a graph with fewer
is comfortable for the enumerator and harder for the factor engines. Anyone
reintroducing a variable-count ceiling on the new engines breaks this file.

Not generated. A random DAG has whatever treewidth it was told to have; these have
whatever a plausible causal story produces, which is the quantity that matters.
"""

import pathlib

import pytest

from probability_flow import CausalGraph, eliminate, junction

ASSETS = pathlib.Path(
    "/Users/alexroman/projects/debate_research/assets/causal-graphs")
TOLERANCE = 1e-12


def _load(name):
    path = ASSETS / name
    if not path.exists():
        pytest.skip(f"{name} is not on this machine")
    return CausalGraph.from_json(path.read_text())


@pytest.mark.parametrize("name, expected_cost", [
    ("forgery-30.json", 16),
    ("dive-16.json", 16),
    ("diversion-21.json", 2048),
])
def test_the_cost_predicate_reports_the_largest_factor(name, expected_cost):
    """Pinned, because the whole argument of #12 is that this number and the
    variable count are unrelated."""
    g = _load(name)
    assert eliminate.cost(g, g.hypothesis) == expected_cost


def test_enumeration_refuses_the_WIDER_graph_and_accepts_the_NARROWER_one():
    """The crossover, stated as the two ceilings disagreeing."""
    forgery = _load("forgery-30.json")
    diversion = _load("diversion-21.json")

    assert len(forgery) > len(diversion)
    assert eliminate.cost(forgery, forgery.hypothesis) < eliminate.cost(
        diversion, diversion.hypothesis)

    with pytest.raises(ValueError, match="unobserved variables"):
        forgery.hypothesis.posterior()
    assert 0.0 < diversion.hypothesis.posterior().p_true < 1.0

    for g in (forgery, diversion):
        assert 0.0 < eliminate.posterior(g, g.hypothesis).p_true < 1.0
        assert len(junction.marginals(g)) == len(g)


def test_the_two_factor_engines_agree_with_each_other_to_machine_epsilon():
    """Tighter than the 1e-12 bar on purpose. They share the triangulation and
    the arithmetic, so a gap between them is a bug in the tree or the second
    pass rather than a rounding difference."""
    for name in ("forgery-30.json", "dive-16.json", "diversion-21.json"):
        g = _load(name)
        tree = junction.marginals(g)
        for v in g.variables:
            assert tree[v].probabilities == pytest.approx(
                eliminate.posterior(g, v).probabilities, abs=1e-14), f"{name}: {v.name}"


def test_the_engines_agree_with_the_enumerator_where_it_can_run():
    """On dive-16 only. diversion-21 is deliberately NOT here: at 2**21 terms the
    enumerator's own accumulation error exceeds the 1e-12 bar, and measured
    against exact rational arithmetic the factor engines are the accurate ones.
    See test_oracle_precision below; comparing there would be pinning the
    oracle's drift rather than the engines' correctness."""
    g = _load("dive-16.json")
    expected = g.marginals()
    tree = junction.marginals(g)
    for v in g.variables:
        assert tree[v].probabilities == pytest.approx(
            expected[v].probabilities, abs=TOLERANCE), v.name
        assert eliminate.posterior(g, v).probabilities == pytest.approx(
            expected[v].probabilities, abs=TOLERANCE), v.name


def test_the_ORACLE_is_the_least_accurate_of_the_three_on_a_large_joint():
    """Measured against exact rational arithmetic, not inferred.

    The enumerator is the most obviously correct implementation, which is what an
    oracle is for. It is not the most accurate one: it sums the whole joint into
    a single accumulator with one global scale, where the factor engines sum far
    fewer terms per operation and rescale per factor.

    This matters because it sets what the 1e-12 bar means. Below about 2**18
    terms the bar is a statement about the engines. Above it, it becomes a
    statement about the oracle, and a disagreement there should be checked
    against exact arithmetic before anyone calls it a defect.
    """
    import itertools
    import random
    from fractions import Fraction

    g = _load("diversion-21.json")
    h = g.hypothesis
    rng = random.Random(7)
    pool = [v for v in g.variables if v is not h and not v.is_observed]
    obs = {v: rng.choice(v.states) for v in rng.sample(pool, 9)}

    variables = list(g.variables)
    position = {id(v): i for i, v in enumerate(variables)}
    fixed = {id(v): v.index(s) for v, s in obs.items()}
    for v in variables:
        if v.is_observed:
            fixed[id(v)] = v.index(v.observed)
    ranges = [(fixed[id(v)],) if id(v) in fixed else range(len(v.states))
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
        "enumerator": abs(h.posterior(obs).p_true - exact),
        "elimination": abs(eliminate.posterior(g, h, obs).p_true - exact),
        "junction tree": abs(junction.marginals(g, obs)[h].p_true - exact),
    }
    assert errors["enumerator"] > errors["elimination"], errors
    assert errors["enumerator"] > errors["junction tree"], errors
    for name, err in errors.items():
        assert err < 1e-13, f"{name} is off by {err:.3e}"


# -- cost() must be answerable on the graphs most likely to need it -----------

def test_cost_is_cheap_at_an_in_degree_that_makes_the_ANSWER_astronomical():
    """The one consumer asks `cost` precisely when a graph looks expensive, so
    the call cannot itself be expensive in the same parameter.

    It was. `cost` built every factor before walking the order, and
    materialisation is 2**k in a node's parent count: measured at 2.24 seconds
    for twenty parents against 0.0014 for the walk. The graphs most likely to
    refuse were the ones where asking why hung the caller, and a hung drawing is
    worse than an unexplained one.

    Nothing the order or the estimate needs is a VALUE -- only which variables
    sit together -- so the scopes are computed without the rows.
    """
    import time

    from probability_flow import CausalGraph, IndependentEvidence

    g = CausalGraph("wide")
    parents = [g.add_variable(f"P{i}") for i in range(30)]
    for p in parents:
        p.set_prior(0.5)
    h = g.add_variable("H")
    for p in parents:
        p.causes(h)
    h.set_cpd(IndependentEvidence(0.1, {p: 1.0 for p in parents}))

    start = time.perf_counter()
    answer = eliminate.cost(g, h)
    elapsed = time.perf_counter() - start

    assert answer == 2 ** 31, answer          # astronomically over the limit
    assert answer > eliminate.MAX_FACTOR_ENTRIES
    assert elapsed < 1.0, (
        f"cost() took {elapsed:.2f}s on a 30-parent node; it is materialising "
        "factors again rather than walking scopes"
    )


def test_cost_agrees_with_what_elimination_actually_builds():
    """The cheap path and the real path must report the same number, or `cost`
    is answering a different question from the one it is asked."""
    from probability_flow.eliminate import _factors_for, largest_factor

    for name in ("forgery-30.json", "dive-16.json", "diversion-21.json"):
        g = _load(name)
        from_factors = largest_factor(
            g, [f.variables for f in _factors_for(g, {}, set())],
            keep=(g.hypothesis,))
        assert eliminate.cost(g, g.hypothesis) == from_factors, name
