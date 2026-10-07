"""Differential testing of the inference engine against an independent reference.

The shipped enumerator is the oracle every future engine gets checked against,
so it had better be right itself. This file checks it the only way that does not
just re-run its own reasoning: a second implementation, written to be obvious
rather than fast, compared on hundreds of generated graphs.

`brute_force` below deliberately shares nothing with `inference.py`:

    inference.py                        brute_force
    ----------------------------------  ----------------------------------
    log domain, running rescale         plain products
    drops unobserved evidence nodes,    keeps every variable in the joint
      then recovers them from a parent
    requires topological order          any order; reads parents by position
    one CPD lookup per topological slot one lookup per variable

Those are exactly the places a bug would live, and a disagreement localises to
one of them. When a faster engine lands it plugs into `compare_marginals` as a
third implementation and the same generated graphs cover it.
"""

from __future__ import annotations

import itertools

import pytest
from random_graphs import random_graph, random_observations

from probability_flow import from_json, to_json

TOLERANCE = 1e-12

# Brute force keeps every variable, so its joint is larger than the engine's.
# Graphs past this are skipped rather than run slowly.
MAX_REFERENCE_STATES = 1 << 15


def _fixed(graph, observations):
    out = {}
    for v in graph.variables:
        if v.is_observed:
            out[id(v)] = v.index(v.observed)
    for variable, state in (observations or {}).items():
        if state is None:
            out.pop(id(variable), None)
        else:
            out[id(variable)] = variable.index(state)
    return out


def brute_force(graph, observations=None):
    """P(v | observations) for every v, by summing the full joint.

    No log domain, no rescaling, no dropping of barren nodes, no topological
    order. Slow and transparent on purpose.
    """
    variables = list(graph.variables)
    position = {id(v): i for i, v in enumerate(variables)}
    fixed = _fixed(graph, observations)

    ranges = [
        (fixed[id(v)],) if id(v) in fixed else range(len(v.states))
        for v in variables
    ]
    totals = {id(v): [0.0] * len(v.states) for v in variables}
    evidence_total = 0.0

    for assignment in itertools.product(*ranges):
        weight = 1.0
        for i, v in enumerate(variables):
            key = tuple(assignment[position[id(p)]] for p in graph._parents(v))
            weight *= graph._cpd(v).distribution(key)[assignment[i]]
            if weight == 0.0:
                break
        if weight == 0.0:
            continue
        evidence_total += weight
        for i, v in enumerate(variables):
            totals[id(v)][assignment[i]] += weight

    if evidence_total == 0.0:
        return None                   # the engine is expected to refuse too
    return {
        v: tuple(t / evidence_total for t in totals[id(v)]) for v in variables
    }


def reference_size(graph):
    size = 1
    for v in graph.variables:
        size *= len(v.states)
    return size


def compare_marginals(seed, graph, observations, engine):
    """Run `engine` against brute force and report the worst disagreement.

    Disagreements are reported with the seed, the variable and both numbers,
    never absorbed into a looser tolerance.
    """
    expected = brute_force(graph, observations)
    if expected is None:
        with pytest.raises(ValueError, match="probability zero"):
            engine(graph, observations)
        return

    got = engine(graph, observations)
    worst, where = 0.0, None
    for v, want in expected.items():
        have = got[v].probabilities
        assert len(have) == len(want), f"seed {seed}: {v.name} state count"
        for state, (a, b) in zip(v.states, zip(have, want)):
            if abs(a - b) > worst:
                worst, where = abs(a - b), (v.name, state, a, b)
    if worst > TOLERANCE:
        name, state, a, b = where
        raise AssertionError(
            f"seed {seed}: engine and brute force disagree on "
            f"P({name}={state}): engine {a!r}, reference {b!r}, "
            f"difference {worst:.3g} (tolerance {TOLERANCE:g})"
        )


SEEDS = list(range(120))


@pytest.mark.parametrize("seed", SEEDS)
def test_engine_agrees_with_brute_force(seed):
    g = random_graph(seed)
    if reference_size(g) > MAX_REFERENCE_STATES:
        pytest.skip("reference joint too large")
    obs = random_observations(seed, g)
    compare_marginals(seed, g, obs, lambda graph, o: graph.marginals(o))


@pytest.mark.parametrize("seed", SEEDS[:60])
def test_engine_agrees_when_tables_contain_exact_zeros(seed):
    """Structural zeros are where an engine's normalisation shows its seams."""
    g = random_graph(seed, zeros=True)
    if reference_size(g) > MAX_REFERENCE_STATES:
        pytest.skip("reference joint too large")
    obs = random_observations(seed, g)
    compare_marginals(seed, g, obs, lambda graph, o: graph.marginals(o))


@pytest.mark.parametrize("seed", SEEDS[:60])
def test_engine_agrees_with_no_observations(seed):
    g = random_graph(seed)
    if reference_size(g) > MAX_REFERENCE_STATES:
        pytest.skip("reference joint too large")
    compare_marginals(seed, g, None, lambda graph, o: graph.marginals(o))


@pytest.mark.parametrize("seed", SEEDS[:60])
def test_single_query_agrees_with_the_all_variable_pass(seed):
    """`posterior` and `marginals` are separate code paths through the same sum."""
    g = random_graph(seed)
    if reference_size(g) > MAX_REFERENCE_STATES:
        pytest.skip("reference joint too large")
    obs = random_observations(seed, g)
    try:
        every = g.marginals(obs)
    except ValueError as e:
        if "probability zero" in str(e):
            pytest.skip("impossible observations")
        raise
    for v in g.variables:
        assert v.posterior(obs).probabilities == pytest.approx(
            every[v].probabilities, abs=TOLERANCE
        ), f"seed {seed}: {v.name}"


@pytest.mark.parametrize("seed", SEEDS[:60])
def test_marginals_are_distributions(seed):
    g = random_graph(seed)
    if reference_size(g) > MAX_REFERENCE_STATES:
        pytest.skip("reference joint too large")
    obs = random_observations(seed, g)
    try:
        every = g.marginals(obs)
    except ValueError as e:
        if "probability zero" in str(e):
            pytest.skip("impossible observations")
        raise
    for v, d in every.items():
        assert sum(d.probabilities) == pytest.approx(1.0, abs=1e-12), v.name
        assert all(p >= 0.0 for p in d.probabilities), v.name
        assert d.is_exact is True


@pytest.mark.parametrize("seed", SEEDS[:60])
def test_an_observed_variable_is_a_point_mass(seed):
    g = random_graph(seed)
    if reference_size(g) > MAX_REFERENCE_STATES:
        pytest.skip("reference joint too large")
    obs = random_observations(seed, g)
    if not obs:
        pytest.skip("nothing observed")
    try:
        every = g.marginals(obs)
    except ValueError as e:
        if "probability zero" in str(e):
            pytest.skip("impossible observations")
        raise
    for v, state in obs.items():
        assert every[v].p(state) == pytest.approx(1.0, abs=1e-12), v.name


@pytest.mark.parametrize("seed", SEEDS[:40])
def test_the_same_query_twice_gives_the_same_bits(seed):
    """Not float tolerance: identical. An engine that reorders internally
    between runs would show up here and nowhere else."""
    g = random_graph(seed)
    if reference_size(g) > MAX_REFERENCE_STATES:
        pytest.skip("reference joint too large")
    obs = random_observations(seed, g)
    try:
        first = {v: d.probabilities for v, d in g.marginals(obs).items()}
    except ValueError as e:
        if "probability zero" in str(e):
            pytest.skip("impossible observations")
        raise
    second = {v: d.probabilities for v, d in g.marginals(obs).items()}
    assert first == second


@pytest.mark.parametrize("seed", SEEDS[:40])
def test_a_round_trip_through_json_preserves_every_marginal(seed):
    """Serialisation is tested elsewhere against the document; here it is tested
    against the arithmetic, which is the property anyone actually depends on."""
    g = random_graph(seed)
    if reference_size(g) > MAX_REFERENCE_STATES:
        pytest.skip("reference joint too large")
    obs = random_observations(seed, g)
    try:
        before = g.marginals(obs)
    except ValueError as e:
        if "probability zero" in str(e):
            pytest.skip("impossible observations")
        raise

    back = from_json(to_json(g))
    by_name = {v.name: s for v, s in obs.items()}
    after = back.marginals({back.by_name(n): s for n, s in by_name.items()})

    for v, d in before.items():
        assert after[back.by_name(v.name)].probabilities == pytest.approx(
            d.probabilities, abs=TOLERANCE
        ), f"seed {seed}: {v.name}"


@pytest.mark.parametrize("seed", SEEDS[:40])
def test_a_round_trip_is_a_textual_no_op_on_a_generated_graph(seed):
    """Byte-equality, not just equality of answers.

    The generator gives some graphs a hypothesis and metadata at both levels, so
    this covers the 1.1 fields across many shapes rather than on the two
    hand-built documents. Canonical emission means the second write must equal
    the first, and anything the reader drops shows up here as a shorter file.
    """
    g = random_graph(seed)
    once = to_json(g)
    assert to_json(from_json(once)) == once, f"seed {seed}"


@pytest.mark.parametrize("seed", SEEDS[:40])
def test_the_hypothesis_and_metadata_survive_a_generated_round_trip(seed):
    """The companion to the byte check: equality of bytes would also hold if
    BOTH sides dropped a field, so assert the values came back."""
    g = random_graph(seed)
    back = from_json(to_json(g))

    if g.hypothesis is None:
        assert back.hypothesis is None
    else:
        assert back.hypothesis.id == g.hypothesis.id
    assert back.metadata == g.metadata
    for v in g.variables:
        assert back.by_id(v.id).metadata == v.metadata, f"seed {seed}: {v.name}"


# ===========================================================================
# The elimination core, as a THIRD implementation on the same generated graphs.
#
# This is what the harness was built for. `brute_force` validated the enumerator;
# the enumerator now validates this. Three implementations sharing nothing but the
# CPD interface, and a disagreement localises to whichever pair disagrees.
#
# Not wired into posterior() or marginals(): see docs/engine-decisions.md D6.

from probability_flow import eliminate  # noqa: E402


def eliminate_marginals(graph, observations):
    """Every variable's marginal, by running elimination once per variable.

    Deliberately the slow spelling. D1 settled that `marginals` keeps the
    enumerator below the ceiling and gets a junction tree above it, because n runs
    of elimination is the wrong tool for exactly that operation. Here it is the
    right tool, because it exercises the elimination path on EVERY variable of
    every generated graph rather than only on one.
    """
    return {v: eliminate.posterior(graph, v, observations) for v in graph.variables}


@pytest.mark.parametrize("seed", SEEDS)
def test_elimination_agrees_with_brute_force(seed):
    g = random_graph(seed)
    if reference_size(g) > MAX_REFERENCE_STATES:
        pytest.skip("reference joint too large")
    obs = random_observations(seed, g)
    compare_marginals(seed, g, obs, eliminate_marginals)


@pytest.mark.parametrize("seed", SEEDS[:60])
def test_elimination_agrees_when_tables_contain_exact_zeros(seed):
    """Structural zeros are -inf in a log-domain factor, and the places that can
    go wrong are the product, the log-sum-exp and the rescale. A row that is
    entirely -inf has to stay -inf rather than becoming nan."""
    g = random_graph(seed, zeros=True)
    if reference_size(g) > MAX_REFERENCE_STATES:
        pytest.skip("reference joint too large")
    obs = random_observations(seed, g)
    compare_marginals(seed, g, obs, eliminate_marginals)


@pytest.mark.parametrize("seed", SEEDS[:60])
def test_elimination_agrees_with_the_enumerator_variable_by_variable(seed):
    """Against the ORACLE rather than against brute force, which is the
    comparison a new engine is actually held to."""
    g = random_graph(seed)
    if reference_size(g) > MAX_REFERENCE_STATES:
        pytest.skip("reference joint too large")
    obs = random_observations(seed, g)
    try:
        expected = g.marginals(obs)
    except ValueError as e:
        if "probability zero" in str(e):
            with pytest.raises(ValueError, match="probability zero"):
                eliminate.posterior(g, g.variables[0], obs)
            return
        raise
    for v in g.variables:
        got = eliminate.posterior(g, v, obs)
        assert got.probabilities == pytest.approx(
            expected[v].probabilities, abs=TOLERANCE
        ), f"seed {seed}: {v.name}"


@pytest.mark.parametrize("seed", SEEDS[:40])
def test_the_elimination_order_is_deterministic(seed):
    """Not float tolerance: identical. A tie broken on set iteration order would
    vary with object addresses between runs and show up only here."""
    g = random_graph(seed)
    if reference_size(g) > MAX_REFERENCE_STATES:
        pytest.skip("reference joint too large")
    obs = random_observations(seed, g)
    try:
        first = [eliminate.posterior(g, v, obs).probabilities for v in g.variables]
    except ValueError as e:
        if "probability zero" in str(e):
            pytest.skip("impossible observations")
        raise
    second = [eliminate.posterior(g, v, obs).probabilities for v in g.variables]
    assert first == second


def test_elimination_costs_the_largest_clique_and_not_the_joint():
    """The point of the exercise. A chain far past the enumeration ceiling has a
    largest clique of 4, so elimination answers it while enumeration refuses."""
    from probability_flow import CausalGraph

    g = CausalGraph("long chain")
    previous = None
    for i in range(60):
        v = g.add_variable(f"V{i}")
        if previous is None:
            v.set_prior(0.3)
        else:
            previous.causes(v)
            v.set_cpd({(False,): 0.2, (True,): 0.8})
        previous = v

    every = list(g.variables)
    with pytest.raises(ValueError, match="unobserved variables"):
        every[-1].posterior(engine="enumeration")                   # 2**60

    answer = eliminate.posterior(g, every[-1])     # elimination does not
    assert 0.0 < answer.p_true < 1.0
    assert sum(answer.probabilities) == pytest.approx(1.0)

    # and it agrees with the enumerator on the part the enumerator can reach
    short = CausalGraph("short chain")
    previous = None
    for i in range(12):
        v = short.add_variable(f"V{i}")
        if previous is None:
            v.set_prior(0.3)
        else:
            previous.causes(v)
            v.set_cpd({(False,): 0.2, (True,): 0.8})
        previous = v
    last = short.variables[-1]
    assert eliminate.posterior(short, last).p_true == pytest.approx(
        last.posterior(engine="enumeration").p_true, abs=TOLERANCE
    )


# ===========================================================================
# The junction tree, as a FOURTH implementation. Every marginal, two passes.
#
# It shares the triangulation with elimination and the arithmetic with both, so
# these tests are aimed at what is NOT shared: the clique set, the running
# intersection property the spanning tree is supposed to give, the one-factor-
# one-clique assignment, and the second pass.

from probability_flow import junction  # noqa: E402


@pytest.mark.parametrize("seed", SEEDS)
def test_the_junction_tree_agrees_with_brute_force(seed):
    g = random_graph(seed)
    if reference_size(g) > MAX_REFERENCE_STATES:
        pytest.skip("reference joint too large")
    obs = random_observations(seed, g)
    compare_marginals(seed, g, obs, lambda graph, o: junction.marginals(graph, o))


@pytest.mark.parametrize("seed", SEEDS[:60])
def test_the_junction_tree_agrees_when_tables_contain_exact_zeros(seed):
    """Shafer-Shenoy was chosen over Hugin precisely so there is no division to
    turn a structural -inf into a nan. This is the test that would catch it."""
    g = random_graph(seed, zeros=True)
    if reference_size(g) > MAX_REFERENCE_STATES:
        pytest.skip("reference joint too large")
    obs = random_observations(seed, g)
    compare_marginals(seed, g, obs, lambda graph, o: junction.marginals(graph, o))


@pytest.mark.parametrize("seed", SEEDS[:60])
def test_all_three_engines_agree_variable_by_variable(seed):
    """Enumeration, elimination and the junction tree on the same graph. They
    share the CPD interface and nothing else, so a disagreement names its pair."""
    g = random_graph(seed)
    if reference_size(g) > MAX_REFERENCE_STATES:
        pytest.skip("reference joint too large")
    obs = random_observations(seed, g)
    try:
        enumerated = g.marginals(obs)
    except ValueError as e:
        if "probability zero" in str(e):
            pytest.skip("impossible observations")
        raise
    tree = junction.marginals(g, obs)
    for v in g.variables:
        single = eliminate.posterior(g, v, obs)
        assert tree[v].probabilities == pytest.approx(
            enumerated[v].probabilities, abs=TOLERANCE), f"seed {seed}: jt vs enum, {v.name}"
        assert single.probabilities == pytest.approx(
            tree[v].probabilities, abs=TOLERANCE), f"seed {seed}: ve vs jt, {v.name}"


@pytest.mark.parametrize("seed", SEEDS[:60])
def test_the_junction_tree_answers_for_EVERY_variable(seed):
    """D3: barren-node dropping is an invisible optimisation, not a change in
    what the library answers. The dropped evidence nodes must come back."""
    g = random_graph(seed)
    if reference_size(g) > MAX_REFERENCE_STATES:
        pytest.skip("reference joint too large")
    obs = random_observations(seed, g)
    try:
        tree = junction.marginals(g, obs)
    except ValueError as e:
        if "probability zero" in str(e):
            pytest.skip("impossible observations")
        raise
    assert set(tree) == set(g.variables), "a variable went missing"
    for v, d in tree.items():
        assert sum(d.probabilities) == pytest.approx(1.0, abs=1e-12), v.name


def test_the_clique_tree_has_the_RUNNING_INTERSECTION_PROPERTY():
    """The property that makes local message passing globally correct: for any
    two cliques, every variable in both appears in every clique on the path
    between them. The maximum-weight spanning tree is supposed to guarantee it,
    and 'supposed to' is the reason this is a test.
    """
    from probability_flow.eliminate import _factors_for
    from probability_flow.junction import _cliques, _tree

    for seed in range(40):
        g = random_graph(seed)
        factors = _factors_for(g, {}, set())
        cliques, by_id = _cliques(g, factors)
        neighbours = _tree(cliques, g._position)

        def path(a, b):
            previous, stack, seen = {a: None}, [a], {a}
            while stack:
                i = stack.pop()
                if i == b:
                    break
                for j in sorted(neighbours[i]):
                    if j not in seen:
                        seen.add(j)
                        previous[j] = i
                        stack.append(j)
            out, i = [], b
            while i is not None:
                out.append(i)
                i = previous[i]
            return out

        sets = [set(c) for c in cliques]
        for i in range(len(cliques)):
            for j in range(i + 1, len(cliques)):
                shared = sets[i] & sets[j]
                if not shared:
                    continue
                for k in path(i, j):
                    assert shared <= sets[k], (
                        f"seed {seed}: clique {k} on the path between {i} and "
                        f"{j} is missing variables they share"
                    )


def test_the_junction_tree_handles_the_graph_enumeration_refuses():
    """A 60-node chain: 2**60 joint states, treewidth 1."""
    from probability_flow import CausalGraph

    g = CausalGraph("long chain")
    previous = None
    for i in range(60):
        v = g.add_variable(f"V{i}")
        if previous is None:
            v.set_prior(0.3)
        else:
            previous.causes(v)
            v.set_cpd({(False,): 0.2, (True,): 0.8})
        previous = v

    with pytest.raises(ValueError, match="unobserved variables"):
        g.marginals(engine="enumeration")

    tree = junction.marginals(g)
    assert len(tree) == 60
    for v, d in tree.items():
        assert sum(d.probabilities) == pytest.approx(1.0)
    # and it agrees with elimination, which agrees with the enumerator below the
    # ceiling, so the chain of evidence reaches all the way down
    for v in list(g.variables)[:5]:
        assert tree[v].probabilities == pytest.approx(
            eliminate.posterior(g, v).probabilities, abs=TOLERANCE)
