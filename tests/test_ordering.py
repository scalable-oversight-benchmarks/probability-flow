"""One elimination order, three consumers, and the test that they agree.

Choosing an elimination order is choosing a triangulation is choosing the clique
tree. Three places need it: the order itself, the cost estimate, and the junction
tree's cliques. They used to be three separate loops, and two of them had already
drifted -- one dropped neighbours held back by `keep`, agreeing with the other only
because nothing was ever kept.

Nothing would have raised. `cost` would have reported a number elimination did not
pay, and the junction tree would have triangulated differently from elimination
while both claimed to be exact. These tests are what makes that loud.
"""

import pytest
from random_graphs import random_graph

from probability_flow import CausalGraph, eliminate, junction
from probability_flow.eliminate import _factors_for, _positions, _scopes_for
from probability_flow.ordering import entries, min_fill_walk

SEEDS = list(range(60))


@pytest.mark.parametrize("seed", SEEDS)
def test_the_predicted_cost_is_the_size_elimination_ACTUALLY_builds(seed):
    """The prediction against the observation, which is the comparison that
    would have caught the drift. `cost` walks scopes and multiplies nothing;
    elimination builds real factors. If the two walks disagree about a clique,
    the predicted maximum and the observed maximum part company.
    """
    g = random_graph(seed)
    query = g.variables[0]
    predicted = eliminate.cost(g, query)

    # watch every factor elimination really constructs
    built = []
    real_mul = eliminate.Factor.__mul__

    def watched(self, other):
        out = real_mul(self, other)
        built.append(len(out.log_values))
        return out

    eliminate.Factor.__mul__ = watched
    try:
        eliminate.posterior(g, query)
    except ValueError as e:
        if "probability zero" not in str(e):
            raise
    finally:
        eliminate.Factor.__mul__ = real_mul

    if built:
        assert max(built) <= predicted, (
            f"seed {seed}: elimination built a factor of {max(built)} entries "
            f"where cost() predicted at most {predicted}"
        )


@pytest.mark.parametrize("seed", SEEDS)
def test_the_junction_tree_triangulates_the_SAME_WAY_as_elimination(seed):
    """Both ask the shared walk, so the clique the tree holds and the clique
    elimination would build must be the same object for the same variable."""
    g = random_graph(seed)
    scopes = _scopes_for(g, {}, set())
    from_walk = {vid: clique for vid, clique in min_fill_walk(_positions(g, scopes), scopes)}

    factors = _factors_for(g, {}, set())
    cliques, by_id = junction._cliques(g, factors)
    tree_cliques = {frozenset(c) for c in cliques}

    # every maximal clique the tree holds is one the walk produced
    for c in tree_cliques:
        assert c in set(from_walk.values()), f"seed {seed}: {sorted(c)}"

    # and the tree's largest clique is exactly what cost() predicts for the
    # all-marginals case. This is the assertion that found a bug: cost(query=None)
    # returned the largest INITIAL factor rather than the largest clique, which
    # under-reported the junction tree by 6x on a measured graph -- in the one
    # case the renderer actually asks about.
    biggest_tree = max(entries([by_id[v] for v in c]) for c in cliques)
    assert biggest_tree == eliminate.cost(g), f"seed {seed}"
    assert biggest_tree == max(
        entries([by_id[v] for v in clique]) for clique in from_walk.values())


@pytest.mark.parametrize("seed", SEEDS[:30])
def test_the_walk_is_deterministic_across_repeated_calls(seed):
    """Ties break on graph position, never on set iteration, which follows object
    addresses. A non-deterministic order gives answers that differ in the last
    bits between runs of the same program."""
    g = random_graph(seed)
    scopes = _scopes_for(g, {}, set())
    first = [(vid, sorted(c)) for vid, c in min_fill_walk(_positions(g, scopes), scopes)]
    second = [(vid, sorted(c)) for vid, c in min_fill_walk(_positions(g, scopes), scopes)]
    assert first == second


@pytest.mark.parametrize("seed", SEEDS[:30])
def test_the_walk_eliminates_everything_except_what_is_kept(seed):
    g = random_graph(seed)
    scopes = _scopes_for(g, {}, set())
    everything = {id(v) for scope in scopes for v in scope}
    query = g.variables[0]

    walked = [vid for vid, _ in min_fill_walk(_positions(g, scopes), scopes, keep=(query,))]
    assert set(walked) == everything - {id(query)}
    assert len(walked) == len(set(walked)), "a variable was eliminated twice"

    walked_all = [vid for vid, _ in min_fill_walk(_positions(g, scopes), scopes)]
    assert set(walked_all) == everything


def test_a_KEPT_neighbour_is_still_in_the_clique():
    """The drift that was there. One copy built the clique as
    `{chosen} | (neighbours & remaining)`, which drops a neighbour held back for
    the query -- and the factor summing that variable out plainly does contain it.
    """
    g = CausalGraph("kept")
    a, b, h = g.add_variable("A"), g.add_variable("B"), g.add_variable("H")
    a.set_prior(0.5)
    b.set_prior(0.5)
    a.causes(h)
    b.causes(h)
    h.set_cpd({(False, False): 0.1, (False, True): 0.3,
               (True, False): 0.6, (True, True): 0.9})

    scopes = _scopes_for(g, {}, set())
    walk = min_fill_walk(_positions(g, scopes), scopes, keep=(h,))
    cliques = {vid: clique for vid, clique in walk}
    # eliminating A builds a factor over A, B and H -- H is kept, and is in it
    assert id(h) in cliques[id(a)], "the kept query fell out of the clique"
    assert entries([a, b, h]) == 8
    assert eliminate.cost(g, h) == 8
