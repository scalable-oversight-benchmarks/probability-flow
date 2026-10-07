"""The elimination order, in one place.

Choosing an elimination order IS choosing a triangulation IS choosing the clique
tree. One decision with three names, and until this module existed it was written
out three times: once to produce the order, once to size the largest factor, and
once to collect the cliques for a junction tree.

Those three copies had to agree or two things silently broke. `cost` would report
a number elimination did not actually pay, and the junction tree would triangulate
differently from elimination while both claimed to be exact. Nothing would raise;
the answers would simply be computed over different structures.

THEY HAD ALREADY DIVERGED. Two of them built the clique differently:

    neighbours[chosen] | {chosen}                    -- eliminate.largest_factor
    {chosen} | (neighbours[chosen] & remaining)      -- junction._cliques

The second drops any neighbour held back by `keep`. They agreed only because
`_cliques` was always called with nothing kept, so the intersection was a no-op.
The first is correct: summing a variable out builds a factor over it and every
neighbour still present, and whether a neighbour is being kept for the query has
nothing to do with whether it is in that factor. Unifying on it changes no
existing answer and removes the trap.

So this module holds the walk, and everything that needs an order, a cost or a
clique set asks the same generator for it.
"""

from __future__ import annotations


def entries(scope) -> int:
    """How many numbers a factor over `scope` would hold."""
    size = 1
    for v in scope:
        size *= len(v.states)
    return size


def moral_neighbours(scopes):
    """Who shares a factor with whom, keyed by `id(variable)`.

    Takes SCOPES -- tuples of variables -- rather than factors, because nothing
    about an elimination order depends on a factor's values. That separation is
    what lets `eliminate.cost` answer before doing any work: building the scopes
    is linear where materialising the factors is exponential in a node's parent
    count.

    This is the moral graph: a factor over (parents, child) makes every parent a
    neighbour of every other, which is the step that loses the arrows.
    Conditioning is symmetric, so the directions have no further part to play.
    """
    neighbours = {}
    for scope in scopes:
        for v in scope:
            neighbours.setdefault(id(v), set())
        for i, v in enumerate(scope):
            for u in scope[i + 1:]:
                neighbours[id(v)].add(id(u))
                neighbours[id(u)].add(id(v))
    return neighbours


def fill_cost(neighbours, vid) -> int:
    """How many new edges eliminating `vid` would add.

    Min-fill: prefer the variable whose removal connects the fewest pairs that
    were not already connected. It beats min-degree in practice and is cheap at
    these sizes.
    """
    ns = sorted(neighbours[vid])
    cost = 0
    for i, a in enumerate(ns):
        for b in ns[i + 1:]:
            if b not in neighbours[a]:
                cost += 1
    return cost


def min_fill_walk(position, scopes, keep=()):
    """Yield `(variable id, clique of ids)` in min-fill elimination order.

    The clique is the factor that summing that variable out would build: the
    variable and every neighbour still present, `keep` included.

    DETERMINISTIC, and that is a requirement rather than a nicety. The same graph
    must give the same answer to the last bit, so ties break on fill cost, then
    degree, then the variable's POSITION IN THE GRAPH -- never on set iteration
    order, which follows object addresses and varies between runs.

    `keep` names variables that are never eliminated: the query, for a single
    posterior. Pass nothing to walk the whole graph, which is what a junction tree
    wants.

    Takes a POSITION MAP rather than a graph, because a decomposed node's chain
    carries auxiliary variables that are in no graph at all. Any stable total
    order over ids will do; what matters is only that it does not come from set
    iteration.
    """
    by_id = {id(v): v for scope in scopes for v in scope}
    neighbours = moral_neighbours(scopes)
    held = {id(k) for k in keep}
    remaining = {vid for vid in by_id if vid not in held}

    while remaining:
        chosen = min(
            remaining,
            key=lambda vid: (fill_cost(neighbours, vid),
                             len(neighbours[vid]),
                             position[vid]),
        )
        yield chosen, frozenset(neighbours[chosen] | {chosen})

        # The fill edges. Eliminating a variable connects everything that was
        # adjacent to it, which is what makes the graph chordal and what the
        # min-fill heuristic is counting the cost of.
        still_there = neighbours[chosen] & remaining
        for a in sorted(still_there):
            for b in sorted(still_there):
                if a != b:
                    neighbours[a].add(b)
        for n in neighbours[chosen]:
            neighbours[n].discard(chosen)
        remaining.discard(chosen)
