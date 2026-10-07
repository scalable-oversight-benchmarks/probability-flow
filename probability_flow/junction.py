"""A junction tree: every marginal from two passes instead of one sweep each.

Elimination answers one question and discards its working. The cliques it builds
on the way are the junction tree; this module keeps them, links them, and passes
messages both ways, after which every clique holds its own correct marginal
simultaneously.

So this is not a second algorithm. The triangulation is `eliminate`'s min-fill
order, the arithmetic is `factors`, and what is added is the tree and the second
pass. Choosing an elimination order IS choosing a triangulation IS choosing the
clique tree: one decision with three names.

WHEN TO USE WHICH, which is D1 and was settled before this was written:
elimination for a single posterior, because it only touches what the question
needs and its peak memory is one clique; this for every marginal, because `n`
eliminations is `n` sweeps and this is two. Measured on a real 36-node graph,
looping elimination for all marginals costs 36x one query.

SHAFER-SHENOY rather than Hugin, deliberately. Hugin stores a potential on each
separator and DIVIDES by it, which is faster and which needs a rule for 0/0. This
library's factors are in the log domain and carry structural `-inf` entries from
every deterministic CPD, so a division would be the one place a `nan` could be
manufactured. Shafer-Shenoy recomputes instead of dividing: each message is the
product of a clique's potential and every incoming message EXCEPT the one coming
back. More multiplications, no division, and no case to get wrong.
"""

from __future__ import annotations

import math

from . import engines
from .decompose import Auxiliary
from .eliminate import _factors_for
from .factors import Factor
from .inference import Distribution, _barren, _observations
from .ordering import entries, min_fill_walk

#: A junction tree holds EVERY clique at once, where elimination holds one at a
#: time, so this is a MEMORY bound where `eliminate.MAX_FACTOR_ENTRIES` is a time
#: one. The same number today for different reasons, and they are expected to
#: diverge: the moment either is tuned from measurement rather than guessed at,
#: it will be tuned against a different quantity.
MAX_CLIQUE_ENTRIES = 1 << 22


def _cliques(graph, factors):
    """The cliques the min-fill order induces, maximal ones only.

    The walk is `ordering.min_fill_walk`, the same one elimination uses, so the
    junction tree is triangulated identically to the way a single query would be.
    It was a third copy of that loop until it was not, and a third copy that had
    already drifted: it dropped neighbours held back by `keep`, which agreed with
    elimination only because nothing is ever kept here.

    A clique contained in a later one adds nothing, so it is dropped: keeping it
    would put a redundant node in the tree and a redundant message on every pass.
    """
    scopes = [f.variables for f in factors]
    by_id = {id(v): v for scope in scopes for v in scope}
    position = graph._position
    from .eliminate import _positions
    position = _positions(graph, scopes)
    found = [clique for _, clique in min_fill_walk(position, scopes)]

    maximal = []
    for c in found:
        if not any(c < other for other in found) and c not in maximal:
            maximal.append(c)
    return [tuple(sorted(c, key=lambda vid: position[vid])) for c in maximal], by_id


def _tree(cliques, position):
    """A maximum spanning tree over the cliques, weighted by shared variables.

    This is what gives the RUNNING INTERSECTION PROPERTY: for any two cliques,
    every variable in both appears in every clique on the path between them. That
    property is the whole reason local message passing gives globally correct
    answers, and the maximum-weight spanning tree is the standard construction
    that guarantees it.

    Prim's, with ties broken on clique index so the tree is deterministic.
    """
    n = len(cliques)
    sets = [set(c) for c in cliques]
    in_tree, edges = {0}, []
    while len(in_tree) < n:
        best = None
        for i in sorted(in_tree):
            for j in range(n):
                if j in in_tree:
                    continue
                weight = len(sets[i] & sets[j])
                key = (-weight, i, j)
                if best is None or key < best[0]:
                    best = (key, i, j)
        _, i, j = best
        in_tree.add(j)
        edges.append((i, j))
    neighbours = {i: set() for i in range(n)}
    for i, j in edges:
        neighbours[i].add(j)
        neighbours[j].add(i)
    return neighbours


def _assign(factors, cliques, by_id):
    """Each factor to ONE clique that contains all of its variables.

    Exactly one, which is what keeps a factor from being counted twice. A factor
    over (parents, child) always fits somewhere, because eliminating the child
    built a clique containing it and its parents.
    """
    potentials = [None] * len(cliques)
    members = [set(c) for c in cliques]
    for factor in factors:
        want = {id(v) for v in factor.variables}
        where = next((i for i, m in enumerate(members) if want <= m), None)
        if where is None:
            raise AssertionError(
                f"no clique holds {[v.name for v in factor.variables]}; the "
                "triangulation and the factor list have gone out of step"
            )
        potentials[where] = (factor if potentials[where] is None
                             else potentials[where] * factor)
    for i, c in enumerate(cliques):
        if potentials[i] is None:
            variables = [by_id[vid] for vid in c]
            size = 1
            for v in variables:
                size *= len(v.states)
            potentials[i] = Factor(variables, [0.0] * size)
    return potentials


def _order_from(root, neighbours):
    """A parent map and a leaves-first ordering, by depth-first walk."""
    parent, order, stack, seen = {root: None}, [], [root], {root}
    while stack:
        i = stack.pop()
        order.append(i)
        for j in sorted(neighbours[i]):
            if j not in seen:
                seen.add(j)
                parent[j] = i
                stack.append(j)
    return parent, order


def marginals(graph, observations=None) -> "dict":
    """P(v | observations) for every variable, in two passes.

    The answers agree with the enumerator and with elimination to float
    tolerance, not to the bit: a different summation order rounds differently.
    """
    graph.check()
    fixed = _observations(graph, observations)
    dropped = _barren(graph, fixed)
    skip = {id(v) for v in dropped}
    factors = _factors_for(graph, fixed, skip)

    cliques, by_id = _cliques(graph, factors)
    biggest = max((entries([by_id[vid] for vid in c]) for c in cliques), default=1)
    budget = engines.limit(graph, "max_clique_entries", MAX_CLIQUE_ENTRIES)
    if biggest > budget:
        raise ValueError(
            f"the largest clique in this graph holds {biggest:,} entries, over "
            f"the {budget:,} limit. A junction tree holds every "
            "clique at once, so this is a memory bound rather than a time one; "
            "a single posterior may still be reachable by elimination, whose "
            "peak is one clique rather than their sum."
        )

    potentials = _assign(factors, cliques, by_id)
    neighbours = _tree(cliques, None)
    parent, order = _order_from(0, neighbours)

    # Shafer-Shenoy. message[(i, j)] is what clique i sends clique j: its own
    # potential times every message it has received EXCEPT j's, summed down to
    # the variables they share. No division anywhere, so a structural -inf stays
    # a -inf instead of becoming a nan.
    message = {}

    def send(i, j):
        product = potentials[i]
        for k in sorted(neighbours[i]):
            if k != j:
                product = product * message[(k, i)]
        separator = set(cliques[i]) & set(cliques[j])
        for v in product.variables:
            if id(v) not in separator:
                product = product.summed_out(v)
        return product.rescaled()

    for i in reversed(order):                       # collect, leaves inward
        if parent[i] is not None:
            message[(i, parent[i])] = send(i, parent[i])
    for i in order:                                 # distribute, root outward
        for j in sorted(neighbours[i]):
            if parent[j] == i:
                message[(i, j)] = send(i, j)

    out = {}
    for i, clique in enumerate(cliques):
        belief = potentials[i]
        for k in sorted(neighbours[i]):
            belief = belief * message[(k, i)]
        for vid in clique:
            variable = by_id[vid]
            # A decomposed node's chain puts AUXILIARIES in cliques. They are
            # internal to one engine run and are not variables anybody asked
            # about, so they never reach the answer -- which is the other half of
            # "structurally incapable of appearing as revealable".
            if isinstance(variable, Auxiliary) or variable in out:
                continue
            reduced = belief
            for v in belief.variables:
                if v is not variable:
                    reduced = reduced.summed_out(v)
            weights = [0.0 if x == float("-inf") else math.exp(x)
                       for x in reduced.log_values]
            total = sum(weights)
            if total == 0.0:
                raise ValueError(
                    "the evidence has probability zero under this graph, so "
                    "there is nothing to condition on"
                )
            out[variable] = Distribution(
                variable, tuple(w / total for w in weights))

    for v in dropped:                               # D3: every variable answers
        (p,) = graph._parents(v)
        cpd = graph._cpd(v)
        recovered = [0.0] * len(v.states)
        for i, w in enumerate(out[p].probabilities):
            for j, q in enumerate(cpd.distribution((i,))):
                recovered[j] += w * q
        out[v] = Distribution(v, tuple(recovered))
    return out
