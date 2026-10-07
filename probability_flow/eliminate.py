"""Variable elimination: one marginal, without touching the whole joint.

The second half of the elimination core. `factors.py` holds the arithmetic; this
holds the ordering and the sweep.

NOT WIRED INTO `posterior` OR `marginals`. It is checked against the enumerator on
the generated graphs in `tests/test_engine_agreement.py`, and it becomes a query
path only once structured CPDs are compiled rather than materialised: see
`docs/engine-decisions.md` D6. `Factor.from_cpd` walks `cpd.rows()`, which is
exponential in the parent count, so a wide `noisy.Or` costs here exactly what it
costs the enumerator. Everything below is correct and none of it is yet fast on the
graphs that motivated #12.
"""

from __future__ import annotations

import math

from . import engines
from .factors import Factor
from .inference import (
    Distribution,
    _barren,
    _observations,
)
from .ordering import entries, min_fill_walk

#: The most entries elimination will build in one factor before refusing.
#:
#: ITS OWN CONSTANT, not `MAX_JOINT_STATES`. The two measure different
#: quantities -- the largest clique against the whole joint -- and sharing one
#: number would imply they are comparable. That implication is exactly the defect
#: #28 was: a ceiling measuring something nothing computed. The values happen to
#: coincide today and the reasons for them do not.
#:
#: Exported because the one consumer that needs it is a renderer deciding how to
#: word "there are no probabilities on this picture", and a renderer holding its
#: own copy would go stale the first time this moves -- at which point the
#: picture states a wrong reason rather than no reason.
MAX_FACTOR_ENTRIES = 1 << 22


def _positions(graph, scopes):
    """A stable total order over every variable in `scopes`, graph or auxiliary.

    Real variables keep their graph position. Auxiliaries, which are in no graph,
    are appended in the order the chains created them -- deterministic, because
    the chains are built in parent order from a deterministic factor list.
    """
    out = dict(graph._position)
    nxt = len(out)
    for scope in scopes:
        for v in scope:
            if id(v) not in out:
                out[id(v)] = nxt
                nxt += 1
    return out


def elimination_order(graph, scopes, keep):
    """Every variable in `scopes` except those in `keep`, in min-fill order."""
    by_id = {id(v): v for scope in scopes for v in scope}
    return tuple(by_id[vid] for vid, _ in
                 min_fill_walk(_positions(graph, scopes), scopes, keep))


def largest_factor(graph, scopes, keep):
    """The size of the biggest intermediate factor that order will build.

    What elimination actually costs, where `MAX_JOINT_STATES` measures what
    ENUMERATION costs. The two are unrelated: a 200-variable polytree is trivial
    here and a 25-variable dense graph can be worse than the enumeration ceiling.
    Computed before any work is done, so a refusal is immediate.

    This is the first rung of the D4 ladder and the only one built. The rungs
    below it -- cutset conditioning, then an approximate method the caller opts
    into -- are not here, so the behaviour past this point is still a refusal.
    """
    by_id = {id(v): v for scope in scopes for v in scope}
    biggest = max((entries(scope) for scope in scopes), default=1)
    for _, clique in min_fill_walk(_positions(graph, scopes), scopes, keep):
        biggest = max(biggest, entries([by_id[vid] for vid in clique]))
    return biggest


def _scopes_for(graph, fixed, skip):
    """The SHAPE of the factor set, without building any of it.

    `_factors_for` is 2**k in a node's parent count, because it materialises
    every row. Everything the elimination order and the cost estimate need is the
    variable sets, which are free. Keeping these apart is what lets `cost` answer
    before the work rather than after it: measured, materialising the factors for
    a twenty-parent node took 2.24 seconds and walking the order took 0.0014.
    """
    from .decompose import scopes_for

    out = []
    for v in graph.variables:
        if id(v) in skip:
            continue
        # The SCOPES of the decomposition, not of the table it replaces, and
        # asked for WITHOUT building it: scopes_for is linear where factors_for
        # is exponential in a node's parent count.
        out.extend(scopes_for(v, graph._cpd(v)))
    for vid in fixed:
        variable = next(v for v in graph.variables if id(v) == vid)
        if id(variable) not in skip:
            out.append((variable,))
    return out


def _factors_for(graph, fixed, skip):
    from .decompose import factors_for

    out = []
    for v in graph.variables:
        if id(v) in skip:
            continue
        out.extend(factors_for(v, graph._cpd(v)))
    for vid, index in fixed.items():
        variable = next(v for v in graph.variables if id(v) == vid)
        if id(variable) not in skip:
            out.append(Factor.evidence(variable, index))
    return out


def cost(graph, query=None, observations=None) -> int:
    """Entries in the largest factor elimination would build. No arithmetic.

    What a query COSTS, answered before paying it. `MAX_JOINT_STATES` measures
    what enumeration costs; this measures what elimination costs, and the two are
    unrelated -- a 60-node chain is 2**60 joint states and a largest factor of 4.

    `query=None` keeps every variable, which is the cost of asking for all
    marginals rather than one.

    Deliberately a NUMBER rather than a sentence. The one consumer asking for this
    is a renderer that wants to tell a reader why a picture has no probabilities
    on it, and it knows what that picture should say better than this module does.
    Compare against `MAX_FACTOR_ENTRIES`, exported here, and write your own
    line.

    Note the other half of that question needs nothing from here:
    `graph.missing_cpds()` already distinguishes a graph with no numbers yet from
    a graph too expensive to answer.
    """
    graph.check()
    fixed = _observations(graph, observations)
    skip = {id(v) for v in _barren(graph, fixed)}
    scopes = _scopes_for(graph, fixed, skip)
    # keep=() for the all-marginals case, which is the junction tree's cost: it
    # eliminates everything and pays its largest CLIQUE. Returning the largest
    # INITIAL factor instead under-reported it, by 6x on a measured graph, and the
    # all-marginals case is exactly the one the renderer asks about. The fill
    # edges are the whole reason a clique can exceed any CPD's own table.
    return largest_factor(graph, scopes, keep=() if query is None else (query,))


def posterior(graph, query, observations=None) -> Distribution:
    """P(query | observations), by variable elimination.

    The same answer the enumerator gives, to float tolerance and not to the bit:
    a different summation order rounds differently, always. The band is measured
    at about 4e-15 and the bar is 1e-12.
    """
    graph.check()
    graph._require(query)
    fixed = _observations(graph, observations)
    dropped = _barren(graph, fixed)
    skip = {id(v) for v in dropped}

    if id(query) in skip:
        # An unobserved evidence node is childless, so it was dropped from the
        # product. Recover it the way the enumerator does, from its parent's
        # posterior, rather than putting it back and paying for it.
        parent, = graph._parents(query)
        upstream = posterior(graph, parent, observations)
        cpd = graph._cpd(query)
        out = [0.0] * len(query.states)
        for i, w in enumerate(upstream.probabilities):
            for j, p in enumerate(cpd.distribution((i,))):
                out[j] += w * p
        return Distribution(query, tuple(out))

    factors = _factors_for(graph, fixed, skip)
    size = largest_factor(graph, [f.variables for f in factors],
                          keep=(query,))
    budget = engines.limit(graph, "max_factor_entries", MAX_FACTOR_ENTRIES)
    if size > budget:
        raise ValueError(
            f"eliminating this graph would build a factor of {size:,} entries, "
            f"over the {budget:,} limit. That is the largest clique "
            "rather than the whole joint, so the graph is too densely connected "
            "rather than too large: removing an edge helps where removing a "
            "variable may not."
        )

    scopes = [f.variables for f in factors]
    for variable in elimination_order(graph, scopes, keep=(query,)):
        bucket = [f for f in factors if any(v is variable for v in f.variables)]
        factors = [f for f in factors if f not in bucket]
        product = bucket[0]
        for f in bucket[1:]:
            product = product * f
        factors.append(product.summed_out(variable).rescaled())

    result = factors[0]
    for f in factors[1:]:
        result = result * f
    if result.variables != (query,):
        result = _reduce_to(result, query)

    weights = [0.0 if x == float("-inf") else math.exp(x)
               for x in result.log_values]
    total = sum(weights)
    if total == 0.0:
        raise ValueError(
            "the evidence has probability zero under this graph, so there is "
            "nothing to condition on"
        )
    return Distribution(query, tuple(w / total for w in weights))


def _reduce_to(factor, query) -> Factor:
    """Sum a factor down to `query` alone.

    Reached when a graph has variables the query is independent of and the
    elimination order left them in separate factors; multiplying those in gives a
    constant per entry, and summing them out is the honest way to drop it.
    """
    for v in factor.variables:
        if v is not query:
            factor = factor.summed_out(v)
    return factor
