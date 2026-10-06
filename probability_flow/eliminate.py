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

from .factors import Factor
from .inference import (
    Distribution,
    _barren,
    _observations,
)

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


def _moral_neighbours(factors):
    """Who shares a factor with whom.

    The elimination graph rather than the causal one: a factor over (parents,
    child) makes every parent a neighbour of every other, which is the step that
    loses the arrows. Conditioning is symmetric, so this is the right object and
    the edge directions have no further part to play.
    """
    neighbours = {}
    for factor in factors:
        for v in factor.variables:
            neighbours.setdefault(id(v), set())
        for i, v in enumerate(factor.variables):
            for u in factor.variables[i + 1:]:
                neighbours[id(v)].add(id(u))
                neighbours[id(u)].add(id(v))
    return neighbours


def _fill_cost(neighbours, vid):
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


def elimination_order(graph, factors, keep):
    """Every variable in `factors` except those in `keep`, in min-fill order.

    DETERMINISTIC, and that is a requirement rather than a nicety: the same graph
    must give the same answer to the last bit, so ties break on the variable's
    POSITION IN THE GRAPH and never on set iteration order, which varies with
    object addresses between runs.
    """
    position = graph._position
    by_id = {id(v): v for f in factors for v in f.variables}
    neighbours = _moral_neighbours(factors)
    remaining = {vid for vid in by_id if not any(id(k) == vid for k in keep)}

    order = []
    while remaining:
        chosen = min(
            remaining,
            key=lambda vid: (_fill_cost(neighbours, vid),
                             len(neighbours[vid]),
                             position[vid]),
        )
        ns = neighbours[chosen] & remaining
        for a in sorted(ns):
            for b in sorted(ns):
                if a is not b:
                    neighbours[a].add(b)
        for n in neighbours[chosen]:
            neighbours[n].discard(chosen)
        remaining.discard(chosen)
        order.append(by_id[chosen])
    return tuple(order)


def largest_factor(graph, factors, keep):
    """The size of the biggest intermediate factor the order above will build.

    What elimination actually costs, where `MAX_JOINT_STATES` measures what
    ENUMERATION costs. The two are unrelated: a 200-variable polytree is trivial
    here and a 25-variable dense graph can be worse than the enumeration ceiling.
    Computed before any work is done, so a refusal is immediate.

    This is the first rung of the D4 ladder and the only one built. The rungs
    below it -- cutset conditioning, then an approximate method the caller opts
    into -- are not here, so the behaviour past this point is still a refusal.
    """
    neighbours = _moral_neighbours(factors)
    by_id = {id(v): v for f in factors for v in f.variables}
    position = graph._position
    remaining = {vid for vid in by_id if not any(id(k) == vid for k in keep)}
    biggest = max((len(f.log_values) for f in factors), default=1)

    while remaining:
        chosen = min(
            remaining,
            key=lambda vid: (_fill_cost(neighbours, vid),
                             len(neighbours[vid]),
                             position[vid]),
        )
        clique = (neighbours[chosen] | {chosen})
        size = 1
        for vid in clique:
            size *= len(by_id[vid].states)
        biggest = max(biggest, size)
        ns = neighbours[chosen] & remaining
        for a in sorted(ns):
            for b in sorted(ns):
                if a is not b:
                    neighbours[a].add(b)
        for n in neighbours[chosen]:
            neighbours[n].discard(chosen)
        remaining.discard(chosen)
    return biggest


def _factors_for(graph, fixed, skip):
    out = []
    for v in graph.variables:
        if id(v) in skip:
            continue
        out.append(Factor.from_cpd(v, graph._cpd(v)))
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
    factors = _factors_for(graph, fixed, skip)
    keep = () if query is None else (query,)
    if query is None:
        return max((len(f.log_values) for f in factors), default=1)
    return largest_factor(graph, factors, keep=keep)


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
    size = largest_factor(graph, factors, keep=(query,))
    if size > MAX_FACTOR_ENTRIES:
        raise ValueError(
            f"eliminating this graph would build a factor of {size:,} entries, "
            f"over the {MAX_FACTOR_ENTRIES:,} limit. That is the largest clique "
            "rather than the whole joint, so the graph is too densely connected "
            "rather than too large: removing an edge helps where removing a "
            "variable may not."
        )

    for variable in elimination_order(graph, factors, keep=(query,)):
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
