"""Exact inference by enumeration.

This sums over every joint assignment.  That is exponential and it is meant to
be: it is short enough to check by eye, which makes it the reference every later
engine gets tested against.  When a faster exact engine lands, this one stays as
the oracle.

Because it enumerates the full joint, nothing here is special-cased.  Evidence on
a *descendant* of the queried variable works exactly like evidence on an
ancestor: the arithmetic never asks which direction an edge points.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .variable import short

if TYPE_CHECKING:                    # import cycle at runtime, fine for annotations
    from .variable import Variable, short

# 2**22 joint states ~ 4M rows: about a second, and a clear line to refuse past.
MAX_JOINT_STATES = 1 << 22

_NEG_INF = float("-inf")


@dataclass(frozen=True)
class Distribution:
    """A distribution over one variable's states, with how it was obtained.

    `is_exact` is part of the result, not a property of the library, so an
    approximate answer can never be mistaken for ground truth downstream.
    """

    variable: "Variable"       # noqa: F821
    probabilities: "tuple[float, ...]"
    is_exact: bool = True

    def p(self, state) -> float:
        """P(variable = state), where `state` is one of the variable's states.

        By value, never by position: on `states=(10, 20, 30)`, `p(20)` is the
        probability of 20 and `p(1)` raises. To loop by position, use
        `probabilities`.
        """
        return self.probabilities[self.variable.index(state)]

    @property
    def p_true(self) -> float:
        """P(variable = its last state), the usual question of a binary variable."""
        if not self.variable.is_binary:
            raise ValueError(
                f"{short(self.variable.name)!r} has states {self.variable.states}; ask for a "
                "specific one with .p(state)"
            )
        return self.probabilities[1]

    def __float__(self) -> float:
        """P(variable is True), for a binary variable.

        Only defined when the states are the Python literals, where one number
        can only mean one thing.  A multi-state variable has several
        probabilities and no privileged one, so this raises rather than picking
        the last silently.
        """
        if not self.variable.is_binary:
            raise TypeError(
                f"{short(self.variable.name)!r} has states {self.variable.states}, so there "
                "is no single probability to take. Use .p(state) for one of them, or "
                ".probabilities for all."
            )
        return self.probabilities[1]

    def as_dict(self) -> "dict[str, float]":
        return dict(zip(self.variable.states, self.probabilities))

    def __repr__(self) -> str:
        body = ", ".join(
            f"{s}={p:.6g}" for s, p in zip(self.variable.states, self.probabilities)
        )
        exact = "" if self.is_exact else ", approximate"
        return f"P({self.variable.name}): {body}{exact}"


def _observations(graph, observations) -> "dict[int, int]":
    """Everything being conditioned on: every observation recorded on ANY
    variable in the graph, plus whatever the caller passed.

    Not only evidence nodes: `observe` works on any variable, and observing a
    proposition directly is a different claim from observing virtual evidence
    about it, so both are collected here.

    An explicit `observations=` entry wins over a node's recorded state, so
    a caller can ask a what-if without disturbing the graph.
    """

    out: "dict[int, int]" = {}
    for v in graph.variables:
        if v.is_observed:
            out[id(v)] = v.index(v.observed)
    for variable, state in (observations or {}).items():
        graph._require(variable)
        if state is None:
            # the consistent completion of the three-state scheme: a what-if can
            # say "and nobody looked at this one" without mutating the graph and
            # restoring it, which is what the observations= override exists to avoid
            out.pop(id(variable), None)
            continue
        out[id(variable)] = variable.index(state)
    return out


def _barren(graph, fixed):
    """Unobserved evidence nodes, which can be dropped from the joint exactly.

    They are childless by construction, so summing one out gives 1: it
    contributes nothing to any other variable's marginal. Dropping them is what
    makes "unobserved is off-path" structural rather than a numerical
    coincidence, and it keeps the joint from doubling for every possibility that
    has merely been declared.
    """
    from .evidence import Evidence

    return tuple(
        v for v in graph.variables
        if isinstance(v, Evidence) and id(v) not in fixed
    )


def _joint_size(variables) -> int:
    size = 1
    for v in variables:
        size *= len(v.states)
    return size


def _enumerate(graph, observations):
    """Accumulate P(variable = state, evidence) for every variable and state.

    One pass over the joint answers every marginal at once, which is why
    `marginals` costs the same as a single `posterior`.
    """
    graph.check()
    fixed = _observations(graph, observations)
    dropped = _barren(graph, fixed)
    skip = {id(v) for v in dropped}
    # FREE variables only. An observed one is pinned to a single value in
    # `ranges` below, so it costs one row and not `len(states)` of them. This
    # used to multiply over every non-dropped variable and then pin the observed
    # ones a few lines later, which made the guard an over-estimate of a quantity
    # nothing computed: a 23-node chain with 18 observed and 5 free was refused
    # quoting 8,388,608 states where the real cost was 32 rows.
    free = [v for v in graph.variables
            if id(v) not in skip and id(v) not in fixed]
    size = _joint_size(free)
    if size > MAX_JOINT_STATES:
        raise ValueError(
            f"this graph has {len(free)} unobserved variables and so "
            f"{size:,} joint states, over the {MAX_JOINT_STATES:,} limit for "
            "enumeration. Observing more of them shrinks it: each observed "
            "variable is pinned to one value rather than summed over. "
            "Enumeration is the reference engine and is exponential by "
            "construction; a scalable engine is the next milestone."
        )

    order = tuple(v for v in graph.topological_order() if id(v) not in skip)
    ranges = [
        (fixed[id(v)],) if id(v) in fixed else range(len(v.states)) for v in order
    ]
    cpds = [graph._cpd(v) for v in order]
    parent_slots = [
        tuple(order.index(p) for p in graph._parents(v)) for v in order
    ]

    totals = {id(v): [0.0] * len(v.states) for v in order}
    evidence_total = 0.0
    scale = None          # accumulators are in units of exp(scale)

    # Accumulated in the LOG DOMAIN, with a running rescale. Multiplying
    # probabilities directly underflows: eleven simultaneous observations each
    # around 100 bits surprising take the joint below 2**-1074, the product
    # becomes exactly 0.0, and the engine then reports "the evidence has
    # probability zero", which is false, and is an ordinary debate workload
    # rather than a pathological one. Measured: ten such observations were fine
    # and eleven raised.
    #
    # Everything is normalised at the end, so a single shared scale cancels.
    # All we have to do is keep the largest term at 1.0.
    for assignment in itertools.product(*ranges):
        log_weight = 0.0
        for i, cpd in enumerate(cpds):
            key = tuple(assignment[s] for s in parent_slots[i])
            p = cpd.distribution(key)[assignment[i]]
            if p <= 0.0:
                log_weight = _NEG_INF
                break
            log_weight += math.log(p)
        if log_weight == _NEG_INF:
            continue

        if scale is None:
            scale = log_weight
        elif log_weight > scale:
            # a bigger term arrived: shrink what we have rather than grow it
            shrink = math.exp(scale - log_weight)
            evidence_total *= shrink
            for row in totals.values():
                for j, t in enumerate(row):
                    row[j] = t * shrink
            scale = log_weight

        weight = math.exp(log_weight - scale)
        evidence_total += weight
        for i, v in enumerate(order):
            totals[id(v)][assignment[i]] += weight

    if evidence_total == 0.0:
        raise ValueError(
            "the evidence has probability zero under this graph, so there is "
            "nothing to condition on"
        )
    return order, totals, evidence_total, dropped


def _enumerated_posterior(graph, query, observations=None) -> Distribution:
    """P(query | evidence), by enumeration.

    `observations` is a dict of `{variable: state}`: what was seen. An entry of
    `None` means "treat this one as unobserved for this query", overriding
    anything recorded on the graph without disturbing it.

    The keyword is `observations` and not `evidence` because that is what the
    library calls the concept everywhere else: `observe(state)`, `observed`,
    `is_observed`. Observe is the verb throughout; evidence is the noun for the
    Pearl channel. So `x.observe(True)` records one, `posterior(observations=
    {x: True})` supplies them for a query, and `x.evidence.observe(True)`
    observes the virtual-evidence child: three different things with three
    non-colliding names. `evidence=` was the odd one out, and it made
    `x.posterior(evidence={x.evidence: True})` a legal line carrying two senses
    of the word.

    Accepted cost: `evidence=` is the conventional spelling in the BN literature
    and in pgmpy, so people will reach for it. There is deliberately no alias
    An alias would put both words back in the API and defeat the point.

    `query` is just the variable you are asking about.  It is not marked in the
    graph and carries no special status: being the hypothesis is a fact about
    the question, not about the causal structure.
    """
    graph._require(query)
    order, totals, total, dropped = _enumerate(graph, observations)
    if id(query) not in totals:            # an unobserved evidence node
        return _dropped_marginal(graph, query, totals, total)
    return Distribution(query, tuple(t / total for t in totals[id(query)]))


def _dropped_marginal(graph, node, totals, total) -> Distribution:
    """P(an unobserved evidence node | everything else).

    It was left out of the joint, so recover it from its parent: summing
    P(node | parent) against the parent's posterior. Exact, because the node is
    childless and nothing else depends on it.
    """
    parents = graph._parents(node)
    if len(parents) != 1:                      # unreachable via add_evidence
        raise AssertionError(
            f"{short(node.name)!r} is an Evidence node with {len(parents)} parents; the "
            "dropped-marginal recovery assumes exactly one. add_evidence creates "
            "exactly one edge and graph.add refuses hand-built Evidence nodes, so "
            "reaching this means one of those guards was bypassed."
        )
    (parent,) = parents
    cpd = graph._cpd(node)
    weights = [t / total for t in totals[id(parent)]]
    out = [0.0] * len(node.states)
    for i, w in enumerate(weights):
        for j, p in enumerate(cpd.distribution((i,))):
            out[j] += w * p
    return Distribution(node, tuple(out))


def _enumerated_marginals(graph, observations=None) -> "dict[Variable, Distribution]":
    """P(v | evidence) for every variable `v`, in one pass.

    The ORACLE's marginals. Not what `graph.marginals()` calls any more: that
    dispatches on `engine_config`, and no automatic path chooses enumeration. This
    stays reachable as `engine="enumeration"` for anyone checking the others.
    """
    order, totals, total, dropped = _enumerate(graph, observations)
    out = {
        v: Distribution(v, tuple(t / total for t in totals[id(v)])) for v in order
    }
    for v in dropped:
        out[v] = _dropped_marginal(graph, v, totals, total)
    return out
