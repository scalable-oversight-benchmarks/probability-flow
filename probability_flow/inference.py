"""Exact inference by enumeration.

This sums over every joint assignment.  That is exponential and it is meant to
be: it is short enough to check by eye, which makes it the reference every later
engine gets tested against.  When a faster exact engine lands, this one stays as
the oracle.

Because it enumerates the full joint, nothing here is special-cased.  Evidence on
a *descendant* of the queried variable works exactly like evidence on an
ancestor -- the arithmetic never asks which direction an edge points.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:                    # import cycle at runtime, fine for annotations
    from .variable import Variable

# 2**22 joint states ~ 4M rows: about a second, and a clear line to refuse past.
MAX_JOINT_STATES = 1 << 22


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
        """P(variable = state).  Takes a label, an index, or a bool."""
        return self.probabilities[self.variable.index(state)]

    @property
    def p_true(self) -> float:
        """P(variable = its last state) -- the usual question of a binary variable."""
        if not self.variable.is_binary:
            raise ValueError(
                f"{self.variable.name!r} has states {self.variable.states}; ask for a "
                "specific one with .p(state)"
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


def _normalise_evidence(graph, evidence) -> "dict[int, int]":
    if not evidence:
        return {}
    out = {}
    for variable, state in evidence.items():
        graph._require(variable)
        out[id(variable)] = variable.index(state)
    return out


def _joint_size(graph) -> int:
    size = 1
    for v in graph.variables:
        size *= len(v.states)
    return size


def _enumerate(graph, evidence):
    """Accumulate P(variable = state, evidence) for every variable and state.

    One pass over the joint answers every marginal at once, which is why
    `marginals` costs the same as a single `posterior`.
    """
    graph.check()
    size = _joint_size(graph)
    if size > MAX_JOINT_STATES:
        raise ValueError(
            f"this graph has {size:,} joint states, over the {MAX_JOINT_STATES:,} "
            "limit for enumeration. Enumeration is the reference engine and is "
            "exponential by construction; a scalable exact engine is the next "
            "milestone."
        )

    order = graph.topological_order()
    fixed = _normalise_evidence(graph, evidence)
    ranges = [
        (fixed[id(v)],) if id(v) in fixed else range(len(v.states)) for v in order
    ]
    cpds = [graph.cpd(v) for v in order]
    parent_slots = [
        tuple(order.index(p) for p in graph.parents(v)) for v in order
    ]

    totals = {id(v): [0.0] * len(v.states) for v in order}
    evidence_total = 0.0

    for assignment in itertools.product(*ranges):
        weight = 1.0
        for i, cpd in enumerate(cpds):
            key = tuple(assignment[s] for s in parent_slots[i])
            weight *= cpd.distribution(key)[assignment[i]]
            if weight == 0.0:
                break
        if weight == 0.0:
            continue
        evidence_total += weight
        for i, v in enumerate(order):
            totals[id(v)][assignment[i]] += weight

    if evidence_total == 0.0:
        raise ValueError(
            "the evidence has probability zero under this graph, so there is "
            "nothing to condition on"
        )
    return order, totals, evidence_total


def posterior(graph, query, evidence=None) -> Distribution:
    """P(query | evidence).

    `query` is just the variable you are asking about.  It is not marked in the
    graph and carries no special status -- being the hypothesis is a fact about
    the question, not about the causal structure.
    """
    graph._require(query)
    _, totals, total = _enumerate(graph, evidence)
    return Distribution(query, tuple(t / total for t in totals[id(query)]))


def marginals(graph, evidence=None) -> "dict[Variable, Distribution]":
    """P(v | evidence) for every variable `v`, in one pass."""
    order, totals, total = _enumerate(graph, evidence)
    return {
        v: Distribution(v, tuple(t / total for t in totals[id(v)])) for v in order
    }
