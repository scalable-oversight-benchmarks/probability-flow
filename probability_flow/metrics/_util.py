"""Shared helpers for the metrics seam.

`as_bn` lets every public metric accept either a compiled `BayesianNetwork` or a
target node (compiled on the spot), so `metrics.circuit_rank(guilty)` works for a
one-off while `metrics.circuit_rank(bn)` reuses a cached compile. `ancestors`
walks the compiled inputs once; it is the substrate for upstream size, the
d-separation cones, and the loopiness skeleton.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from ..core import BayesianNetwork

if TYPE_CHECKING:
    from ..core import Node


def as_bn(obj) -> tuple["BayesianNetwork", Optional["Node"]]:
    """Resolve `obj` to `(bn, default_target)`.

    A `BayesianNetwork` is returned as-is with no default target; anything else is
    treated as a target node and compiled (`obj.compile()`), with itself as the
    default target. Metrics stay pure: nothing here mutates the input.
    """
    if isinstance(obj, BayesianNetwork):
        return obj, None
    return obj.compile(), obj


def ancestors(bn: "BayesianNetwork", node: "Node") -> frozenset["Node"]:
    """The strict transitive inputs of `node` (everything upstream, excluding
    `node` itself). Identity-based: nodes are their own keys."""
    seen: set["Node"] = set()
    stack = list(bn.compiled_cpd(node).inputs)
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        stack.extend(bn.compiled_cpd(n).inputs)
    return frozenset(seen)


def children(bn: "BayesianNetwork", node: "Node") -> tuple["Node", ...]:
    """The nodes that take `node` as a direct input, in network order. A compiled
    network records inputs only, so this scans it once."""
    return tuple(n for n in bn.nodes if node in bn.compiled_cpd(n).inputs)


def descendants(bn: "BayesianNetwork", node: "Node") -> frozenset["Node"]:
    """The strict transitive consumers of `node` (everything downstream,
    excluding `node` itself) — the mirror of `ancestors`, for the effect side of
    a target. Builds the reverse index from the compiled inputs once."""
    below: dict["Node", list["Node"]] = {n: [] for n in bn.nodes}
    for n in bn.nodes:
        for i in bn.compiled_cpd(n).inputs:
            below[i].append(n)
    seen: set["Node"] = set()
    stack = list(below[node])
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        stack.extend(below[n])
    return frozenset(seen)
