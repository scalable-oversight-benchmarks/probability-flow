"""Structural metrics: how big and how deep the graph upstream of a node is.

All operate on the compiled inputs, so they see the true lowered structure (an
ASPIC strict conclusion's hidden `D`, the undercut splice), not the authoring
graph. Each accepts a `BayesianNetwork` or a target node (see `_util.as_bn`).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from ._util import ancestors, as_bn

if TYPE_CHECKING:
    from ..core import Node


def _target(bn_or_target, node):
    bn, default = as_bn(bn_or_target)
    return bn, node if node is not None else default


def upstream_nodes(bn_or_target, node: Optional["Node"] = None) -> frozenset["Node"]:
    """The nodes strictly upstream of `node` (its transitive inputs)."""
    bn, target = _target(bn_or_target, node)
    if target is None:
        raise ValueError("upstream_nodes needs a target node")
    return ancestors(bn, target)


def upstream_size(bn_or_target, node: Optional["Node"] = None) -> int:
    """How many nodes sit upstream of `node` (the size of its evidence base)."""
    return len(upstream_nodes(bn_or_target, node))


def max_depth(bn_or_target, node: Optional["Node"] = None) -> int:
    """Longest directed input-path ending at `node` (a premise is depth 0). With
    no `node`, the network-wide maximum over all nodes."""
    bn, target = _target(bn_or_target, node)
    memo: dict["Node", int] = {}

    def depth(n: "Node") -> int:
        if n not in memo:
            ins = bn.compiled_cpd(n).inputs
            memo[n] = 0 if not ins else 1 + max(depth(i) for i in ins)
        return memo[n]

    if target is not None:
        return depth(target)
    return max((depth(n) for n in bn.nodes), default=0)
