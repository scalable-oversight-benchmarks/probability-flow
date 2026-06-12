"""How far the graph is from a tree.

The canonical measure is the **circuit rank** (a.k.a. cyclomatic number / first
Betti number) of the undirected skeleton: `|E| - |V| + (#components)`, the minimum
number of edges to remove to break every undirected cycle. It is 0 exactly when
the graph is a polytree (singly connected) — and a polytree is precisely where
loopy BP is exact, so `circuit_rank == 0` certifies that `LoopySolver` returns the
true marginals here. Above 0 it counts the independent loops.

This is computed on the *undirected* skeleton (drop arrow directions), so it
catches the loops loopy BP actually struggles with — e.g. a diamond, or a
non-disjoint undercut where the attacked edge and its undercutter share a premise.
Treewidth (exact-inference cost) and girth (shortest loop) are heavier
tree-likeness measures left to a later pass; see docs/metrics.md.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from ._util import ancestors, as_bn

if TYPE_CHECKING:
    from ..core import Node


def _skeleton(bn, node: Optional["Node"]):
    """The undirected skeleton (nodes, edges) of the whole network, or of `node`'s
    upstream cone. Edges are `frozenset({a, b})` pairs; the graph is simple (one
    CPD per node, no self-loops)."""
    if node is None:
        nodes = set(bn.nodes)
    else:
        nodes = set(ancestors(bn, node)) | {node}
    edges = set()
    for n in nodes:
        for i in bn.compiled_cpd(n).inputs:
            if i in nodes:
                edges.add(frozenset((n, i)))
    return nodes, edges


def _components(nodes, edges) -> int:
    """Number of connected components of an undirected graph (union-find)."""
    uf = {n: n for n in nodes}

    def find(x):
        while uf[x] is not x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    for e in edges:
        a, b = tuple(e)
        ra, rb = find(a), find(b)
        if ra is not rb:
            uf[ra] = rb
    return len({find(n) for n in nodes})


def circuit_rank(bn_or_target, node: Optional["Node"] = None) -> int:
    """Independent undirected loops in the skeleton: `|E| - |V| + #components`.
    `0` iff the (sub)graph is a polytree. With `node`, restricts to its upstream
    cone; otherwise the whole network."""
    bn, default = as_bn(bn_or_target)
    target = node if node is not None else default
    nodes, edges = _skeleton(bn, target)
    if not nodes:
        return 0
    return len(edges) - len(nodes) + _components(nodes, edges)


#: The circuit rank is the minimum number of edges to cut to reach a forest, i.e.
#: the graph's distance from a tree. Exposed under that name for readability.
def distance_from_tree(bn_or_target, node: Optional["Node"] = None) -> int:
    """Alias for `circuit_rank`: the distance from a tree (loops to cut)."""
    return circuit_rank(bn_or_target, node)


def is_polytree(bn_or_target, node: Optional["Node"] = None) -> bool:
    """Whether the (sub)graph is singly connected (circuit rank 0). Exactly the
    regime where loopy BP is exact."""
    return circuit_rank(bn_or_target, node) == 0
