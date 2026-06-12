"""D-separation of a node's inputs, with nothing observed.

The question is "how many independent lines of evidence does this node have?".
With no node observed, two inputs of a target are d-connected iff their upstream
cones intersect: any active (no-collider) path between them is either a directed
chain (one is an ancestor of the other) or a fork at a shared ancestor. The path
through the target itself is always blocked — the target is an unobserved collider
over its inputs. (This is exactly v32's `d_separated_branch_groups`.)

So grouping is a union-find over the inputs, merging any two whose cones overlap.
A `DSepGroup` reports both the inputs it merges (`parents`) and the de-duplicated
union of their cones (`nodes`), so a shared ancestor is counted once.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from ._util import ancestors, as_bn

if TYPE_CHECKING:
    from ..core import Node


@dataclass(frozen=True)
class DSepGroup:
    """One d-separated group of a target's inputs. `parents` are the target inputs
    in this group; `nodes` is the de-duplicated union of their upstream cones (each
    parent plus its ancestors), so a shared ancestor is counted once."""

    parents: frozenset["Node"]
    nodes: frozenset["Node"]


def _cone(bn, node: "Node") -> frozenset["Node"]:
    """The upstream cone of `node`: itself plus its ancestors."""
    return frozenset({node}) | ancestors(bn, node)


def d_separated_groups(bn_or_target, target: Optional["Node"] = None) -> list[DSepGroup]:
    """Partition `target`'s inputs into d-separated groups (nothing observed).

    Two inputs share a group iff their upstream cones intersect. Returns one
    `DSepGroup` per group, in the target's input order. The group count is the
    number of independent evidence branches; `len(group.nodes)` is the size of each
    branch's evidence base.
    """
    bn, default = as_bn(bn_or_target)
    target = target if target is not None else default
    if target is None:
        raise ValueError("d_separated_groups needs a target node")

    parents = list(bn.compiled_cpd(target).inputs)
    cones = {p: _cone(bn, p) for p in parents}

    # union-find: merge two inputs whose cones overlap (a shared ancestor).
    uf: dict["Node", "Node"] = {p: p for p in parents}

    def find(x: "Node") -> "Node":
        while uf[x] is not x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    def union(a: "Node", b: "Node") -> None:
        ra, rb = find(a), find(b)
        if ra is not rb:
            uf[ra] = rb

    for i in range(len(parents)):
        for j in range(i + 1, len(parents)):
            if cones[parents[i]] & cones[parents[j]]:
                union(parents[i], parents[j])

    grouped: dict["Node", list["Node"]] = {}
    for p in parents:
        grouped.setdefault(find(p), []).append(p)

    groups = []
    for members in grouped.values():
        node_union = frozenset().union(*(cones[p] for p in members))
        groups.append(DSepGroup(parents=frozenset(members), nodes=node_union))
    return groups
