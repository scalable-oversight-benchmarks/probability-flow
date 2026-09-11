"""D-separation of a node's inputs, with nothing observed — and of its effects,
given the node.

The question is "how many independent lines of evidence does this node have?".
With no node observed, two inputs of a target are d-connected iff their upstream
cones intersect: any active (no-collider) path between them is either a directed
chain (one is an ancestor of the other) or a fork at a shared ancestor. The path
through the target itself is always blocked — the target is an unobserved collider
over its inputs. (This is exactly v32's `d_separated_branch_groups`.) The target's
EFFECTS, when it has any, change nothing here: a path between two inputs that
runs down through the target and an effect passes a collider at each, and with
nothing observed both are blocked. (Observing an effect would activate the
target as a collider and d-connect its inputs; that case is not modelled —
`d_separated_groups` answers the nothing-observed question only.)

So grouping is a union-find over the inputs, merging any two whose cones overlap.
A `DSepGroup` reports both the inputs it merges (`parents`) and the de-duplicated
union of their cones (`nodes`), so a shared ancestor is counted once.

The mirror question for the effect side — "how many independent consequences
does this node have?" — is `effect_groups`: the target's children, grouped by the
overlap of their EFFECT CONES (a child, its descendants, and every ancestor of
those descendants other than the target and the target's own ancestors — the
effects' co-causes). Two children with disjoint cones are d-separated GIVEN the
target: every path between them runs through the target (blocked once it is
conditioned on) or through a shared descendant (a collider, blocked while
unobserved). The tie-breaking convention matches nl-wrapper's
`d_separated_child_groups`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional

from ._util import ancestors, as_bn, children, descendants

if TYPE_CHECKING:
    from ..core import Node


@dataclass(frozen=True)
class DSepGroup:
    """One d-separated group of a target's inputs. `parents` are the target inputs
    in this group; `nodes` is the de-duplicated union of their upstream cones (each
    parent plus its ancestors), so a shared ancestor is counted once."""

    parents: frozenset["Node"]
    nodes: frozenset["Node"]


@dataclass(frozen=True)
class EffectGroup:
    """One group of a target's effects, d-separated from the other groups given
    the target. `children` are the target's direct consumers in this group;
    `nodes` is the de-duplicated union of their effect cones (each child, its
    descendants, and those descendants' co-causes), so a shared descendant or a
    shared co-cause is counted once. Lowered helper nodes (an undercut splice on
    an effect edge, a divorced `D`) appear like any other compiled node."""

    children: frozenset["Node"]
    nodes: frozenset["Node"]


def _cone(bn, node: "Node") -> frozenset["Node"]:
    """The upstream cone of `node`: itself plus its ancestors."""
    return frozenset({node}) | ancestors(bn, node)


def _effect_cone(bn, child: "Node", exclude: frozenset["Node"]) -> frozenset["Node"]:
    """The effect cone headed by `child`: itself, its descendants, and every
    ancestor of those descendants outside `exclude` (the target and the target's
    own ancestors, which are the cause side)."""
    desc = (frozenset({child}) | descendants(bn, child)) - exclude
    cone = set(desc)
    for d in desc:
        cone |= ancestors(bn, d) - exclude
    return frozenset(cone)


def _group_by_overlap(heads: list["Node"], cone_of: Callable[["Node"], frozenset]):
    """Union-find over `heads`, merging any two whose cones overlap. Returns
    [(members, union of their cones)] in first-head order."""
    cones = {h: cone_of(h) for h in heads}
    uf: dict["Node", "Node"] = {h: h for h in heads}

    def find(x: "Node") -> "Node":
        while uf[x] is not x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    def union(a: "Node", b: "Node") -> None:
        ra, rb = find(a), find(b)
        if ra is not rb:
            uf[ra] = rb

    for i in range(len(heads)):
        for j in range(i + 1, len(heads)):
            if cones[heads[i]] & cones[heads[j]]:
                union(heads[i], heads[j])

    grouped: dict["Node", list["Node"]] = {}
    for h in heads:
        grouped.setdefault(find(h), []).append(h)
    return [(members, frozenset().union(*(cones[h] for h in members)))
            for members in grouped.values()]


def d_separated_groups(bn_or_target, target: Optional["Node"] = None) -> list[DSepGroup]:
    """Partition `target`'s inputs into d-separated groups (nothing observed).

    Two inputs share a group iff their upstream cones intersect. Returns one
    `DSepGroup` per group, in the target's input order. The group count is the
    number of independent evidence branches; `len(group.nodes)` is the size of each
    branch's evidence base. Effects of the target do not enter (see the module
    docstring); for the effect side use `effect_groups`.
    """
    bn, default = as_bn(bn_or_target)
    target = target if target is not None else default
    if target is None:
        raise ValueError("d_separated_groups needs a target node")

    parents = list(bn.compiled_cpd(target).inputs)
    return [DSepGroup(parents=frozenset(members), nodes=nodes)
            for members, nodes in _group_by_overlap(
                parents, lambda p: _cone(bn, p))]


def effect_groups(bn_or_target, target: Optional["Node"] = None) -> list[EffectGroup]:
    """Partition `target`'s children (its direct consumers) into groups that are
    d-separated given the target.

    Two children share a group iff their effect cones intersect — a shared
    descendant, or a shared co-cause of their descendants. Returns one
    `EffectGroup` per group, in network order of the children; an empty list for
    a target that is a sink. The group count is the number of independent lines
    of consequence; `len(group.nodes)` is the size of each.
    """
    bn, default = as_bn(bn_or_target)
    target = target if target is not None else default
    if target is None:
        raise ValueError("effect_groups needs a target node")

    exclude = _cone(bn, target)                # the target and its cause side
    heads = list(children(bn, target))
    return [EffectGroup(children=frozenset(members), nodes=nodes)
            for members, nodes in _group_by_overlap(
                heads, lambda c: _effect_cone(bn, c, exclude))]
