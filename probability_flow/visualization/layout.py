"""Radial layout: the root at the centre, evidence radiating outward.

An alternative to the layered (root-at-bottom) layout in `image._positions`. The
root sits at the origin and radius grows with depth, so the root repels everything
outward and depths separate into rings. The angle comes from a radial-tree
assignment driven by **d-separation**: each independent evidence branch (a
d-separated group) gets its own angular sector with a gap between sectors, leaves
spread across the sector in DFS order so siblings stay adjacent, and every internal
node sits at the circular mean of its cone's leaves — a node shared across branches
naturally bridges the sectors it spans. A gentle declutter pass then opens up any
angular crowding while keeping each node pinned to its depth ring.

`radial_positions(bn, target)` returns `{node: (x, y)}` for feeding the renderer
via `render(..., layout="radial")`.
"""
from __future__ import annotations

import numpy as np

from .image import _layers


def _sink(bn):
    """The root: the one node that feeds nothing (no outgoing edge)."""
    used = {i for n in bn.nodes for i in bn.compiled_cpd(n).inputs}
    sinks = [n for n in bn.nodes if n not in used]
    return sinks[0] if sinks else bn.nodes[-1]


def _radial_angles(bn, target, inputs_of, gap_frac):
    from ..metrics import d_separated_groups
    from ..metrics._util import ancestors

    groups = d_separated_groups(bn, target)

    def dfs_leaves(parents):
        seen, order = set(), []

        def rec(n):
            if n in seen:
                return
            seen.add(n)
            if not inputs_of[n]:
                order.append(n)
            else:
                for i in inputs_of[n]:
                    rec(i)
        for p in parents:
            rec(p)
        return order

    group_leaves = [dfs_leaves(list(g.parents)) for g in groups]
    total = sum(len(gl) for gl in group_leaves) or 1
    ng = max(1, len(groups))
    # gaps separate sectors only with more than one group; a single (fully shared)
    # group gets the whole circle.
    gap = 0.0 if ng <= 1 else gap_frac * 2 * np.pi / ng
    usable = 2 * np.pi - gap * ng

    leaf_angle: dict = {}
    cur = 0.0
    for gl in group_leaves:
        span = usable * (len(gl) / total)
        for k, leaf in enumerate(gl):
            leaf_angle[leaf] = cur + span * ((k + 0.5) / max(1, len(gl)))
        cur += span + gap

    ang: dict = {}
    for n in bn.nodes:
        cone = ancestors(bn, n) | {n}
        ls = [c for c in cone if not inputs_of[c] and c in leaf_angle]
        if ls:
            xs = float(np.mean([np.cos(leaf_angle[c]) for c in ls]))
            ys = float(np.mean([np.sin(leaf_angle[c]) for c in ls]))
            ang[n] = float(np.arctan2(ys, xs))
        else:
            ang[n] = 0.0
    return ang


def _declutter(pos, R, root_i, iters):
    """Repel all node pairs, but re-snap each node to its depth ring every step, so
    only the angle drifts to open up crowding — the radial structure is preserved."""
    keep = R > 0
    for it in range(iters):
        diff = pos[:, None, :] - pos[None, :, :]
        d2 = (diff ** 2).sum(-1) + 1e-3
        rep = 0.9 / d2
        np.fill_diagonal(rep, 0.0)
        disp = (rep[..., None] * diff / np.sqrt(d2)[..., None]).sum(1)
        pos = pos + disp * (0.15 * (1.0 - it / iters))
        pos[root_i] = [0.0, 0.0]
        r = np.hypot(pos[:, 0], pos[:, 1]) + 1e-9
        pos[keep] = (pos[keep] / r[keep, None]) * R[keep, None]
    return pos


def radial_positions(bn, target=None, *, ring=2.9, declutter=True, iters=320,
                     gap_frac=0.22):
    """`{node: (x, y)}` for a root-centred radial layout. `target` defaults to the
    network's sink (its root). Deterministic."""
    target = target if target is not None else _sink(bn)
    nodes = list(bn.nodes)
    idx = {n: i for i, n in enumerate(nodes)}
    inputs_of = {n: list(bn.compiled_cpd(n).inputs) for n in nodes}
    edge_dicts = [{"u": inp, "v": n} for n in nodes for inp in inputs_of[n]]
    depth = np.array([float(_layers(nodes, edge_dicts)[n]) for n in nodes])

    ang = _radial_angles(bn, target, inputs_of, gap_frac)
    R = depth * ring
    pos = np.array([[R[idx[n]] * np.cos(ang[n]), R[idx[n]] * np.sin(ang[n])]
                    for n in nodes])
    root_i = idx[target]
    pos[root_i] = [0.0, 0.0]
    if declutter:
        pos = _declutter(pos, R, root_i, iters)
    return {n: (float(pos[idx[n], 0]), float(pos[idx[n], 1])) for n in nodes}
