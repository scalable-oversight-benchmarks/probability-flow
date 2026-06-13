"""Radial layout: the root at the centre, evidence radiating outward.

An alternative to the layered (root-at-bottom) layout in `image._positions`. The
root sits at the origin and radius grows with depth, so the root repels everything
outward and depths separate into rings. The angle comes from a radial-tree
assignment driven by **d-separation**: each independent evidence branch (a
d-separated group) gets its own angular sector with a gap between sectors, leaves
spread across the sector in DFS order so siblings stay adjacent, and every internal
node sits at the circular mean of its cone's leaves — a node shared across branches
naturally bridges the sectors it spans. A force relaxation then settles related
nodes (argument edges and co-input siblings) at an equilibrium distance — pushed
apart when too close, pulled together when too far — so each branch clusters
instead of spreading maximally, while the radius stays pinned to the depth ring so
the root remains centred.

`radial_positions(bn, target)` returns `{node: (x, y)}` for feeding the renderer
via `render(..., layout="radial")`.
"""
from __future__ import annotations

import numpy as np

from .image import R_NODE, _layers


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
    ng = max(1, len(groups))
    # Give every independent branch an *equal* slot spaced evenly around the whole
    # circle (not a contiguous, size-proportional arc), so a few large branches plus
    # some singletons still spread around the root instead of bunching to one side
    # and shoving the root off-centre. A gap between slots keeps branches distinct.
    slot = 2 * np.pi / ng
    half = slot * (1.0 - (gap_frac if ng > 1 else 0.0)) / 2.0

    leaf_angle: dict = {}
    for gi, gl in enumerate(group_leaves):
        centre = slot * (gi + 0.5)
        m = max(1, len(gl))
        for k, leaf in enumerate(gl):
            leaf_angle[leaf] = centre - half + 2 * half * ((k + 0.5) / m)

    ang: dict = {}
    nodes = list(bn.nodes)
    for i, n in enumerate(nodes):
        cone = ancestors(bn, n) | {n}
        ls = [c for c in cone if not inputs_of[c] and c in leaf_angle]
        if ls:
            xs = float(np.mean([np.cos(leaf_angle[c]) for c in ls]))
            ys = float(np.mean([np.sin(leaf_angle[c]) for c in ls]))
            ang[n] = float(np.arctan2(ys, xs))
        else:
            # a node with no reachable leaf (a disconnected / malformed sub-graph that
            # never reaches the root): spread these distinctly rather than stacking
            # them all at angle 0.
            ang[n] = 2.0 * np.pi * i / max(1, len(nodes))
    return ang


def _relax(pos, R, root_i, ea, eb, sa, sb, mod, k_anchor, *, iters, L0,
           k_rep=2.2, k_spring=0.7, k_sib=0.45):
    """Equilibrium-distance relaxation on the angle. All pairs repel (short range,
    harder across d-separated groups via `mod`); related pairs — argument edges
    (`ea→eb`) and co-input siblings (`sa,sb`) — sit on springs with rest length
    `L0`, so they are pushed apart when closer and pulled together when farther,
    which clusters a branch instead of spreading it maximally. A weak anchor to the
    radial-tree start (`pos0`) keeps a connected blob from collapsing off-centre,
    and the radius is re-snapped to the depth ring each step so all of this acts
    angularly and the root stays at the centre."""
    keep = R > 0
    pos0 = pos.copy()
    for it in range(iters):
        diff = pos[:, None, :] - pos[None, :, :]
        d2 = (diff ** 2).sum(-1) + 1e-3
        rep = k_rep * mod / d2
        np.fill_diagonal(rep, 0.0)
        disp = (rep[..., None] * diff / np.sqrt(d2)[..., None]).sum(1)
        for ia, ib, k in ((ea, eb, k_spring), (sa, sb, k_sib)):
            if len(ia):
                dv = pos[ib] - pos[ia]
                L = np.hypot(dv[:, 0], dv[:, 1]) + 1e-9
                f = (k * (L - L0) / L)[:, None] * dv
                np.add.at(disp, ia, f)
                np.add.at(disp, ib, -f)
        disp += k_anchor * (pos0 - pos)
        dv = disp * (0.1 * (1.0 - 0.8 * it / iters))
        dn = np.hypot(dv[:, 0], dv[:, 1]) + 1e-9
        pos = pos + dv * np.minimum(1.0, 0.5 / dn)[:, None]
        pos[root_i] = [0.0, 0.0]
        r = np.hypot(pos[:, 0], pos[:, 1]) + 1e-9
        pos[keep] = (pos[keep] / r[keep, None]) * R[keep, None]
    return pos


def _separate_ring(angles, tiebreak, g):
    """Guarantee a minimum angular gap `g` between nodes on one ring. Untouched if
    they are already at least `g` apart (the common case — the relax spread them);
    otherwise laid out at a uniform gap starting after the largest empty arc and
    recentred on the original mean, so distinct nodes never coincide even when the
    angle assignment is degenerate (a disconnected / malformed sub-graph)."""
    n = len(angles)
    if n < 2:
        return list(angles)
    twopi = 2.0 * np.pi
    order = sorted(range(n), key=lambda i: (angles[i] % twopi, tiebreak[i]))
    a = [angles[order[k]] % twopi for k in range(n)]
    gaps = [(a[(k + 1) % n] - a[k]) % twopi for k in range(n)]
    if min(gaps) >= g - 1e-9:
        return list(angles)
    g = min(g, twopi / n)                          # even spacing if it cannot fit
    c = int(np.argmax(gaps))                        # start just after the largest gap
    seq = [order[(c + 1 + k) % n] for k in range(n)]
    start = angles[seq[0]]
    placed = {seq[k]: start + k * g for k in range(n)}
    cm = float(np.arctan2(np.mean([np.sin(t) for t in angles]),
                          np.mean([np.cos(t) for t in angles])))
    shift = cm - (start + (n - 1) / 2.0 * g)        # recentre, don't rotate the ring
    return [placed[i] + shift for i in range(n)]


def _separate_rings(pos, R):
    """Apply `_separate_ring` to every depth ring so no two nodes overlap."""
    rings: dict = {}
    for i in range(len(R)):
        if R[i] > 0:
            rings.setdefault(round(float(R[i]), 6), []).append(i)
    for radius, members in rings.items():
        if len(members) < 2:
            continue
        angs = [float(np.arctan2(pos[i, 1], pos[i, 0])) for i in members]
        new = _separate_ring(angs, members, (2.3 * R_NODE) / radius)
        for i, a in zip(members, new):
            pos[i] = [radius * np.cos(a), radius * np.sin(a)]
    return pos


def radial_positions(bn, target=None, *, ring=2.9, relax=True, iters=500,
                     gap_frac=0.22, k_anchor=0.18, dsep_rep=1.8):
    """`{node: (x, y)}` for a root-centred radial layout. `target` defaults to the
    network's sink (its root). With `relax`, related nodes settle at an equilibrium
    distance (clustering each branch) while the root stays centred and depths stay
    ringed. Deterministic."""
    from ..metrics import d_separated_groups

    target = target if target is not None else _sink(bn)
    nodes = list(bn.nodes)
    idx = {n: i for i, n in enumerate(nodes)}
    inputs_of = {n: list(bn.compiled_cpd(n).inputs) for n in nodes}
    edge_dicts = [{"u": inp, "v": n} for n in nodes for inp in inputs_of[n]]
    layer = _layers(nodes, edge_dicts)
    # `_layers` gives the root (the sink) depth 0; a disconnected node feeds nothing
    # so it also lands at 0. Push such orphans out to their own ring rather than
    # piling them on top of the root at the centre.
    maxl = max(layer.values(), default=0)
    depth = np.array([0.0 if n is target else float(layer[n] or maxl + 1)
                      for n in nodes])

    ang = _radial_angles(bn, target, inputs_of, gap_frac)
    R = depth * ring
    pos = np.array([[R[idx[n]] * np.cos(ang[n]), R[idx[n]] * np.sin(ang[n])]
                    for n in nodes])
    root_i = idx[target]
    pos[root_i] = [0.0, 0.0]

    if relax:
        groups = d_separated_groups(bn, target)
        ng = max(1, len(groups))
        # many independent branches balance themselves around the root, so a light
        # anchor lets them cluster; few (a densely shared blob) have nothing to fan,
        # so anchor hard to the radial-tree to keep the root central.
        anchor = k_anchor * (1.0 + 8.0 / ng ** 2)
        grp = np.full(len(nodes), -1)
        for gi, g in enumerate(groups):
            for n in g.nodes:
                if grp[idx[n]] == -1:
                    grp[idx[n]] = gi
        same = grp[:, None] == grp[None, :]
        known = (grp[:, None] >= 0) & (grp[None, :] >= 0)
        mod = np.where(known & ~same, dsep_rep, 1.0)

        ea = np.array([idx[i] for n in nodes for i in inputs_of[n]], dtype=int)
        eb = np.array([idx[n] for n in nodes for _ in inputs_of[n]], dtype=int)
        sibs = {(min(idx[i], idx[j]), max(idx[i], idx[j]))
                for n in nodes for a, i in enumerate(inputs_of[n])
                for j in inputs_of[n][a + 1:]}
        sa = np.array([s[0] for s in sibs], dtype=int)
        sb = np.array([s[1] for s in sibs], dtype=int)
        pos = _relax(pos, R, root_i, ea, eb, sa, sb, mod, anchor,
                     iters=iters, L0=ring)
    pos = _separate_rings(pos, R)             # guarantee no two nodes overlap
    return {n: (float(pos[idx[n], 0]), float(pos[idx[n], 1])) for n in nodes}
