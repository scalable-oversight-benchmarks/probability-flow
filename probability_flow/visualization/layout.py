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

A target with EFFECTS (claims it feeds, see `aspic.compile`) keeps the centre.
Its effect side — the effects, their descendants and their co-causes — rings
outward by the mirror rule (`image._depths`: longest path away from the target)
and takes one contiguous arc centred on the bottom, sized by its node count, one
sector per `effect_groups` group; the cause branches fan over the rest. A
sink-rooted network has no effect side and lays out exactly as before.

`radial_positions(bn, target)` returns `{node: (x, y)}` for feeding the renderer
via `render(..., layout="radial")`.
"""
from __future__ import annotations

import numpy as np

from .image import R_NODE, _depths, _layers

_COLLIDE = 2.3   # hard-core collision kicks in within this * R_NODE (the min node gap)
_EFFECT_ARC_CENTRE = 1.5 * np.pi   # the effect side hangs below the target


def _sink(bn):
    """The default root: the first node that feeds nothing (no outgoing edge).
    Right for a sink-rooted network; a network whose target has effects must
    name its target, since there the sink is an effect."""
    used = {i for n in bn.nodes for i in bn.compiled_cpd(n).inputs}
    sinks = [n for n in bn.nodes if n not in used]
    return sinks[0] if sinks else bn.nodes[-1]


def _radial_angles(bn, target, outward, depth, gap_frac):
    """Angle per node. `outward[n]` are n's neighbours one ring farther from the
    target and `depth[n]` its ring (both from `image._depths`); on a sink-rooted
    network `outward` is just each node's inputs."""
    from ..metrics import d_separated_groups, effect_groups

    # Sort the groups and their parents by node id. d_separated_groups returns sets,
    # whose iteration order is hash-seed-dependent; without this the whole layout
    # (and its crossing count) varies between processes for the same network.
    cause_groups = sorted(d_separated_groups(bn, target),
                          key=lambda g: min(n.id for n in g.nodes))
    eff_groups = sorted(effect_groups(bn, target),
                        key=lambda g: min(n.id for n in g.nodes))

    def dfs_leaves(heads):
        seen, order = set(), []

        def rec(n):
            if n in seen:
                return
            seen.add(n)
            if not outward[n]:
                order.append(n)
            else:
                for i in outward[n]:
                    rec(i)
        for p in heads:
            rec(p)
        return order

    cause = [(g, dfs_leaves(sorted(g.parents, key=lambda n: n.id)))
             for g in cause_groups]
    cause = [(g, gl) for g, gl in cause if gl]
    eff = [(g, dfs_leaves(sorted(g.children, key=lambda n: n.id)))
           for g in eff_groups]
    eff = [(g, gl) for g, gl in eff if gl]
    nodes = list(bn.nodes)
    if not cause and not eff:                       # no leaf reaches the root
        return {n: 2.0 * np.pi * i / max(1, len(nodes)) for i, n in enumerate(nodes)}

    ng = len(cause) + len(eff)
    # Each branch gets a contiguous arc whose width is proportional to its NODE count
    # (not just its leaf count), so a deep, node-heavy branch fans across a wide arc
    # rather than collapsing into a narrow spoke that drags the layout off-centre.
    # Leaves spread evenly inside the arc; a small inter-branch gap keeps branches
    # distinct. The effect groups, when there are any, sit together in one block
    # centred on the bottom; the cause groups take the rest of the circle.
    total = sum(len(g.nodes) for g, _ in cause + eff) or 1
    gap = (gap_frac * 2 * np.pi / ng) if ng > 1 else 0.0
    span = 2 * np.pi - gap * ng

    def place(block, cursor):
        for g, gl in block:
            width = span * (len(g.nodes) / total)
            m = max(1, len(gl))
            for k, leaf in enumerate(gl):
                leaf_angle[leaf] = cursor + width * ((k + 0.5) / m)
            cursor += width + gap
        return cursor

    leaf_angle: dict = {}
    if eff:
        eff_block = (span * sum(len(g.nodes) for g, _ in eff) / total
                     + gap * (len(eff) - 1))
        cursor = place(eff, _EFFECT_ARC_CENTRE - eff_block / 2.0)
        place(cause, cursor + gap)
    else:
        place(cause, gap / 2.0)

    # Tidy-tree internal placement: work from the outermost ring inward (a node's
    # outward neighbours are always strictly farther, so they are placed first)
    # and set each internal node to the circular mean of its DIRECT outward
    # neighbours' angles. A node then sits centred over them and a branching
    # subtree fans out, instead of every internal node collapsing onto its whole
    # subtree's leaf-centroid.
    ang: dict = dict(leaf_angle)
    for n in sorted(nodes, key=lambda x: (-(depth.get(x) or 0), x.id)):
        if n in ang:
            continue
        ch = [ang[i] for i in outward[n] if i in ang]
        if ch:
            ang[n] = float(np.arctan2(sum(np.sin(c) for c in ch),
                                      sum(np.cos(c) for c in ch)))
        else:
            ang[n] = 2.0 * np.pi * nodes.index(n) / max(1, len(nodes))
    return ang


def _relax(pos, R, root_i, ea, eb, sa, sb, mod, k_anchor, *, iters, L0,
           k_rep=2.2, k_spring=0.0, k_sib=0.0, k_coll=1.4, record=False):
    """Angular relaxation that *evens out* the spacing the d-separation assignment
    produced, without disturbing its global spread. All pairs repel (short range,
    harder across d-separated groups via `mod`), and below `_COLLIDE` get a stiff
    hard-core push, so nodes settle to even gaps and never overlap. A weak anchor to
    the start (`pos0`) holds the assignment's balance, and the radius is re-snapped
    to the depth ring each step so it all acts angularly with the root at the centre.

    The edge / co-input springs (`ea→eb`, `sa,sb`) default OFF (`k_spring=k_sib=0`):
    on this fixed-radius layout a spring pulling connected nodes to a rest length
    collapses a branch's angular spread into a lopsided clump (it suits a *free*
    layout, not concentric rings). Clustering instead comes from the assignment,
    which already lays each subtree in a contiguous arc. With `record`, returns
    `(final, [pos per iteration])` — the trajectory to animate."""
    keep = R > 0
    pos0 = pos.copy()
    d_min = _COLLIDE * R_NODE
    frames = []
    for it in range(iters):
        diff = pos[:, None, :] - pos[None, :, :]
        d2 = (diff ** 2).sum(-1) + 1e-3
        d = np.sqrt(d2)
        # soft long-range repulsion + a hard-core collision push within d_min.
        mag = k_rep * mod / d2 + k_coll * np.maximum(0.0, d_min - d)
        np.fill_diagonal(mag, 0.0)
        disp = (mag[..., None] * diff / d[..., None]).sum(1)
        for ia, ib, k in ((ea, eb, k_spring), (sa, sb, k_sib)):
            if k and len(ia):                        # springs off by default (see above)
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
        if record:
            frames.append(pos.copy())
    return (pos, frames) if record else pos


def _separate_ring(angles, tiebreak, g):
    """Guarantee a minimum angular gap `g` between nodes on one ring while
    **preserving the spread** the layout already has. Untouched if every pair is
    already `g` apart (the common case). Otherwise only the crowded clusters are
    pushed open — large gaps are kept — by cutting the circle at its widest gap and
    enforcing the minimum gap along the resulting line. The old behaviour collapsed
    the whole ring to a minimal arc centred on the mean, which turned a few
    too-close nodes into a lopsided pile by dragging well-separated nodes inward.
    Falls back to uniform spacing only if the preserved gaps genuinely cannot fit."""
    n = len(angles)
    if n < 2:
        return list(angles)
    twopi = 2.0 * np.pi
    order = sorted(range(n), key=lambda i: (angles[i] % twopi, tiebreak[i]))
    a = [angles[order[k]] % twopi for k in range(n)]
    gaps = [(a[(k + 1) % n] - a[k]) % twopi for k in range(n)]
    if min(gaps) >= g - 1e-9:
        return list(angles)
    g = min(g, twopi / n)                          # can't fit more than this
    c = int(np.argmax(gaps))                        # cut after the widest gap (the seam)
    seq = [order[(c + 1 + k) % n] for k in range(n)]
    b = [angles[seq[0]] % twopi]
    for k in range(1, n):                           # unwrap into an increasing line
        nxt = angles[seq[k]] % twopi
        while nxt < b[-1]:
            nxt += twopi
        b.append(nxt)
    lo = b[0]
    for _ in range(200):                            # push only the overlapping pairs
        moved = 0.0
        for k in range(n - 1):
            d = g - (b[k + 1] - b[k])
            if d > 1e-12:
                b[k] -= d / 2.0
                b[k + 1] += d / 2.0
                moved = max(moved, d / 2.0)
        if b[0] < lo:                               # keep the seam anchored
            sh = lo - b[0]
            b = [v + sh for v in b]
        if moved < 1e-9:
            break
    if (twopi - (b[-1] - b[0])) < g - 1e-9:         # seam closed up: can't preserve
        b = [lo + k * g for k in range(n)]          # fall back to uniform spacing
    out = [0.0] * n
    for k, i in enumerate(seq):
        out[i] = b[k]
    return out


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


def _setup(bn, target, *, ring, gap_frac, k_anchor, dsep_rep, init):
    """Assemble everything the relaxation needs: resolved target, ring radii `R`,
    spring index arrays, the d-separation repulsion modulation `mod`, the anchor
    weight, and the initial positions. With `init` (a previous `{node: (x, y)}`),
    existing nodes start where they were and a new node spawns at the mean of its
    already-placed neighbours — a *warm start*, so adding a node nudges the layout
    locally instead of recomputing it from scratch. `r0` is each node's starting
    radius (the previous radius, or a new node's spawn radius), used to ease the
    radial transition when a node's depth ring changes."""
    from ..metrics import d_separated_groups, effect_groups

    target = target if target is not None else _sink(bn)
    nodes = list(bn.nodes)
    idx = {n: i for i, n in enumerate(nodes)}
    inputs_of = {n: list(bn.compiled_cpd(n).inputs) for n in nodes}
    edge_dicts = [{"u": inp, "v": n} for n in nodes for inp in inputs_of[n]]
    # rings around the target on both sides (`image._depths`); a node in a
    # separate component has no ring of its own: keep it where the plain
    # layering puts it, or on a ring of its own beyond everything if that is
    # the centre — never piled on top of the target
    ring_of, _effect, outward = _depths(nodes, edge_dicts, target)
    layer = _layers(nodes, edge_dicts)
    maxl = max((d for d in ring_of.values() if d is not None), default=0)
    depth = np.array([0.0 if n is target else
                      float(ring_of[n] if ring_of[n] is not None
                            else (layer[n] or maxl + 1))
                      for n in nodes])

    ang = _radial_angles(bn, target, outward, ring_of, gap_frac)
    R = depth * ring
    root_i = idx[target]
    pos = np.array([[R[idx[n]] * np.cos(ang[n]), R[idx[n]] * np.sin(ang[n])]
                    for n in nodes])
    pos[root_i] = [0.0, 0.0]

    if init is not None:                       # warm start from the previous layout
        consumers: dict = {n: [] for n in nodes}
        for n in nodes:
            for inp in inputs_of[n]:
                consumers[inp].append(n)
        for n in nodes:
            i = idx[n]
            if n in init:
                pos[i] = [float(init[n][0]), float(init[n][1])]
            else:                              # new node: spawn at its neighbours,
                nb = [init[m] for m in inputs_of[n] + consumers[n] if m in init]
                if nb:                         # nudged toward its own ring sector so
                    #                            it never starts exactly on the centre
                    pos[i] = 0.85 * np.mean(nb, axis=0) + 0.15 * pos[i]
        pos[root_i] = [0.0, 0.0]
    r0 = np.hypot(pos[:, 0], pos[:, 1])

    # every group on either side repels the others harder (`dsep_rep`)
    groups = list(d_separated_groups(bn, target)) + list(effect_groups(bn, target))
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
    sibs = sorted({(min(idx[i], idx[j]), max(idx[i], idx[j]))
                   for n in nodes for a, i in enumerate(inputs_of[n])
                   for j in inputs_of[n][a + 1:]})    # sorted: stable across processes
    sa = np.array([s[0] for s in sibs], dtype=int)
    sb = np.array([s[1] for s in sibs], dtype=int)
    return {"target": target, "nodes": nodes, "idx": idx, "R": R, "r0": r0,
            "root_i": root_i, "pos": pos, "ea": ea, "eb": eb, "sa": sa, "sb": sb,
            "mod": mod, "anchor": anchor, "ring": ring}


def _segs_cross(a, b, c, d):
    """Whether open segments a-b and c-d properly cross (shared endpoints excluded
    by the caller)."""
    def ccw(p, q, r):
        return (r[1] - p[1]) * (q[0] - p[0]) - (q[1] - p[1]) * (r[0] - p[0])
    return ((ccw(c, d, a) > 0) != (ccw(c, d, b) > 0) and
            (ccw(a, b, c) > 0) != (ccw(a, b, d) > 0))


def _count_crossings(edges, pos):
    """Number of edge pairs whose straight segments cross. `edges` are `(u, v)`
    node pairs; edges sharing an endpoint are skipped (they meet, not cross)."""
    n = 0
    for i in range(len(edges)):
        u1, v1 = edges[i]
        for j in range(i + 1, len(edges)):
            u2, v2 = edges[j]
            if u1 is u2 or u1 is v2 or v1 is u2 or v1 is v2:
                continue
            if _segs_cross(pos[u1], pos[v1], pos[u2], pos[v2]):
                n += 1
    return n


def _uncross_loops(bn, pos, target):
    """Reduce edge crossings by reordering only the nodes that *can* cross — those
    on a ring that contains a loop / shared node (a node with >1 parent or >1 child;
    in a polytree there are none, so it is skipped untouched). For each such ring it
    tries the consumer/parent **barycentre** order and keeps it only if the total
    crossing count strictly drops (a do-no-harm gate, so a clean layout can never be
    made worse). Crossings come only from non-tree structure, so this leaves the
    tree-like majority of every graph exactly where it was."""
    from ..metrics import is_polytree
    if is_polytree(bn):
        return pos
    pos = dict(pos)
    edges = [(i, n) for n in bn.nodes for i in bn.compiled_cpd(n).inputs]
    consumers: dict = {n: [] for n in bn.nodes}
    for n in bn.nodes:
        for i in bn.compiled_cpd(n).inputs:
            consumers[i].append(n)

    def ang(n):
        return np.arctan2(pos[n][1], pos[n][0]) % (2 * np.pi)

    rings: dict = {}
    for n in bn.nodes:
        r = round(float(np.hypot(*pos[n])), 6)
        if r > 1e-9:
            rings.setdefault(r, []).append(n)
    loop_rings = sorted(r for r, mem in rings.items()
                        if any(len(consumers[n]) > 1
                               or len(bn.compiled_cpd(n).inputs) > 1 for n in mem))
    for _ in range(4):
        for r in loop_rings:
            mem = rings[r]
            if len(mem) < 2:
                continue
            slots = sorted(ang(n) for n in mem)

            def bary(n):
                nb = consumers[n] + list(bn.compiled_cpd(n).inputs)
                if not nb:
                    return ang(n)
                return float(np.arctan2(sum(np.sin(ang(m)) for m in nb),
                                        sum(np.cos(ang(m)) for m in nb))) % (2 * np.pi)
            order = sorted(mem, key=lambda n: (bary(n), n.id))   # n.id: deterministic
            trial = dict(pos)
            for n, a in zip(order, slots):
                trial[n] = (r * np.cos(a), r * np.sin(a))
            if _count_crossings(edges, trial) < _count_crossings(edges, pos):
                pos = trial
    return pos


def radial_positions(bn, target=None, *, ring=2.9, relax=True, iters=500,
                     gap_frac=0.22, k_anchor=0.18, dsep_rep=1.8, init=None,
                     uncross=True):
    """`{node: (x, y)}` for a root-centred radial layout. `target` defaults to the
    network's sink (its root) — pass it explicitly for a target that has effects,
    since there the sink is an effect. The d-separation assignment fans each
    branch around the root (the effect side, if any, in one arc at the bottom);
    with `relax`, repulsion then evens out the angular spacing (without
    collapsing that spread — see `_relax`) while depths stay ringed. With `uncross`,
    a final pass reorders loop nodes to cut edge crossings (a no-op on polytrees,
    gated so it never adds crossings). `init` warm-starts from a previous layout
    (see `_setup`); the result is deterministic across processes."""
    s = _setup(bn, target, ring=ring, gap_frac=gap_frac, k_anchor=k_anchor,
               dsep_rep=dsep_rep, init=init)
    pos = s["pos"]
    if relax:
        pos = _relax(pos, s["R"], s["root_i"], s["ea"], s["eb"], s["sa"], s["sb"],
                     s["mod"], s["anchor"], iters=iters, L0=ring)
    pos = _separate_rings(pos, s["R"])         # guarantee no two nodes overlap
    idx = s["idx"]
    out = {n: (float(pos[idx[n], 0]), float(pos[idx[n], 1])) for n in s["nodes"]}
    if uncross:
        out = _uncross_loops(bn, out, s["target"])
    return out


def radial_frames(bn, target=None, *, init=None, ring=2.9, iters=240,
                  record_every=6, gap_frac=0.22, k_anchor=0.18, dsep_rep=1.8,
                  ease=True):
    """A list of `{node: (x, y)}` snapshots tracing the force relaxation from `init`
    (the previous layout) to the settled layout — the trajectory to animate, like
    Obsidian's graph breathing when a node is added. Existing nodes barely move; a
    new node spawns at its attachment point and glides out to its depth ring (its
    radius eased from the spawn radius to the ring, so a depth change reads as a
    smooth slide rather than a teleport). The final frame is exactly the canonical
    static `radial_positions`, so the animation lands on the real layout."""
    s = _setup(bn, target, ring=ring, gap_frac=gap_frac, k_anchor=k_anchor,
               dsep_rep=dsep_rep, init=init)
    _, frames = _relax(s["pos"], s["R"], s["root_i"], s["ea"], s["eb"], s["sa"],
                       s["sb"], s["mod"], s["anchor"], iters=iters, L0=ring,
                       record=True)
    frames = frames[::max(1, record_every)]
    nodes, idx, R, r0, root_i = (s["nodes"], s["idx"], s["R"], s["r0"], s["root_i"])
    out = []
    T = len(frames)
    for t, arr in enumerate(frames):
        frac = (t + 1) / T
        e = frac * frac * (3 - 2 * frac) if ease else frac     # smoothstep
        f = {}
        for n in nodes:
            i = idx[n]
            a = np.arctan2(arr[i, 1], arr[i, 0])
            rad = (1 - e) * r0[i] + e * R[i]                   # ease the radius
            f[n] = (float(rad * np.cos(a)), float(rad * np.sin(a)))
        f[nodes[root_i]] = (0.0, 0.0)
        out.append(f)
    out.append(radial_positions(bn, target, ring=ring, gap_frac=gap_frac,
                                k_anchor=k_anchor, dsep_rep=dsep_rep, init=init,
                                uncross=False))   # a discrete reorder would jump
    return out
