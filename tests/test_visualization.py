"""Renderer smoke + layout tests, focused on the non-tree (shared / loopy) graphs
the generator now produces. matplotlib is optional, so the rendering tests skip
without it; the pure-layout test needs only the geometry.
"""
import math
import os
import random
import subprocess
import sys
import warnings

import pytest

from probability_flow.aspic import ArgumentGenerator, StructuralParams
from probability_flow.core import ExactSolver, LoopySolver
from probability_flow.metrics import circuit_rank, is_polytree
from probability_flow.visualization.image import (
    FONT,
    MIN_FONT,
    R_NODE,
    X_SPACING,
    _ctrl_for_rad,
    _curve_clearance,
    _fit_label,
    _layers,
    _positions,
    _route_rad,
    marginals,
)
from probability_flow.visualization.layout import _sink, radial_positions


def test_label_font_shrinks_for_long_names_then_truncates():
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(2.6, 2.6))
    ax.set_aspect("equal")
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    fig.canvas.draw()
    try:
        short, sf = _fit_label(ax, fig, 0, 0, "Hi\nP=0.3", False)
        mid = "the elevated train gave the witness a fleeting obstructed view\nP=0.60"
        midtxt, mf = _fit_label(ax, fig, 0, 0, mid, False)
        huge, hf = _fit_label(ax, fig, 0, 0, ("blah " * 300) + "\nP=0.5", False)
    finally:
        plt.close(fig)

    assert sf == FONT                                 # a short name uses the full font
    assert MIN_FONT <= mf < sf                        # a long one shrinks to fit
    assert midtxt.endswith("P=0.60")                  # the belief line is kept
    # a name too long to fit even at the floor font is truncated with an ellipsis
    assert hf == MIN_FONT and "…" in huge and huge.endswith("P=0.5")


def _build(seed, **kw):
    p = StructuralParams(**kw)
    g = ArgumentGenerator(random.Random(seed), p)
    for _ in range(p.n_support):
        g.add_support_branch()
    for _ in range(p.n_attack):
        g.add_attack_branch()
    return g.build()


def _bn_edges(bn):
    """The edge list the renderer builds from a compiled network."""
    return [{"u": inp, "v": n}
            for n in bn.nodes for inp in bn.compiled_cpd(n).inputs]


def _a_shared_graph(seed_range=200):
    """A genuinely loopy graph with a deeply shared sub-argument."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(seed_range):
            arg = _build(s, n_support=3, n_attack=0, min_depth=3, max_depth=3,
                         max_fanin=2, fanin_prob=0.7, share_prob=0.9,
                         undercut_prob=0.0)
            if circuit_rank(arg.bn) >= 1:
                return arg
    raise AssertionError("no loopy shared graph found")


def test_layout_never_superimposes_two_nodes_on_a_shared_graph():
    # Regression for the de-collision pass: before it, the mean-of-inputs rule
    # collapsed distinct nodes that share a parent onto the same coordinate (they
    # drew on top of each other). Every node must now get a distinct position.
    arg = _a_shared_graph()
    nodes = list(arg.bn.nodes)
    pos = _positions(nodes, _bn_edges(arg.bn))
    coords = [(round(pos[n][0], 6), round(pos[n][1], 6)) for n in nodes]
    assert len(set(coords)) == len(coords)


def test_layout_keeps_a_layer_separated_by_at_least_a_node_width():
    arg = _a_shared_graph()
    nodes = list(arg.bn.nodes)
    edges = _bn_edges(arg.bn)
    pos = _positions(nodes, edges)
    layer = _layers(nodes, edges)
    by_layer: dict = {}
    for n in nodes:
        by_layer.setdefault(layer[n], []).append(n)
    for ns in by_layer.values():
        xs = sorted(pos[n][0] for n in ns)
        for a, b in zip(xs, xs[1:]):
            # adjacent nodes in a layer are at least X_SPACING apart, which exceeds
            # the node diameter (2 * R_NODE), so circles never overlap.
            assert b - a >= X_SPACING - 1e-9
            assert b - a > 2 * R_NODE


def test_layout_is_unchanged_on_a_plain_tree():
    # the de-collision pass must be a no-op when nothing overlaps: a no-share graph
    # is a tree and its layers are already separated.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arg = _build(1, n_support=2, n_attack=1, min_depth=2, max_depth=3,
                     max_fanin=2, share_prob=0.0)
    nodes = list(arg.bn.nodes)
    pos = _positions(nodes, _bn_edges(arg.bn))
    coords = [(round(pos[n][0], 6), round(pos[n][1], 6)) for n in nodes]
    assert len(set(coords)) == len(coords)


def test_route_rad_is_zero_with_no_obstacle_and_bows_around_one():
    # a clear edge is left straight (the common case — trees are untouched)...
    assert _route_rad((0.0, 0.0), (4.0, 0.0), [((2.0, 3.0), R_NODE)]) == 0.0
    # ...but an edge whose straight line passes through a node is bowed away from it.
    rad = _route_rad((0.0, 0.0), (4.0, 0.0), [((2.0, 0.3), R_NODE)])
    assert rad != 0.0
    # the node sits above the chord (left of it), so the curve bows the other way.
    assert rad > 0.0


def test_route_rad_actually_clears_the_obstacle():
    import math

    start, end = (0.0, 0.0), (4.0, 0.0)
    q = (2.0, 0.2)
    rad = _route_rad(start, end, [(q, R_NODE)])
    # sample the resulting arc3 curve and check it clears the node centre.
    mx, my = 2.0, 0.0
    dx, dy = 4.0, 0.0
    cx, cy = mx + rad * dy, my - rad * dx           # matplotlib arc3 control point
    closest = min(
        math.hypot(q[0] - ((1 - t) ** 2 * start[0] + 2 * (1 - t) * t * cx + t ** 2 * end[0]),
                   q[1] - ((1 - t) ** 2 * start[1] + 2 * (1 - t) * t * cy + t ** 2 * end[1]))
        for t in [i / 40 for i in range(41)]
    )
    assert closest > R_NODE


def test_route_rad_switches_sides_when_the_preferred_one_is_blocked():
    # an edge whose straight line clips a node bows away from it; but if a *second*
    # node blocks that natural side, a one-sided search would drive the curve through
    # it. The router must try both sides and land on the one that actually clears.
    start, end = (0.0, 0.0), (4.0, 0.0)
    on_chord = (2.0, 0.0)        # forces a bow; with cross==0 the preferred side is +
    below = (2.0, -1.0)          # ...but the + side (which bows downward) is blocked
    obstacles = [(on_chord, R_NODE), (below, R_NODE)]
    rad = _route_rad(start, end, obstacles)
    assert rad < 0.0             # overrode the preferred side to escape the blocker
    clr = _curve_clearance(start, _ctrl_for_rad(start, end, rad), end, obstacles)
    assert clr > 1.0             # and the resulting curve clears every node


def test_route_rad_best_effort_returns_the_clearance_maximiser():
    # boxed in on both sides, the router must return the roomiest curve it can find,
    # never one it knows cuts through a node. Its choice matches a brute-force sweep.
    from probability_flow.visualization.image import _CURVE_TRIES

    start, end = (0.0, 0.0), (4.0, 0.0)
    obstacles = [((2.0, 0.6), R_NODE), ((2.0, -0.6), R_NODE)]
    rad = _route_rad(start, end, obstacles)
    chosen = _curve_clearance(start, _ctrl_for_rad(start, end, rad), end, obstacles)
    best = max(_curve_clearance(start, _ctrl_for_rad(start, end, r), end, obstacles)
               for r in [0.0] + [m * s for m in _CURVE_TRIES for s in (1.0, -1.0)])
    assert chosen >= best - 1e-9      # no candidate curve has more room than the pick
    assert chosen > 1.0               # and it does not penetrate a node


def test_marginals_is_polytree_aware_and_fast():
    # the renderer's node labels must not brute-force 2**n per node on a big graph.
    # On a polytree they come from one exact LoopySolver pass; on a small loop from
    # ExactSolver. Both must be correct.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree = _build(3, n_support=3, n_attack=2, min_depth=3, max_depth=4,
                      max_fanin=3, fanin_prob=0.8, share_prob=0.0)
    assert is_polytree(tree.bn) and len(tree.bn.nodes) >= 20    # too big for brute force
    m = marginals(tree.bn)
    ref = LoopySolver(tree.bn).marginals({})
    for n in tree.bn.nodes:
        assert abs(m[n] - ref[n][1]) < 1e-12

    # A genuinely loopy graph small enough (<=13 nodes) for the ExactSolver cross
    # check. Within-branch reconvergence (the only kind the corrected generator
    # produces) needs depth >= 3 inside one branch for two paths to rejoin, so a
    # single deep (max_depth=4) supporting branch with fan-in and high share_prob
    # loops densely while staying small: seed 0 already yields an 11-node loop, and
    # ~40/42 of the <=13-node graphs in this sweep are loopy.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loopy = next(a for s in range(60)
                     for a in [_build(s, n_support=1, n_attack=0, min_depth=4,
                                      max_depth=4, max_fanin=2, fanin_prob=0.8,
                                      share_prob=0.9, undercut_prob=0.0)]
                     if circuit_rank(a.bn) >= 1 and len(a.bn.nodes) <= 13)
    ml = marginals(loopy.bn)
    # loopy beliefs are the package's standard LoopySolver answer (one BP
    # propagation for all nodes; the old per-node ExactSolver loop was 2**n
    # each and hung on large loopy graphs) — and stay close to exact here
    lp = LoopySolver(loopy.bn)
    ex = ExactSolver(loopy.bn)
    for n in loopy.bn.nodes:
        assert abs(ml[n] - lp.prob(n, 1)) < 1e-9
        assert abs(ml[n] - ex.prob(n, 1)) < 0.05    # BP approximation quality


def test_renders_shared_and_undercut_graphs_without_error(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arg = _build(5, n_support=2, n_attack=1, max_depth=3, max_fanin=2,
                     share_prob=0.8, undercut_prob=0.4)
        arg_png = tmp_path / "arg.png"
        bn_png = tmp_path / "bn.png"
        arg.render(path=str(arg_png))
        arg.bn.render(path=str(bn_png))
    assert arg_png.exists() and arg_png.stat().st_size > 0
    assert bn_png.exists() and bn_png.stat().st_size > 0


def test_marginals_degrades_to_priors_on_a_pending_network():
    from probability_flow.aspic import Conclusion, Premise

    c = Conclusion("Guilty")
    m = Premise("Motive", prior=0.3)
    a = Premise("Alibi", prior=0.7)
    c.support(m, lr=5.0)
    c.rebut(a)                       # pending: strength unknown
    bn = c.compile()
    assert not bn.is_complete

    m_vals = marginals(bn)
    # premises show their prior; the conclusion's posterior is omitted (uncomputable).
    assert m_vals[m] == 0.3 and m_vals[a] == 0.7
    assert c not in m_vals


def test_partial_argument_and_network_render_without_error(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    from probability_flow.aspic import Conclusion, Premise

    c = Conclusion("Guilty")
    c.support(Premise("Motive", prior=0.3), lr=5.0)
    c.support(Premise("Witness"))    # pending
    c.rebut(Premise("Alibi", prior=0.7))   # pending
    arg_png = tmp_path / "partial_arg.png"
    bn_png = tmp_path / "partial_bn.png"
    c.render(path=str(arg_png), legend=True)
    c.compile().render(path=str(bn_png), legend=True)
    assert arg_png.stat().st_size > 0 and bn_png.stat().st_size > 0


# --- radial layout (root at centre, d-separated branches fan outward) ----------

def _radial_graph():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _build(4, n_support=2, n_attack=1, min_depth=2, max_depth=3,
                      max_fanin=2, fanin_prob=0.6, share_prob=0.0)


def test_radial_centres_the_root_and_rings_by_depth():
    import math

    arg = _radial_graph()
    bn = arg.bn
    pos = radial_positions(bn, ring=2.9)
    root = _sink(bn)
    assert root is arg.target
    # the root sits at the origin...
    assert math.hypot(*pos[root]) < 1e-9
    # ...and every other node sits exactly on the ring at its depth (the declutter
    # only moves nodes around their ring, never off it), so depth == radius / ring.
    layer = _layers(list(bn.nodes), [{"u": i, "v": n}
                                     for n in bn.nodes
                                     for i in bn.compiled_cpd(n).inputs])
    for n in bn.nodes:
        if n is root:
            continue
        assert abs(math.hypot(*pos[n]) - layer[n] * 2.9) < 1e-6
        assert layer[n] >= 1                          # nothing else collapses onto the root


def test_radial_is_deterministic():
    arg = _radial_graph()
    a = radial_positions(arg.bn)
    b = radial_positions(arg.bn)
    assert a == b


def test_ring_separation_breaks_coincident_angles():
    # the bug: a degenerate angle assignment stacked distinct nodes at one point.
    from probability_flow.visualization.layout import _separate_ring

    out = _separate_ring([0.0, 0.0, 0.0, 0.0], [0, 1, 2, 3], g=0.5)
    s = sorted(a % (2 * math.pi) for a in out)
    gaps = [(s[(i + 1) % 4] - s[i]) % (2 * math.pi) for i in range(4)]
    assert min(gaps) >= 0.5 - 1e-6


def test_radial_positions_never_coincide():
    # no two nodes may share a spot, even on a shared / looping graph.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arg = _build(2, n_support=3, n_attack=2, max_depth=3, max_fanin=2,
                     fanin_prob=0.6, share_prob=0.7)
    pos = list(radial_positions(arg.bn).values())
    for i in range(len(pos)):
        for j in range(i + 1, len(pos)):
            assert math.hypot(pos[i][0] - pos[j][0], pos[i][1] - pos[j][1]) > R_NODE


def test_radial_spreads_branches_around_the_circle():
    # several independent branches must fan around the whole circle rather than
    # bunch into one arc (which shoves the root off-centre).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arg = _build(2, n_support=4, n_attack=2, max_depth=2, share_prob=0.0)
    pos = radial_positions(arg.bn)
    root = _sink(arg.bn)
    angs = sorted(math.atan2(pos[n][1], pos[n][0]) % (2 * math.pi)
                  for n in arg.bn.nodes if n is not root)
    gaps = [(angs[(i + 1) % len(angs)] - angs[i]) % (2 * math.pi)
            for i in range(len(angs))]
    assert max(gaps) < math.radians(170)              # no big empty wedge


def test_radial_uneven_branches_keep_the_root_central():
    # one big branch plus two small ones must not pile to one side: the node
    # cloud's centroid stays near the pinned root (it was ~3.2 rings off before the
    # proportional-slot + spread-preserving fixes).
    import numpy as np

    from probability_flow.aspic import Conclusion, Premise
    r = Conclusion("root")
    big = Conclusion("big")
    r.rebut(big, lr=0.5)
    for j in range(5):
        big.support(Premise(f"b{j}", prior=0.5), lr=2.0)
    for nm in ("s1", "s2"):
        c = Conclusion(nm)
        r.support(c, lr=2.0)
        c.support(Premise(nm + "p", prior=0.5), lr=2.0)
    bn = r.compile()
    pos = radial_positions(bn, r)
    pts = [pos[n] for n in bn.nodes if n is not r]
    cx, cy = np.mean([p[0] for p in pts]), np.mean([p[1] for p in pts])
    assert math.hypot(cx, cy) < 2.0                   # ring spacing is 2.9


def test_relax_does_not_collapse_the_root_children_to_one_side():
    # the equilibrium springs used to pull connected branches together, dragging the
    # root's direct children into one hemisphere (the root ended up at the edge of
    # its own cloud). The relax must now only even out spacing, never worsen balance.
    import numpy as np

    from probability_flow.aspic import Conclusion, Premise
    r = Conclusion("root")
    for b in range(4):                                # four branches of differing depth
        c = Conclusion(f"c{b}")
        r.support(c, lr=2.0) if b % 2 == 0 else r.rebut(c, lr=0.5)
        prev = c
        for d in range(b):                            # branch b is b levels deep
            nxt = Conclusion(f"c{b}_{d}")
            prev.support(nxt, lr=2.0)
            prev = nxt
        prev.support(Premise(f"p{b}", prior=0.5), lr=2.0)
    bn = r.compile()

    def offset(pos):
        pts = [pos[n] for n in bn.nodes if n is not r]
        return math.hypot(np.mean([p[0] for p in pts]), np.mean([p[1] for p in pts]))
    relaxed = offset(radial_positions(bn, r, relax=True, uncross=False))
    raw = offset(radial_positions(bn, r, relax=False, uncross=False))
    assert relaxed <= raw + 0.3        # relax evens spacing, must not collapse balance


def test_separate_ring_preserves_wide_gaps():
    # closing an overlap must not drag well-separated nodes inward (the old snap
    # collapsed the whole ring to a minimal arc, the root cause of the lopsidedness).
    from probability_flow.visualization.layout import _separate_ring
    g = math.radians(20)
    angles = [0.0, 0.05, math.radians(150), math.radians(250)]
    out = _separate_ring(angles, [0, 1, 2, 3], g)
    twopi = 2 * math.pi

    def near(a, b):
        return abs((a - b + math.pi) % twopi - math.pi)
    assert near(out[2], angles[2]) < math.radians(8)  # far nodes keep their angle
    assert near(out[3], angles[3]) < math.radians(8)
    a = sorted(o % twopi for o in out)
    gaps = [(a[(i + 1) % 4] - a[i]) % twopi for i in range(4)]
    assert min(gaps) >= g - 1e-6                       # but the overlap is opened


def test_layout_is_deterministic_across_processes():
    # the layout iterated d-separation groups / parents in set order, which Python
    # randomises per process — the same network could lay out differently run to run.
    # Run it under several PYTHONHASHSEEDs and require an identical fingerprint.
    script = (
        "import warnings; warnings.simplefilter('ignore');"
        "from probability_flow.aspic import Conclusion, Premise;"
        "from probability_flow.visualization.layout import radial_positions;"
        "import math;"
        "r=Conclusion('R'); a=Conclusion('A'); b=Conclusion('B');"
        "r.rebut(a, lr=0.5); r.support(b, lr=2.0);"
        "sh=Premise('S', prior=0.5); a.support(sh, lr=2.0); b.support(sh, lr=2.0);"
        "[a.support(Premise('p%d'%i, prior=0.5), lr=2.0) for i in range(3)];"
        "p=radial_positions(r.compile(), r);"
        "print(round(sum(math.hypot(*v) for v in p.values()), 6),"
        "      round(sum(v[0]*7+v[1]*3 for v in p.values()), 6))"
    )
    env = {**os.environ, "PYTHONPATH": os.getcwd()}
    outs = set()
    for seed in ("0", "1", "2", "3"):
        r = subprocess.run([sys.executable, "-c", script], capture_output=True,
                           text=True, env={**env, "PYTHONHASHSEED": seed})
        outs.add(r.stdout.strip())
    assert len(outs) == 1, outs


def test_uncross_skips_polytrees_and_never_adds_crossings():
    from probability_flow.aspic import Conclusion, Premise
    from probability_flow.visualization.layout import _count_crossings, radial_positions

    # a polytree has no loop nodes, so the uncross pass must leave it byte-identical
    tree = Conclusion("T")
    for i in range(4):
        tree.support(Premise(f"p{i}", prior=0.5), lr=2.0)
    assert radial_positions(tree.compile(), tree, uncross=True) == \
           radial_positions(tree.compile(), tree, uncross=False)

    # a shared-premise graph (a loop): uncrossing must not increase crossings
    r = Conclusion("R")
    a = Conclusion("A")
    b = Conclusion("B")
    r.rebut(a, lr=0.5)
    r.support(b, lr=2.0)
    sh = Premise("S", prior=0.5)
    a.support(sh, lr=2.0)
    b.support(sh, lr=2.0)
    for i in range(3):
        a.support(Premise(f"q{i}", prior=0.5), lr=2.0)
    b.support(Premise("v", prior=0.5), lr=2.0)
    bn = r.compile()
    edges = [(i, n) for n in bn.nodes for i in bn.compiled_cpd(n).inputs]
    plain = radial_positions(bn, r, uncross=False)
    fixed = radial_positions(bn, r, uncross=True)
    assert _count_crossings(edges, fixed) <= _count_crossings(edges, plain)


def test_radial_frames_warm_starts_and_lands_on_the_static_layout():
    from probability_flow.aspic import Conclusion, Premise
    from probability_flow.visualization.layout import radial_frames

    c = Conclusion("Guilty")
    m = Premise("Motive", prior=0.3)
    w = Premise("Witness", prior=0.7)
    c.support(m, lr=4.0)
    c.support(w, lr=3.0)
    before = radial_positions(c.compile(), c)

    a = Premise("Alibi", prior=0.6)
    c.rebut(a, lr=0.3)
    frames = radial_frames(c.compile(), c, init=before)

    assert len(frames) >= 2
    nodes = set(c.compile().nodes)
    assert all(set(f) == nodes for f in frames)             # every node in every frame
    # the root stays pinned at the centre throughout
    assert all(math.hypot(*f[c]) < 1e-9 for f in frames)
    # an existing node only nudges: its first-frame spot is near where it was
    assert math.hypot(frames[0][m][0] - before[m][0],
                      frames[0][m][1] - before[m][1]) < 1.0
    # the animation lands exactly on the canonical static layout
    assert frames[-1] == radial_positions(c.compile(), c, init=before)


def test_animate_build_writes_a_gif(tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("PIL")
    import matplotlib
    matplotlib.use("Agg")
    from probability_flow.aspic import Conclusion, Premise
    from probability_flow.visualization.animate import animate_build

    c = Conclusion("Guilty")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")            # step 0 is a bare conclusion
        states = [(c.compile(), c)]
        for nm, lr in [("Motive", 4.0), ("Witness", 3.0)]:
            c.support(Premise(nm, prior=0.4), lr=lr)
            states.append((c.compile(), c))

    out = tmp_path / "build.gif"
    animate_build(states, str(out), iters=40, record_every=8)
    from PIL import Image
    assert out.stat().st_size > 0 and Image.open(str(out)).n_frames >= 3


def test_outward_rad_bows_a_cross_centre_edge():
    from probability_flow.visualization.image import _outward_rad

    a = (5 * math.cos(math.radians(60)), 5 * math.sin(math.radians(60)))
    b = (5 * math.cos(math.radians(-60)), 5 * math.sin(math.radians(-60)))
    assert _outward_rad(a, b, (0.0, 0.0)) != 0.0      # chord cuts the middle -> bow
    assert _outward_rad((2.0, 0.0), (5.0, 0.0), (0.0, 0.0)) == 0.0  # radial -> straight


def test_radial_renders_both_views(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arg = _build(3, n_support=4, n_attack=1, min_depth=2, max_depth=2,
                     max_fanin=2, fanin_prob=0.5, share_prob=0.3)
        bn_png = tmp_path / "radial_bn.png"
        arg_png = tmp_path / "radial_arg.png"
        arg.bn.render(layout="radial", path=str(bn_png))
        arg.render(layout="radial", path=str(arg_png))
    assert bn_png.exists() and bn_png.stat().st_size > 0
    assert arg_png.exists() and arg_png.stat().st_size > 0


def test_undercut_arrow_lands_on_the_bowed_edges_arc_midpoint():
    """A node sitting on the straight line between two nodes bows their edge;
    the undercut arrow must then meet the ARC's midpoint, not the chord's."""
    from probability_flow.visualization.image import (
        R_NODE,
        _bezier_point,
        _ctrl_for_rad,
        _edge_geometries,
    )
    a, b, blocker, uc = object(), object(), object(), object()
    nodes = [a, b, blocker, uc]
    edges = [{"u": uc, "v": b, "attacks": (a, b)},          # listed BEFORE its target edge
             {"u": a, "v": b}]

    def geometry(pos):
        items = _edge_geometries(nodes, edges, pos, lambda n: "o")
        edge = next(it for it in items if "attacks" not in it[0])
        attack = next(it for it in items if "attacks" in it[0])
        return edge, attack

    pos = {a: (0.0, 0.0), b: (6.0, 0.0), blocker: (3.0, 0.0), uc: (3.0, -3.0)}
    (_e, s0, e0, rad), (_u, _us, u_end, u_rad) = geometry(pos)
    assert rad != 0.0                                      # the edge was bowed
    arc_mid = _bezier_point(s0, _ctrl_for_rad(s0, e0, rad), e0, 0.5)
    assert u_rad == 0.0
    assert abs(u_end[0] - arc_mid[0]) < 1e-9 and abs(u_end[1] - arc_mid[1]) < 1e-9
    assert abs(u_end[1]) > R_NODE                          # well off the chord midpoint
    # a straight edge: the midpoint of the drawn segment (border to border)
    pos2 = {a: (0.0, 0.0), b: (6.0, 0.0), blocker: (3.0, 4.0), uc: (3.0, -3.0)}
    (_e, s1, e1, rad1), (_u, _us, u_end2, _r) = geometry(pos2)
    assert rad1 == 0.0
    mid = ((s1[0] + e1[0]) / 2, (s1[1] + e1[1]) / 2)
    assert abs(u_end2[0] - mid[0]) < 1e-9 and abs(u_end2[1] - mid[1]) < 1e-9
