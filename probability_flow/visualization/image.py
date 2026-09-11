"""matplotlib rendering: the layered (DAG) layout and the network renderer.
matplotlib is imported lazily inside the drawing functions, so importing this
module (or `probability_flow`) never pulls it in.

Two layouts: the default `radial` (root at the centre, evidence radiating outward,
see `layout.py`) and the `layered` one here (`_positions`: root at the bottom, the
graph growing upward; a node's x is the mean of its inputs' x, so its inputs sit
centred over it). The root is the network's target, which need not be its sink:
a target with effects (claims it feeds) keeps its place, and the effect side is
laid out beyond it — below it in the layered layout, in an arc at the bottom of
the radial one (`_depths`). Nodes are drawn as data-coordinate patches (circle, or box for a
leaf premise), so their size relative to the spacing is fixed and arrowheads land
exactly on the border.

A node label is fit to the node by shrinking its font down to `MIN_FONT` (see
`_fit_label`); only a name too long to fit even then is truncated with an ellipsis.
Names still read best kept short — the full claim text belongs in `desc`, not the
name.
"""
from __future__ import annotations

import math
import textwrap
from collections import defaultdict
from typing import TYPE_CHECKING, Callable, Mapping, Optional, Sequence

from .style import edge_label, edge_lr, fmt, node_style

if TYPE_CHECKING:
    from ..core.node import Node

# geometry, in data units (the axes use equal aspect)
R_NODE = 0.80            # node radius / box half-extent
X_SPACING = 2.2          # horizontal gap between adjacent leaves
Y_SPACING = 2.6          # vertical gap between layers
IN_PER_UNIT = 0.62       # figure inches per data unit
FONT = 6.5               # preferred label point size; shrinks (to MIN_FONT) to fit
MIN_FONT = 3.6           # smallest label font before a name is truncated instead
DPI = 200                # saved-image resolution
_NEUTRAL_EDGE = "#9aa0a6"
_OBSERVED_EDGE = "#c77d00"   # border for an observed (evidence) node
_CORRELATION = "#2a9d8f"     # teal, undirected dashed: a CorrelatedEvidenceCPD coupling
_SERIF = {"font.family": "serif",
          "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
          "mathtext.fontset": "dejavuserif"}


def _require_matplotlib():
    """The renderers are an optional extra; fail with an actionable message rather
    than a bare ModuleNotFoundError when matplotlib is not installed."""
    try:
        import matplotlib  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "the rendering layer needs matplotlib, an optional dependency. Install it with: "
            "pip install 'probability-flow[viz]'"
        ) from exc


def marginals(bn, evidence=None) -> dict:
    """`P(node = 1 | evidence)` for every node, for the node labels. Polytree-aware,
    like the `Argument` handle: one exact `LoopySolver` propagation on a polytree
    (linear, every node in a single pass), the brute-force `ExactSolver` only on a
    loop (small graphs — it re-enumerates `2**n` per node, so it is what made
    rendering a large graph hang). With `evidence=None` these are the
    prior-propagated marginals.

    A *pending* network (some edge weight unassigned) cannot be propagated, so this
    returns only what is known without inference — each input-less node's prior —
    and omits every posterior that would need a complete model. The renderer then
    labels those nodes with their name alone."""
    if not bn.is_complete:
        return {n: float(n.prior) for n in bn.nodes if not bn.compiled_cpd(n).inputs}

    from ..core import LoopySolver

    # one BP propagation answers every node; on loopy graphs the beliefs are
    # the package's standard approximate answer (the old per-node ExactSolver
    # loop was 2**n each and made rendering large loopy graphs hang)
    m = LoopySolver(bn).marginals(evidence)
    return {n: float(m[n][1]) for n in bn.nodes}


def _layers(nodes: Sequence, edges: Sequence[dict]) -> dict:
    """Longest path from the sink upward: a sink 0 (bottom), its inputs 1, ...
    The layering of a sink-rooted network, and of the cause side of any network
    (`_depths` runs it on the target's ancestry alone, so a target with effects
    is still layer 0 of its cause side)."""
    succ: dict = {n: [] for n in nodes}
    for e in edges:
        succ[e["u"]].append(e["v"])
    layer: dict = {}

    def depth(n):
        if n not in layer:
            ss = succ.get(n, [])
            layer[n] = 0 if not ss else 1 + max(depth(s) for s in ss)
        return layer[n]

    for n in nodes:
        depth(n)
    return layer


def _depths(nodes: Sequence, edges: Sequence[dict], target) -> tuple:
    """Layering around `target` for a network whose target need not be the sink.

    Returns `(depth, effect, outward)`:

    - `depth[n]` — the ring / layer distance from `target` (0), or `None` for a
      node in a separate component. On the CAUSE side (the target and its
      ancestors) it is the longest path INTO the target, as `_layers` gives for
      a sink-rooted network — identical to it when the target is the sink. On
      the EFFECT side (everything else joined to the target: its effects, their
      descendants, and the co-causes of those) it is the longest path AWAY from
      the target: every effect-side edge is oriented toward its endpoint farther
      from the target (by undirected distance; equal distance keeps the edge's
      own direction) and the depth is the longest such path. So an effect sits
      one ring beyond its nearest cause, a co-cause one ring beyond the outermost
      effect it feeds, and a co-cause's own subtree continues outward — the
      mirror of the cause rule.
    - `effect` — the set of effect-side nodes.
    - `outward[n]` — n's neighbours one ring farther out: its inputs on the cause
      side, its farther neighbours on the effect side. The tidy placements use
      it to centre a node over the nodes beyond it."""
    succ: dict = {n: [] for n in nodes}
    pred: dict = {n: [] for n in nodes}
    for e in edges:
        succ[e["u"]].append(e["v"])
        pred[e["v"]].append(e["u"])

    cause = {target}
    stack = [target]
    while stack:
        for p in pred[stack.pop()]:
            if p not in cause:
                cause.add(p)
                stack.append(p)
    cause_nodes = [n for n in nodes if n in cause]
    depth: dict = dict(_layers(cause_nodes, [e for e in edges
                                             if e["u"] in cause and e["v"] in cause]))
    outward: dict = {n: [p for p in pred[n] if p in cause] for n in cause_nodes}

    # effect side: undirected distance from the target over the nodes that are
    # not on the cause side
    dist: dict = {target: 0}
    frontier = [target]
    while frontier:
        nxt = []
        for n in frontier:
            for m in succ[n] + pred[n]:
                if m not in cause and m not in dist:
                    dist[m] = dist[n] + 1
                    nxt.append(m)
        frontier = nxt
    effect = set(dist) - {target}
    inward: dict = {n: [] for n in effect}
    for n in effect:
        outward[n] = []
    for e in edges:
        u, v = e["u"], e["v"]
        if u not in effect and v not in effect:
            continue
        du, dv = dist.get(u, 0), dist.get(v, 0)     # a cause-side end counts as 0
        near, far = (u, v) if du <= dv else (v, u)
        inward[far].append(near)
        if near in effect:            # a cause-side node's outward stays its inputs
            outward[near].append(far)

    def eff_depth(n):
        if depth.get(n) is None:
            depth[n] = 1 + max((eff_depth(m) if m in effect else 0)
                               for m in inward[n])
        return depth[n]

    for n in nodes:
        if n in effect:
            eff_depth(n)

    # Attached effects: nodes joined to the cause side elsewhere than at the
    # target — the effects of an undercutter head (and their co-causes). They
    # hang off their cause-side anchor: rings continue outward from the
    # anchor's own ring, and the anchor lists them as outward neighbours so
    # the tidy placement keeps them in the anchor's sector.
    rest = {n for n in nodes if n not in cause and n not in effect}
    if rest:
        adist: dict = {}
        anchor_depth: dict = {}
        frontier = []
        for n in rest:
            for m in succ[n] + pred[n]:
                if m in cause and m is not target:
                    adist[n] = 1
                    anchor_depth[n] = depth[m]
                    frontier.append(n)
                    outward[m].append(n)
                    break
        while frontier:
            nxt = []
            for n in frontier:
                for m in succ[n] + pred[n]:
                    if m in rest and m not in adist:
                        adist[m] = adist[n] + 1
                        anchor_depth[m] = anchor_depth[n]
                        nxt.append(m)
            frontier = nxt
        attached = set(adist)
        a_in: dict = {n: [] for n in attached}
        for n in attached:
            outward[n] = []
        for e in edges:
            u, v = e["u"], e["v"]
            if u not in attached and v not in attached:
                continue
            du, dv = adist.get(u, 0), adist.get(v, 0)
            near, far = (u, v) if du <= dv else (v, u)
            if far in attached:
                a_in[far].append(near)
                if near in attached:
                    outward[near].append(far)

        def att_depth(n):
            if depth.get(n) is None:
                depth[n] = 1 + max((att_depth(m) if m in attached
                                    else (depth[m] or 0)) for m in a_in[n])
            return depth[n]

        for n in attached:
            att_depth(n)
        effect |= attached

    for n in nodes:
        if n not in cause and n not in effect:
            depth[n] = None
            outward[n] = list(pred[n])
    return depth, effect, outward


def _positions(nodes: Sequence, edges: Sequence[dict],
               orientation: str = "vertical", target=None) -> dict:
    """Tidy-tree layout. By default the layer is the y axis (root at the bottom)
    and the tidy coordinate is x; with `orientation="horizontal"` the layer is the
    x axis with the root (sink) on the right and the tidy spread runs up the y.
    With `target`, the layers are taken around it (`_depths`): its causes stack
    above it as before and its effects continue BELOW it (negative layers), each
    effect-side node centred over the nodes nearer the target that it joins."""
    inputs: dict = defaultdict(list)
    succ: dict = defaultdict(list)
    for e in edges:
        inputs[e["v"]].append(e["u"])
        succ[e["u"]].append(e["v"])
    if target is None:
        layer = _layers(nodes, edges)
        effect: set = set()
        inward: dict = {}
    else:
        depth, effect, outward = _depths(nodes, edges, target)
        maxl = max((d for d in depth.values() if d is not None), default=0)
        layer = {n: (-depth[n] if n in effect else
                     (depth[n] if depth[n] is not None else maxl + 1))
                 for n in nodes}
        inward = {n: [] for n in nodes}
        for n, outs in outward.items():
            for m in outs:
                inward[m].append(n)

    x: dict = {}
    counter = [0]

    def assign(n):
        if n in x:
            return x[n]
        ins = [i for i in inputs.get(n, []) if i not in effect]
        if not ins:
            x[n] = counter[0] * X_SPACING
            counter[0] += 1
        else:
            x[n] = sum(assign(i) for i in ins) / len(ins)
        return x[n]

    roots = ([target] if target is not None else
             sorted((n for n in nodes if not succ.get(n)),
                    key=lambda n: getattr(n, "id", id(n))))
    for root in roots:
        assign(root)
    # the effect side, nearest the target first: each node centred over the
    # already-placed nodes it is joined to on the target's side
    for n in sorted(effect, key=lambda n: (-layer[n], getattr(n, "id", id(n)))):
        near = [x[m] for m in inward.get(n, []) if m in x]
        x[n] = sum(near) / len(near) if near else counter[0] * X_SPACING
        if not near:
            counter[0] += 1
    for n in nodes:                       # any disconnected stragglers
        if n not in x:
            x[n] = counter[0] * X_SPACING
            counter[0] += 1

    # De-collide within each layer. The mean-of-inputs rule places a node centred
    # over its parents, which is tidy for a tree but collapses distinct nodes onto
    # the same coordinate once parents are *shared* (a non-polytree): two siblings
    # that share an input get the same mean and draw on top of each other. Sweep
    # each layer left to right enforcing a minimum gap, then recentre so the tidy
    # shape is preserved. A graph with no overlaps (every tree) is unchanged.
    by_layer: dict = defaultdict(list)
    for n in nodes:
        by_layer[layer[n]].append(n)
    for ns in by_layer.values():
        if len(ns) < 2:
            continue
        ns.sort(key=lambda n: (x[n], getattr(n, "id", id(n))))
        before = sum(x[n] for n in ns) / len(ns)
        for i in range(1, len(ns)):
            if x[ns[i]] - x[ns[i - 1]] < X_SPACING:
                x[ns[i]] = x[ns[i - 1]] + X_SPACING
        shift = before - sum(x[n] for n in ns) / len(ns)
        for n in ns:
            x[n] += shift

    if orientation == "horizontal":       # root (layer 0) on the right, leaves left
        return {n: (-layer[n] * Y_SPACING, x[n]) for n in nodes}
    return {n: (x[n], layer[n] * Y_SPACING) for n in nodes}


def _boundary(center, toward, marker, r=R_NODE):
    """The point on `center`'s border in the direction of `toward`."""
    dx, dy = toward[0] - center[0], toward[1] - center[1]
    dist = math.hypot(dx, dy) or 1.0
    ux, uy = dx / dist, dy / dist
    t = r / max(abs(ux), abs(uy), 1e-9) if marker == "s" else r
    return (center[0] + ux * t, center[1] + uy * t)


def _node_pt_radius(ax, fig, x, y) -> float:
    """`R_NODE`'s on-screen size in points, so label fitting works at whatever scale
    the figure ends up (the auto-sized canvas, or a big user-supplied one)."""
    (x0, _), (x1, _) = ax.transData.transform([(x, y), (x + R_NODE, y)])
    return abs(x1 - x0) * 72.0 / float(fig.dpi)


def _split_label(text: str):
    """Separate a node label into its name and a trailing `P=…` / `prior=…` belief
    line (kept intact, drawn below the name)."""
    lines = text.split("\n")
    if len(lines) >= 2 and "=" in lines[-1]:
        return "\n".join(lines[:-1]), lines[-1]
    return text, ""


def _wrap_to(name: str, cols: int) -> list[str]:
    name = name.replace("->", " → ").replace("/", " / ")
    return textwrap.fill(name, max(4, cols), break_long_words=False).split("\n")


# a serif glyph is ~0.52 of the point size wide; lines sit ~1.2 point sizes apart.
_CHAR_W, _LINE_H = 0.52, 1.2


def _fit_label(ax, fig, x, y, text: str, is_box: bool):
    """Fit a node label inside the node by shrinking the font (down to `MIN_FONT`)
    so a long name stays readable rather than overflowing; only a name too long even
    at `MIN_FONT` is truncated with an ellipsis. Returns `(text, fontsize)`."""
    name, belief = _split_label(text)
    half = _node_pt_radius(ax, fig, x, y) * (0.92 if is_box else 0.74)  # usable radius
    extra = 1 if belief else 0

    f = FONT
    while f >= MIN_FONT - 1e-9:
        cols = max(4, int(2 * half / (_CHAR_W * f)))
        lines = _wrap_to(name, cols)
        widest = max((len(s) for s in lines + ([belief] if belief else [])), default=0)
        if ((len(lines) + extra) * _LINE_H * f <= 2 * half
                and widest * _CHAR_W * f <= 2 * half):
            break
        f -= 0.5
    else:                                   # doesn't fit even at MIN_FONT: truncate
        f = MIN_FONT
        cols = max(4, int(2 * half / (_CHAR_W * f)))
        rows = max(1, int(2 * half / (_LINE_H * f)) - extra)
        lines = _wrap_to(name, cols)
        if len(lines) > rows:
            lines = lines[:rows]
            lines[-1] = lines[-1][:cols - 1].rstrip() + "…"

    return "\n".join(lines + ([belief] if belief else [])), f


_CLEAR_BUFFER = 1.45      # an edge should clear a node's centre by this * R_NODE
# arc3 rad magnitudes to try, smallest first; the larger bows are only reached when
# a tight cluster leaves no gentle curve that clears, so a hard case still gets routed.
_CURVE_TRIES = (0.12, 0.2, 0.3, 0.42, 0.58, 0.75, 0.95)


def _ctrl_for_rad(start, end, rad):
    """The quadratic control point matplotlib's `arc3,rad` uses: the chord midpoint
    displaced by `rad * (dy, -dx)` (its right normal). Computing it ourselves lets
    the collision check below match the curve that actually gets drawn."""
    mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
    dx, dy = end[0] - start[0], end[1] - start[1]
    return (mx + rad * dy, my - rad * dx)


def _bezier_point(start, ctrl, end, t):
    mt = 1.0 - t
    return (mt * mt * start[0] + 2 * mt * t * ctrl[0] + t * t * end[0],
            mt * mt * start[1] + 2 * mt * t * ctrl[1] + t * t * end[1])


def _curve_clearance(start, ctrl, end, obstacles):
    """How close the bowed edge comes to any obstacle node, as a multiple of that
    node's radius: the minimum over obstacles of (nearest-sampled-distance / r).
    `inf` with no obstacles; `< buffer` means the curve grazes/penetrates a node."""
    pts = [_bezier_point(start, ctrl, end, i / 18.0) for i in range(19)]
    best = math.inf
    for q, r in obstacles:
        d = min(math.hypot(q[0] - x, q[1] - y) for x, y in pts) / r
        if d < best:
            best = d
    return best


def _curve_clears(start, ctrl, end, obstacles, buffer):
    return _curve_clearance(start, ctrl, end, obstacles) >= buffer


def _outward_rad(start, end, center):
    """An `arc3` rad that bows a long edge outward, away from `center`, when its
    straight chord would dip through the middle — so a cross-figure edge (a shared
    node reaching a consumer in a far sector of the radial layout) arcs around the
    layout instead of cutting across its centre. `0.0` for a short or near-radial
    edge, which is left straight."""
    cx, cy = center
    dx, dy = end[0] - start[0], end[1] - start[1]
    L2 = dx * dx + dy * dy
    if L2 < 1e-9:
        return 0.0
    rA = math.hypot(start[0] - cx, start[1] - cy)
    rB = math.hypot(end[0] - cx, end[1] - cy)
    inner = min(rA, rB)
    t = min(1.0, max(0.0, ((cx - start[0]) * dx + (cy - start[1]) * dy) / L2))
    closest = math.hypot(start[0] + t * dx - cx, start[1] + t * dy - cy)
    if inner < 1e-6 or closest >= 0.82 * inner:    # does not dip into the middle
        return 0.0
    chord = math.sqrt(L2)
    mx, my = (start[0] + end[0]) / 2 - cx, (start[1] + end[1]) / 2 - cy
    rM = math.hypot(mx, my) or 1e-9
    align = (dy / chord * mx - dx / chord * my) / rM   # (dy,-dx) onto outward dir
    if abs(align) < 0.2:                            # ~radial chord; bowing won't help
        return 0.0
    return max(-0.9, min(0.9, 2.0 * (inner - rM) / (chord * align)))


def _route_rad(start, end, obstacles, *, buffer=_CLEAR_BUFFER, center=None):
    """Pick an `arc3` rad that bows the edge clear of any node its straight line
    would pass through. `0.0` when the straight edge is already clear (the common
    case, so trees and short edges are untouched). Bows away from the side the
    blocking nodes sit on, taking the smallest curvature that clears them. With a
    `center` (the radial layout's hub), a long edge that would cut across the middle
    is instead bowed outward around it, as long as that still clears the nodes."""
    if center is not None:
        out = _outward_rad(start, end, center)
        if out != 0.0 and _curve_clears(start, _ctrl_for_rad(start, end, out), end,
                                         obstacles, buffer * 0.9):
            return out
    if _curve_clears(start, _ctrl_for_rad(start, end, 0.0), end, obstacles, buffer):
        return 0.0                                 # straight line is already clear
    dx, dy = end[0] - start[0], end[1] - start[1]
    L2 = dx * dx + dy * dy or 1.0
    # `(dy, -dx)` is the chord's right normal, so a positive rad bows right; a node
    # on the left (positive cross product) is escaped by bowing right — try that side
    # first, but try *both*, since a one-sided search picks a direction that may clear
    # the first blocker only to drive the edge through a node on that side.
    cross = 0.0
    for q, r in obstacles:
        t = ((q[0] - start[0]) * dx + (q[1] - start[1]) * dy) / L2
        if not (0.02 < t < 0.98):                 # only nodes alongside the shaft
            continue
        px, py = start[0] + t * dx, start[1] + t * dy
        if math.hypot(q[0] - px, q[1] - py) < buffer * r:
            cross += dx * (q[1] - start[1]) - dy * (q[0] - start[0])
    pref = 1.0 if cross >= 0 else -1.0
    # Smallest curvature that clears wins; among equal magnitudes the preferred side
    # is tried first. If nothing fully clears, keep the curve with the most room
    # (max clearance) rather than emitting one that knowingly cuts through a node.
    best_rad, best_clear = 0.0, -math.inf
    for mag in _CURVE_TRIES:
        for sign in (pref, -pref):
            rad = mag * sign
            c = _curve_clearance(start, _ctrl_for_rad(start, end, rad), end, obstacles)
            if c >= buffer * 0.92:
                return rad
            if c > best_clear:
                best_clear, best_rad = c, rad
    return best_rad


def _edge_geometries(nodes, edges, pos, marker_of, center=None):
    """Where every edge is drawn: `(edge, start, end, rad)` per edge, in input
    order. A node-to-node edge runs border to border (with a small gap before
    the head) and is bowed by `_route_rad` around any node its straight line
    would cross. An edge that ATTACKS another edge (`attacks=(a, b)`, an
    undercut) is straight and lands on the MIDPOINT OF THE ARC the attacked
    edge is actually drawn as — a bowed edge's arc, not its chord — so the
    head meets the line whatever its curvature. Two passes: node edges first,
    so the attacked geometry exists whichever order the edges were listed in."""
    geo = {}
    order = []
    for e in edges:
        if "attacks" in e:
            continue
        cu, cv = pos[e["u"]], pos[e["v"]]
        start = _boundary(cu, cv, marker_of(e["u"]))
        end = _boundary(cv, cu, marker_of(e["v"]))
        gdx, gdy = start[0] - end[0], start[1] - end[1]
        gd = math.hypot(gdx, gdy) or 1.0
        end = (end[0] + gdx / gd * 0.06, end[1] + gdy / gd * 0.06)  # small gap
        # bow the (solid) edge around any node it would otherwise cross.
        obstacles = [(pos[n], R_NODE) for n in nodes
                     if n is not e["u"] and n is not e["v"]]
        rad = _route_rad(start, end, obstacles, center=center)
        item = (e, start, end, rad)
        order.append(item)
        if e.get("arrow", True):
            geo.setdefault((e["u"], e["v"]), item)
    out = []
    for e in edges:
        if "attacks" not in e:
            out.append(next(item for item in order if item[0] is e))
            continue
        a, b = e["attacks"]
        hit = geo.get((a, b))
        if hit is not None:                        # the arc's midpoint
            _e, s0, e0, r0 = hit
            end = _bezier_point(s0, _ctrl_for_rad(s0, e0, r0), e0, 0.5)
        else:                                      # attacked edge not drawn here
            end = ((pos[a][0] + pos[b][0]) / 2, (pos[a][1] + pos[b][1]) / 2)
        start = _boundary(pos[e["u"]], end, marker_of(e["u"]))
        out.append((e, start, end, 0.0))
    return out


def _arrow(ax, start, end, *, color, linestyle, lw, rad=0.0, arrow=True):
    """Draw an arrow, optionally bowed by `rad` (matplotlib `arc3` curvature) to
    route around a node. A dashed/dotted edge is split into a dashed shaft and a
    separate SOLID arrowhead, so the head never looks dashed (kept straight). With
    `arrow=False` it is an undirected line (no head) — for symmetric relations
    like a correlation coupling between two inputs."""
    from matplotlib.patches import FancyArrowPatch

    if not arrow:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-", linestyle=linestyle,
                                     mutation_scale=15, shrinkA=0, shrinkB=0, lw=lw,
                                     color=color, connectionstyle=f"arc3,rad={rad}",
                                     zorder=1))
        return
    if linestyle in ("-", "solid", None):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15,
                                     shrinkA=0, shrinkB=0, lw=lw, color=color,
                                     connectionstyle=f"arc3,rad={rad}", zorder=1))
        return
    dx, dy = end[0] - start[0], end[1] - start[1]
    dist = math.hypot(dx, dy) or 1.0
    ux, uy = dx / dist, dy / dist
    head = min(0.34, dist * 0.4)
    back = (end[0] - ux * head, end[1] - uy * head)
    ax.add_patch(FancyArrowPatch(start, back, arrowstyle="-", linestyle=linestyle,
                                 lw=lw, color=color, shrinkA=0, shrinkB=0, zorder=1))
    ax.add_patch(FancyArrowPatch(back, end, arrowstyle="-|>", mutation_scale=15,
                                 lw=lw, color=color, shrinkA=0, shrinkB=0, zorder=1))


def _legend_handle(entry):
    """A legend handle for a `(label, style)` entry, or an invisible spacer for a
    `None` padding cell. style is `{marker, fill}` (node) or `{color, linestyle}`."""
    from matplotlib.lines import Line2D

    if entry is None:
        return Line2D([], [], linestyle="none", marker="", label=" ")
    label, st = entry
    if "marker" in st:
        return Line2D([0], [0], marker=st["marker"], linestyle="none",
                      markerfacecolor=st["fill"], markeredgecolor="#333333",
                      markersize=11, label=label)
    return Line2D([0], [0], color=st["color"], linestyle=st.get("linestyle", "-"),
                  lw=2.4, label=label)


def draw_layered(
    nodes: Sequence,
    edges: Sequence[dict],
    *,
    marker_of: Callable,
    color_of: Callable,
    label_of: Callable,
    font: float = FONT,
    ax=None,
    title: Optional[str] = None,
    path: Optional[str] = None,
    colorbar: Optional[dict] = None,
    legend: Optional[Sequence] = None,
    emphasize: Optional[set] = None,
    positions: Optional[Mapping] = None,
    orientation: str = "vertical",
    center: Optional[tuple] = None,
    target=None,
):
    """Draw a layered DAG. By default the root sits at the bottom and the graph
    grows up; pass `orientation="horizontal"` to lay it out left to right with the
    root (sink) on the right. `target` names the root when it is not the sink
    (its effects are then laid out below it, see `_positions`). `edges` are dicts
    with keys u, v and optional label / color / style / width / label_pos, or
    `attacks=(a, b)` to land the arrow on the midpoint of the a->b edge.
    `positions` overrides the layout for any node it names. `legend` is a
    sequence of `(label, style)` where style is `{marker, fill}` (a node swatch)
    or `{color, linestyle}` (an edge swatch). Returns the matplotlib Axes."""
    _require_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyBboxPatch

    pos = _positions(nodes, edges, orientation, target)
    for n, p in (positions or {}).items():
        if n in pos:
            pos[n] = (float(p[0]), float(p[1]))
    emphasize = emphasize or set()

    with plt.rc_context(_SERIF):
        xs = [p[0] for p in pos.values()]
        ys = [p[1] for p in pos.values()]
        if ax is None:
            w = max(6.0, (max(xs) - min(xs) + 2 * R_NODE + 1.6) * IN_PER_UNIT)
            h = max(4.5, (max(ys) - min(ys) + 2 * R_NODE + 1.6) * IN_PER_UNIT)
            _, ax = plt.subplots(figsize=(w, h))
        fig = ax.figure
        ax.set_aspect("equal")
        pad = R_NODE + 0.28
        ax.set_xlim(min(xs) - pad, max(xs) + pad)
        ax.set_ylim(min(ys) - pad, max(ys) + pad)
        ax.axis("off")
        fig.canvas.draw()                 # finalise the transform so label fitting
        #                                   sees the real on-screen node size

        for e, start, end, rad in _edge_geometries(nodes, edges, pos, marker_of,
                                                    center):
            _arrow(ax, start, end, color=e.get("color", _NEUTRAL_EDGE),
                   linestyle=e.get("style", "-"), lw=e.get("width", 1.7), rad=rad,
                   arrow=e.get("arrow", True))
            if e.get("label"):
                f = e.get("label_pos", 0.5)             # fraction from start to end
                mx, my = _bezier_point(start, _ctrl_for_rad(start, end, rad), end, f)
                ax.text(mx, my, e["label"], fontsize=font - 1, ha="center", va="center",
                        zorder=3, bbox=dict(boxstyle="round,pad=0.12", fc="white",
                                            ec="none", alpha=0.85))

        for n in nodes:
            x, y = pos[n]
            observed = n in emphasize
            ec = _OBSERVED_EDGE if observed else "#333333"
            lw = 2.8 if observed else 1.1
            if marker_of(n) == "s":
                ax.add_patch(FancyBboxPatch(
                    (x - R_NODE, y - R_NODE), 2 * R_NODE, 2 * R_NODE,
                    boxstyle="round,pad=0,rounding_size=0.14", fc=color_of(n),
                    ec=ec, lw=lw, zorder=2))
            else:
                ax.add_patch(Circle((x, y), R_NODE, fc=color_of(n), ec=ec, lw=lw, zorder=2))
            txt, fsz = _fit_label(ax, fig, x, y, label_of(n), marker_of(n) == "s")
            ax.text(x, y, txt, fontsize=fsz, ha="center", va="center", zorder=4)

        if title:
            ax.set_title(title, fontsize=font + 5, pad=3)

        if colorbar is not None:
            cb = fig.colorbar(colorbar["sm"], ax=ax, fraction=0.04, pad=0.08)
            if colorbar.get("ticks"):
                cb.set_ticks(colorbar["ticks"])
                cb.set_ticklabels(colorbar["ticklabels"])
            cb.set_label(colorbar.get("label", ""), fontsize=9)
            cb.ax.tick_params(labelsize=8)
            if colorbar.get("top"):
                cb.ax.set_title(colorbar["top"], fontsize=8.5, pad=5)
            if colorbar.get("bottom"):
                cb.ax.text(0.5, -0.025, colorbar["bottom"], transform=cb.ax.transAxes,
                           ha="center", va="top", fontsize=8.5)
        if legend:
            rows = legend if legend and isinstance(legend[0], list) else [list(legend)]
            ncol = max(len(r) for r in rows)
            # column-major order (matplotlib fills columns), so each list is one row
            order = [(rows[r][c] if c < len(rows[r]) else None)
                     for c in range(ncol) for r in range(len(rows))]
            ax.legend(handles=[_legend_handle(e) for e in order],
                      loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=ncol,
                      fontsize=9, framealpha=0.92, borderpad=0.5, columnspacing=1.4,
                      handletextpad=0.4, labelspacing=0.5)
        if path:
            fig.savefig(path, dpi=DPI, bbox_inches="tight")
    return ax


def _lr_colormap(lrs):
    """Map an edge's log-LR to a colour (reversed coolwarm: red disconfirming,
    blue confirming, gray neutral). Returns `(color_fn, scalar_mappable_or_None)`."""
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize, to_hex

    logs = [math.log(lr) for lr in lrs if lr]
    if not logs:
        return (lambda lr: _NEUTRAL_EDGE), None
    m = max(abs(v) for v in logs) or 1.0
    cmap = plt.get_cmap("coolwarm_r")
    norm = Normalize(vmin=-m, vmax=m)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    return (lambda lr: to_hex(cmap(norm(math.log(lr))))), sm


def _geometric_ticks(m: float):
    """Powers of two within the symmetric log range [-m, m], as (log positions,
    LR labels): ..., 1/4, 1/2, 1, 2, 4, ... A geometric progression, so equal
    spacing on the bar means equal multiplicative steps in the likelihood ratio."""
    ln2 = math.log(2)
    kmax = int(math.floor(m / ln2 + 1e-9))
    if kmax == 0:                                   # range narrower than a factor of 2
        return [-m, 0.0, m], [fmt(math.exp(-m)), "1", fmt(math.exp(m))]
    ks = range(-kmax, kmax + 1)
    pos = [k * ln2 for k in ks]
    labels = ["1" if k == 0 else (f"1/{2 ** -k}" if k < 0 else f"{2 ** k}") for k in ks]
    return pos, labels


def lr_colorbar_spec(lrs):
    """A colorbar spec (`{sm, ticks, ticklabels, label, top, bottom}`) for the
    confirming/disconfirming LR scale, or None if no edge carries a ratio. Shared
    by the BN and argument renderers."""
    _, sm = _lr_colormap(lrs)
    if sm is None:
        return None
    m = max(abs(math.log(lr)) for lr in lrs if lr)
    ticks, ticklabels = _geometric_ticks(m)
    return {"sm": sm, "ticks": ticks, "ticklabels": ticklabels,
            "label": "likelihood ratio", "top": "confirming", "bottom": "disconfirming"}


def _legend_entries(cpds) -> list:
    """Legend rows for the node categories present: premise / conclusion on the
    first row, the rest (strict, noisy-AND, splice) on the second."""
    from ..core.cpd.independent_evidence import IndependentEvidenceCPD
    from ..core.cpd.noisy_and import NoisyAndCPD
    from ..core.cpd.noisy_or import NoisyOrCPD
    from ..core.cpd.tabular import TabularCPD

    cpds = list(cpds)
    basic, extra = [], []
    if any(isinstance(c, IndependentEvidenceCPD) and not c.inputs for c in cpds):
        basic.append(("premise", {"marker": "s", "fill": "#dbe6f6"}))
    if any(isinstance(c, IndependentEvidenceCPD) and c.inputs for c in cpds):
        basic.append(("conclusion", {"marker": "o", "fill": "#ffffff"}))
    if any(isinstance(c, NoisyOrCPD) for c in cpds):
        extra.append(("conclusion (strict)", {"marker": "o", "fill": "#dcefdc"}))
    if any(isinstance(c, NoisyAndCPD) for c in cpds):
        extra.append(("noisy-AND", {"marker": "o", "fill": "#f6dcdc"}))
    if any(isinstance(c, TabularCPD) for c in cpds):
        extra.append(("undercut splice", {"marker": "o", "fill": "#e6ddf3"}))
    from ..core.cpd.correlated_evidence import CorrelatedEvidenceCPD
    if any(isinstance(c, CorrelatedEvidenceCPD) and c.couplings for c in cpds):
        extra.append(("correlation", {"color": _CORRELATION, "linestyle": "--"}))
    return [r for r in (basic, extra) if r]


def render(bn, values: Optional[Mapping["Node", float]] = None, evidence=None,
           positions: Optional[Mapping] = None, colorbar: bool = False,
           legend: bool = False, ax=None, orientation: str = "vertical",
           title: Optional[str] = None, path: Optional[str] = None,
           layout: str = "radial", target=None):
    """Draw a compiled `BayesianNetwork`. `layout="radial"` (default) puts the root
    at the centre with the d-separated evidence branches fanning outward (see
    `layout.py`); `layout="layered"` puts the root at the bottom and grows upward,
    and `orientation="horizontal"` lays that form out left to right. `target`
    names the root; it defaults to the network's sink, which is right for a
    sink-rooted network and wrong for one whose target has effects (there the
    sink is an effect) — the argument-level renderers always pass it.

    A node with no parents shows its `prior`; a node with parents (or any node
    under evidence) shows its posterior `P`. Observed nodes get a bold amber
    border. Pass `values={}` to skip the numbers. Likelihood-ratio edges are
    always coloured by their LR (red disconfirming, blue confirming); set
    `colorbar=True` for the LR scale and `legend=True` for the node-colour key.
    A long node name shrinks its font to fit the node (and truncates only if it
    still will not fit); names read best kept short, with the full text in `desc`."""
    _require_matplotlib()
    if values is None:
        values = marginals(bn, evidence)
    if layout == "radial":
        from .layout import radial_positions
        positions = {**radial_positions(bn, target), **(positions or {})}
    cpd_of = {n: bn.compiled_cpd(n).cpd for n in bn.nodes}

    all_lrs = [edge_lr(cpd_of[n], inp) for n in bn.nodes for inp in cpd_of[n].inputs]
    color_for_lr, _ = _lr_colormap(all_lrs)

    from ..core.cpd.correlated_evidence import CorrelatedEvidenceCPD

    edges = []
    for n in bn.nodes:
        cpd = cpd_of[n]
        for inp in cpd.inputs:
            lr = edge_lr(cpd, inp)
            edges.append({
                "u": inp, "v": n, "label": edge_label(cpd, inp),
                "color": color_for_lr(lr) if lr is not None else _NEUTRAL_EDGE,
                "width": 2.0 if lr is not None else 1.4,
                # an unassigned weight draws dashed: "edge exists, strength TBD",
                # distinct from a deliberate neutral (lr=1) edge.
                "style": "-" if lr is not None else "--",
            })
        # a CorrelatedEvidenceCPD also carries pairwise couplings between its
        # inputs: an undirected dashed teal line, no arrowhead.
        if isinstance(cpd, CorrelatedEvidenceCPD):
            for (a, b), J in cpd.couplings.items():
                edges.append({"u": a, "v": b, "arrow": False, "style": "--",
                              "color": _CORRELATION, "width": 1.3,
                              "label": "" if J is None else f"J={fmt(J)}"})

    def label_of(n):
        if n not in values:
            return n.name
        prefix = "prior" if (not cpd_of[n].inputs and not evidence) else "P"
        return f"{n.name}\n{prefix}={fmt(values[n])}"

    return draw_layered(
        list(bn.nodes), edges,
        marker_of=lambda n: node_style(cpd_of[n])["marker"],
        color_of=lambda n: node_style(cpd_of[n])["fill"],
        label_of=label_of, ax=ax, title=title, path=path,
        colorbar=lr_colorbar_spec(all_lrs) if colorbar else None,
        legend=_legend_entries(cpd_of.values()) if legend else None,
        emphasize=set(evidence or {}), positions=positions,
        orientation=orientation, center=(0.0, 0.0) if layout == "radial" else None,
        target=target,
    )
