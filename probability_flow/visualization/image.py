"""matplotlib rendering: an in-house layered (DAG) layout and the network
renderer. matplotlib is imported lazily inside the drawing functions, so importing
this module (or `probability_flow`) never pulls it in.

Layout: the root (sink) sits at the bottom and the graph grows upward to the
leaves. A node's x is the mean of its inputs' x, so each node's inputs sit
centred over it (a tidy tree, no edges reaching across the figure). Nodes are
drawn as data-coordinate patches (circle, or box for a leaf premise), so their
size relative to the spacing is fixed and arrowheads land exactly on the border.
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
R_NODE = 0.72            # node radius / box half-extent
X_SPACING = 2.1          # horizontal gap between adjacent leaves
Y_SPACING = 2.5          # vertical gap between layers
IN_PER_UNIT = 0.62       # figure inches per data unit
FONT = 6.5               # default label point size (the BN renderer's)
WRAP = 11                # characters before a label line wraps
DPI = 200                # saved-image resolution
_NEUTRAL_EDGE = "#9aa0a6"
_OBSERVED_EDGE = "#c77d00"   # border for an observed (evidence) node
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
    """`P(node = 1 | evidence)` for every node, via the exact solver (small graphs
    only). With `evidence=None` these are the prior-propagated marginals."""
    from ..core import ExactSolver

    solver = ExactSolver(bn)
    return {n: solver.prob(n, 1, evidence=evidence) for n in bn.nodes}


def _layers(nodes: Sequence, edges: Sequence[dict]) -> dict:
    """Longest path from the sink (root) upward: root 0 (bottom), its inputs 1, ..."""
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


def _positions(nodes: Sequence, edges: Sequence[dict],
               orientation: str = "vertical") -> dict:
    """Tidy-tree layout. By default the layer is the y axis (root at the bottom)
    and the tidy coordinate is x; with `orientation="horizontal"` the layer is the
    x axis with the root (sink) on the right and the tidy spread runs up the y."""
    inputs: dict = defaultdict(list)
    succ: dict = defaultdict(list)
    for e in edges:
        inputs[e["v"]].append(e["u"])
        succ[e["u"]].append(e["v"])
    layer = _layers(nodes, edges)

    x: dict = {}
    counter = [0]

    def assign(n):
        if n in x:
            return x[n]
        ins = inputs.get(n, [])
        if not ins:
            x[n] = counter[0] * X_SPACING
            counter[0] += 1
        else:
            x[n] = sum(assign(i) for i in ins) / len(ins)
        return x[n]

    for root in sorted((n for n in nodes if not succ.get(n)),
                       key=lambda n: getattr(n, "id", id(n))):
        assign(root)
    for n in nodes:                       # any disconnected stragglers
        if n not in x:
            x[n] = counter[0] * X_SPACING
            counter[0] += 1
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


def _wrap(text: str) -> str:
    """Wrap a label to the node width. `->` and `/` (common in auto-named helper
    nodes) become break opportunities, and words are never split mid-token."""
    out = []
    for line in text.split("\n"):
        line = line.replace("->", " → ").replace("/", " / ")
        out.append(textwrap.fill(line, WRAP, break_long_words=False))
    return "\n".join(out)


def _arrow(ax, start, end, *, color, linestyle, lw):
    """Draw an arrow. A dashed/dotted edge is split into a dashed shaft and a
    separate SOLID arrowhead, so the head never looks dashed."""
    from matplotlib.patches import FancyArrowPatch

    if linestyle in ("-", "solid", None):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15,
                                     shrinkA=0, shrinkB=0, lw=lw, color=color, zorder=1))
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
):
    """Draw a layered DAG. By default the root sits at the bottom and the graph
    grows up; pass `orientation="horizontal"` to lay it out left to right with the
    root (sink) on the right. `edges` are dicts with keys u, v and optional
    label / color / style / width / label_pos, or `attacks=(a, b)` to land the
    arrow on the midpoint of the a->b edge. `positions` overrides the layout for any
    node it names. `legend` is a sequence of `(label, style)` where style is
    `{marker, fill}` (a node swatch) or `{color, linestyle}` (an edge swatch).
    Returns the matplotlib Axes."""
    _require_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyBboxPatch

    pos = _positions(nodes, edges, orientation)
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

        for e in edges:
            cu = pos[e["u"]]
            if "attacks" in e:                         # arrow lands on another edge
                a, b = e["attacks"]
                end = ((pos[a][0] + pos[b][0]) / 2, (pos[a][1] + pos[b][1]) / 2)
                start = _boundary(cu, end, marker_of(e["u"]))
            else:                                       # arrow lands on node v
                cv = pos[e["v"]]
                start = _boundary(cu, cv, marker_of(e["u"]))
                end = _boundary(cv, cu, marker_of(e["v"]))
                gdx, gdy = start[0] - end[0], start[1] - end[1]
                gd = math.hypot(gdx, gdy) or 1.0
                end = (end[0] + gdx / gd * 0.06, end[1] + gdy / gd * 0.06)  # small gap
            _arrow(ax, start, end, color=e.get("color", _NEUTRAL_EDGE),
                   linestyle=e.get("style", "-"), lw=e.get("width", 1.7))
            if e.get("label"):
                f = e.get("label_pos", 0.5)             # fraction from start to end
                mx = start[0] + f * (end[0] - start[0])
                my = start[1] + f * (end[1] - start[1])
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
            ax.text(x, y, _wrap(label_of(n)), fontsize=font, ha="center", va="center",
                    zorder=4)

        pad = R_NODE + 0.28
        ax.set_xlim(min(xs) - pad, max(xs) + pad)
        ax.set_ylim(min(ys) - pad, max(ys) + pad)
        ax.axis("off")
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
    return [r for r in (basic, extra) if r]


def render(bn, values: Optional[Mapping["Node", float]] = None, evidence=None,
           positions: Optional[Mapping] = None, colorbar: bool = False,
           legend: bool = False, ax=None, orientation: str = "vertical",
           title: Optional[str] = None, path: Optional[str] = None):
    """Draw a compiled `BayesianNetwork`. By default the root sits at the bottom;
    pass `orientation="horizontal"` to lay it out left to right with the root on
    the right.

    A node with no parents shows its `prior`; a node with parents (or any node
    under evidence) shows its posterior `P`. Observed nodes get a bold amber
    border. Pass `values={}` to skip the numbers. Likelihood-ratio edges are
    always coloured by their LR (red disconfirming, blue confirming); set
    `colorbar=True` for the LR scale and `legend=True` for the node-colour key."""
    _require_matplotlib()
    if values is None:
        values = marginals(bn, evidence)
    cpd_of = {n: bn.compiled_cpd(n).cpd for n in bn.nodes}

    all_lrs = [edge_lr(cpd_of[n], inp) for n in bn.nodes for inp in cpd_of[n].inputs]
    color_for_lr, _ = _lr_colormap(all_lrs)

    edges = []
    for n in bn.nodes:
        cpd = cpd_of[n]
        for inp in cpd.inputs:
            lr = edge_lr(cpd, inp)
            edges.append({
                "u": inp, "v": n, "label": edge_label(cpd, inp),
                "color": color_for_lr(lr) if lr is not None else _NEUTRAL_EDGE,
                "width": 2.0 if lr is not None else 1.4,
            })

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
        orientation=orientation,
    )
