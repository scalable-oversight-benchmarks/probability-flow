"""Animate a graph being built up, Obsidian-style.

Given the network at successive build steps (each adds a node or two), this
stitches together the force-relaxation trajectories from `layout.radial_frames`:
every step *warm-starts* from where the previous one settled, so existing nodes
only nudge while a freshly added node spawns at its attachment point and glides
out to its depth ring. New nodes and edges fade and grow in over the first few
frames of their step. The result is written as a GIF.

    from probability_flow.visualization.animate import animate_build
    animate_build([(bn0, root), (bn1, root), (bn2, root)], "build.gif")

The states must share node identity (the same `Node`/claim objects across
compiles), which authoring an argument incrementally and calling `compile()`
after each addition gives for free.
"""
from __future__ import annotations

from typing import Optional, Sequence

from .image import (
    _NEUTRAL_EDGE,
    _SERIF,
    R_NODE,
    _boundary,
    _fit_label,
    _lr_colormap,
)
from .layout import radial_frames
from .style import edge_lr, node_style


def _edges_of(bn) -> set:
    """The directed edges (input -> node) present in a compiled network."""
    return {(inp, n) for n in bn.nodes for inp in bn.compiled_cpd(n).inputs}


def _trajectory(states, *, iters, record_every, base_ms, hold_ms):
    """Every step's warm-started frames concatenated into `(render_state, duration)`
    pairs. A render state is `(positions, node_alpha, edge_set, edge_alpha)` where the
    alphas ramp 0->1 over a node's / edge's first frames so it grows in. Positions
    carry over by node identity, so a step starts exactly where the last settled. The
    pause after each addition is encoded as the *duration* of that step's final frame,
    not as repeated frames (which a GIF encoder merges away)."""
    out: list = []
    prev_end: Optional[dict] = None
    prev_nodes: set = set()
    prev_edges: set = set()

    for k, (bn, target) in enumerate(states):
        nodes = list(bn.nodes)
        edges = _edges_of(bn)
        new_nodes = set(nodes) - prev_nodes
        new_edges = edges - prev_edges

        frames = radial_frames(bn, target, init=(None if k == 0 else prev_end),
                               iters=iters, record_every=record_every)
        if len(nodes) <= 1:                              # nothing to relax: brief intro
            frames = frames[-1:]
        ramp = max(1, len(frames) // 3)                  # grow-in over the first third

        for fi, pos in enumerate(frames):
            a = min(1.0, (fi + 1) / ramp)
            node_alpha = {n: (a if n in new_nodes else 1.0) for n in nodes}
            edge_alpha = {e: (a if e in new_edges else 1.0) for e in edges}
            dur = hold_ms if fi == len(frames) - 1 else base_ms     # pause when settled
            out.append(((pos, node_alpha, edges, edge_alpha), dur))

        prev_end = frames[-1]
        prev_nodes = set(nodes)
        prev_edges = edges

    return out


def _draw(ax, state, lim, *, color_for_lr, lr_of, marker_of, fill_of, labels):
    """Draw one render state: edges (faded/colored by LR), then nodes (scaled and
    faded in), then labels. `lim` is `(x0, x1, y0, y1)`; `labels[n] = (text, font)`
    is precomputed (node screen-size is constant, so it is fit once)."""
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

    pos, node_alpha, edges, edge_alpha = state
    ax.clear()
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(lim[0], lim[1])
    ax.set_ylim(lim[2], lim[3])

    for (u, v) in edges:
        if u not in pos or v not in pos:
            continue
        ea = edge_alpha[(u, v)]
        lr = lr_of(u, v)
        color = color_for_lr(lr) if lr is not None else _NEUTRAL_EDGE
        style = "-" if lr is not None else "--"
        start = _boundary(pos[u], pos[v], marker_of(u))
        end = _boundary(pos[v], pos[u], marker_of(v))
        ax.add_patch(FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=12, shrinkA=0, shrinkB=0,
            lw=1.8 if lr is not None else 1.3, color=color, alpha=ea,
            linestyle=style, zorder=1))

    for n, (x, y) in pos.items():
        a = node_alpha.get(n, 1.0)
        scale = 0.3 + 0.7 * a                            # grow in from small
        r = R_NODE * scale
        if marker_of(n) == "s":
            ax.add_patch(FancyBboxPatch(
                (x - r, y - r), 2 * r, 2 * r,
                boxstyle="round,pad=0,rounding_size=0.14", fc=fill_of(n),
                ec="#333333", lw=1.1, alpha=a, zorder=2))
        else:
            ax.add_patch(Circle((x, y), r, fc=fill_of(n), ec="#333333", lw=1.1,
                                alpha=a, zorder=2))
        if a > 0.55:                                     # label once mostly grown
            txt, fsz = labels[n]
            ax.text(x, y, txt, fontsize=fsz, ha="center", va="center",
                    alpha=(a - 0.55) / 0.45, zorder=4)


def animate_build(
    states: Sequence,
    path: str,
    *,
    iters: int = 160,
    record_every: int = 6,
    hold_ms: int = 900,
    fps: int = 20,
    title: Optional[str] = None,
    max_label: int = 22,
):
    """Write a GIF of the network being built up across `states` (a sequence of
    `(compiled_bn, target)` in build order, each a superset of the last, sharing
    node identity). `iters`/`record_every` set the relaxation detail per step,
    `hold_ms` is the pause on each settled step, `fps` the motion playback speed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image

    final_bn = states[-1][0]
    cpd_of = {n: final_bn.compiled_cpd(n).cpd for n in final_bn.nodes}
    all_lrs = [edge_lr(cpd_of[n], inp)
               for n in final_bn.nodes for inp in cpd_of[n].inputs]
    color_for_lr, _ = _lr_colormap([lr for lr in all_lrs if lr is not None] or [1.0])

    def lr_of(u, v):
        return edge_lr(cpd_of[v], u) if v in cpd_of else None

    def marker_of(n):
        return node_style(cpd_of[n])["marker"] if n in cpd_of else "o"

    def fill_of(n):
        return node_style(cpd_of[n])["fill"] if n in cpd_of else "#ffffff"

    def label_of(n):
        name = n.name
        return name if len(name) <= max_label else name[:max_label - 1].rstrip() + "…"

    base_ms = max(1, int(round(1000 / fps)))
    timeline = _trajectory(states, iters=iters, record_every=record_every,
                           base_ms=base_ms, hold_ms=hold_ms)
    render_states = [st for st, _ in timeline]
    durations = [d for _, d in timeline]

    # a fixed, tight, square window centred on the union bounding box of all frames,
    # so the graph never rescales or drifts and no quadrant is wasted.
    xs = [p[0] for st in render_states for p in st[0].values()]
    ys = [p[1] for st in render_states for p in st[0].values()]
    pad = R_NODE + 0.7
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    half = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 + pad
    lim = (cx - half, cx + half, cy - half, cy + half)

    with plt.rc_context(_SERIF):
        fig, ax = plt.subplots(figsize=(6.0, 6.0))
        ax.set_xlim(lim[0], lim[1])
        ax.set_ylim(lim[2], lim[3])
        ax.set_aspect("equal")
        fig.canvas.draw()                       # finalise transforms for label fit
        # node screen-size is constant across the animation, so fit each label once.
        labels = {n: _fit_label(ax, fig, cx, cy, label_of(n), marker_of(n) == "s")
                  for n in final_bn.nodes}

        # Render each state to an RGB image. The pauses are encoded as frame
        # durations (not repeated frames), so the encoder has nothing to merge.
        rgb = []
        for st in render_states:
            _draw(ax, st, lim, color_for_lr=color_for_lr, lr_of=lr_of,
                  marker_of=marker_of, fill_of=fill_of, labels=labels)
            if title:
                ax.set_title(title, fontsize=13, pad=4)
            fig.canvas.draw()
            # copy out of the live Agg buffer (buffer_rgba() is a view; reusing the
            # canvas would otherwise leave every frame aliasing the final one).
            arr = np.ascontiguousarray(np.array(fig.canvas.buffer_rgba())[..., :3])
            rgb.append(Image.fromarray(arr))
        plt.close(fig)

    # Quantise every frame to ONE shared palette (taken from the final, richest frame
    # so all node/edge colours are covered) and write full, non-disposing frames.
    # Per-frame adaptive palettes with disposal corrupt playback; a shared palette
    # keeps every frame standalone and correct.
    master = rgb[-1].quantize(colors=128)
    imgs = [im.quantize(palette=master, dither=Image.Dither.NONE) for im in rgb]
    durations[-1] += 1400                                # linger on the finished graph
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=durations,
                 loop=0, disposal=1, optimize=False)
    return path
