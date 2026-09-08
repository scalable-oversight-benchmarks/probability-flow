"""Render an ASPIC argument at the argument level: premises, conclusions, and the
support / rebut / strict / undermine / undercut edges, hiding the lowered splice
machinery (the `D` / `U` / `X` helper nodes). For the lowered Bayesian-network
view instead, compile and use `probability_flow.visualization.render` (or
`arg.bn.render()`). Both share the drawing primitive `draw_layered` and the same
confirming/disconfirming colour scale for likelihood-ratio edges.
"""
from __future__ import annotations

from typing import Mapping, Optional

from ..visualization import draw_layered, marginals
from ..visualization.image import (
    _NEUTRAL_EDGE,
    _lr_colormap,
    _require_matplotlib,
    lr_colorbar_spec,
)
from ..visualization.style import fmt
from .argument import Axiom, Premise, _Claim
from .compile import _reachable

_ARG_FONT = 8.0
_PREMISE = "#cfe0ff"
_AXIOM = "#ffe6a8"
_CONCLUSION = "#ffffff"
_STRICT = {"color": "#222222", "style": "-", "width": 2.6}    # bold black (forcing)
_UNDERCUT = {"color": "#7d3c98", "style": ":", "width": 1.6}  # purple, attacks an edge
_CORRELATION = "#2a9d8f"   # teal, undirected dashed: residual correlation between sources
_CONJUNCTION = "#9c6a00"   # amber, solid "&": conjuncts into one noisy-AND gate
_CONFIRMING = "#3b4cc0"     # coolwarm_r extremes, for the legend swatches
_DISCONFIRMING = "#b40426"


def render_argument(
    target: "_Claim",
    values: Optional[Mapping] = None,
    beliefs: bool = True,
    evidence=None,
    positions: Optional[Mapping] = None,
    colorbar: bool = False,
    legend: bool = False,
    ax=None,
    orientation: str = "vertical",
    title: Optional[str] = None,
    path: Optional[str] = None,
    layout: str = "radial",
    labels: Optional[Mapping] = None,
):
    """Draw the argument rooted at `target`. Support / rebut / undermine edges are
    coloured by their likelihood ratio on the same confirming/disconfirming scale
    as the Bayesian-network view (strict is bold black, undercut purple-dotted onto
    the edge it attacks). Each claim is annotated with its compiled belief
    `P(=1 | evidence)`; pass `beliefs=False` to skip. `colorbar` / `legend` add the
    LR scale and the colour key (default off). `layout="radial"` puts the target at
    the centre with the d-separated branches fanning outward (default "layered").
    A target with effects draws them too: below it in the layered layout, in an
    arc at the bottom of the radial one, with the same edge styles as everywhere.
    Pass `labels` (a `{claim-name: text}` map) to override the node captions — e.g.
    the NL propositions from nl-wrapper decoration."""
    _require_matplotlib()
    claims = [c for c in _reachable(target) if isinstance(c, _Claim)]
    if layout == "radial":
        from ..visualization.layout import radial_positions
        positions = {**radial_positions(target.compile(), target),
                     **(positions or {})}
    all_lrs = [lr for c in claims for _src, lr, _kind in c._edges]
    color_for_lr, _ = _lr_colormap(all_lrs)

    edges = []
    for c in claims:
        undercutters = {}                     # attacked source -> [undercutter, ...]
        for source, by in c._undercuts:
            undercutters.setdefault(source, []).append(by)

        # support/rebut/undermine coloured by LR; strict bold black. Emit each edge
        # then its undercutters, so the layout puts an undercutter beside the source
        # it attacks (v=c only sets the layout; the arrow lands on the source->c edge).
        # a defeasible edge whose lr is not yet assigned draws dashed and grey with
        # no label ("edge exists, strength TBD"); an assigned one is coloured by lr.
        rows = [(src, {"u": src, "v": c, "label": "" if lr is None else f"lr={fmt(lr)}",
                       "color": _NEUTRAL_EDGE if lr is None else color_for_lr(lr),
                       "style": "--" if lr is None else "-",
                       "width": 1.4 if lr is None else 2.0})
                for src, lr, _kind in c._edges]
        rows += [(s, {"u": s, "v": c, "label": "strict", **_STRICT}) for s in c._strict]

        seen = set()
        for src, edict in rows:
            if undercutters.get(src):
                edict = {**edict, "label_pos": 0.25}   # move label off the undercut point
            edges.append(edict)
            for by in undercutters.get(src, []):
                edges.append({"u": by, "v": c, "attacks": (src, c), **_UNDERCUT})
            seen.add(src)
        for source, bys in undercutters.items():       # defensive: source not an edge
            if source not in seen:
                for by in bys:
                    edges.append({"u": by, "v": c, "attacks": (source, c), **_UNDERCUT})

        # residual correlation between two sources: an undirected dashed coupling.
        for a, b, coupling in getattr(c, "_correlations", []):
            edges.append({"u": a, "v": b, "arrow": False, "style": "--",
                          "color": _CORRELATION, "width": 1.3,
                          "label": "" if coupling is None else f"J={fmt(coupling)}"})

        # conjunctive support: the conclusion IS a noisy-AND over its sources.
        # Drawn as same-coloured solid "&" edges converging on the conclusion
        # (it fires only if every conjunct holds); the first edge carries the
        # group's leak/rule so the joint annotation is shown once.
        for srcs, leak, rule in getattr(c, "_conjunctions", []):
            head = "&" if not leak else f"& leak={fmt(leak)}"
            if rule:
                head = f"{head}\n{rule}"
            for i, src in enumerate(srcs):
                edges.append({"u": src, "v": c, "label": head if i == 0 else "&",
                              "color": _CONJUNCTION, "style": "-", "width": 2.0})

    if values is None and beliefs:
        m = marginals(target.compile(), evidence)
        values = {c: m[c] for c in claims if c in m}
    values = values or {}

    def color_of(c):
        if isinstance(c, Axiom):
            return _AXIOM
        if isinstance(c, Premise):
            return _PREMISE
        return _CONCLUSION

    def label_of(c):
        name = labels.get(c.name, c.name) if labels else c.name
        if c not in values:
            return name
        is_leaf = not c._edges and not c._strict and not getattr(c, "_conjunctions", [])
        prefix = "prior" if (is_leaf and not evidence) else "P"
        return f"{name}\n{prefix}={fmt(values[c])}"

    return draw_layered(
        claims, edges,
        marker_of=lambda c: "s" if isinstance(c, Premise) else "o",
        color_of=color_of, label_of=label_of, font=_ARG_FONT,
        ax=ax, title=title, path=path, emphasize=set(evidence or {}),
        positions=positions, orientation=orientation,
        center=(0.0, 0.0) if layout == "radial" else None,
        colorbar=lr_colorbar_spec(all_lrs) if colorbar else None,
        legend=_argument_legend(claims) if legend else None,
        target=target,
    )


def _argument_legend(claims) -> list:
    """Two legend rows: node kinds on the first, edge kinds on the second."""
    node_row = []
    if any(isinstance(c, Premise) and not isinstance(c, Axiom) for c in claims):
        node_row.append(("premise", {"marker": "s", "fill": _PREMISE}))
    if any(isinstance(c, Axiom) for c in claims):
        node_row.append(("axiom", {"marker": "s", "fill": _AXIOM}))
    if any(not isinstance(c, Premise) for c in claims):
        node_row.append(("conclusion", {"marker": "o", "fill": _CONCLUSION}))

    edge_row = []
    lrs = [lr for c in claims for _src, lr, _kind in c._edges if lr is not None]
    if any(lr > 1 for lr in lrs):
        edge_row.append(("confirming", {"color": _CONFIRMING, "linestyle": "-"}))
    if any(lr < 1 for lr in lrs):
        edge_row.append(("disconfirming", {"color": _DISCONFIRMING, "linestyle": "-"}))
    if any(lr is None for c in claims for _src, lr, _kind in c._edges):
        edge_row.append(("unassigned", {"color": _NEUTRAL_EDGE, "linestyle": "--"}))
    if any(c._strict for c in claims):
        edge_row.append(("strict", {"color": _STRICT["color"], "linestyle": "-"}))
    if any(c._undercuts for c in claims):
        edge_row.append(("undercut", {"color": _UNDERCUT["color"], "linestyle": ":"}))
    if any(getattr(c, "_correlations", None) for c in claims):
        edge_row.append(("correlation", {"color": _CORRELATION, "linestyle": "--"}))
    if any(getattr(c, "_conjunctions", None) for c in claims):
        edge_row.append(("conjunction (&)", {"color": _CONJUNCTION, "linestyle": "-"}))
    return [r for r in (node_row, edge_row) if r]
