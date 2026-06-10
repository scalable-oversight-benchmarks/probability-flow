"""Shared, matplotlib-free styling for the network renderer.

Shape carries one bit only: leaf premises are boxes, everything else is a circle
(so the arrow geometry is just "stop at the radius"). The CPD type is carried by
fill colour instead. Edge colour is handled by the renderer (a log-LR diverging
map), not here.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from ..core.cpd.independent_evidence import IndependentEvidenceCPD
from ..core.cpd.noisy_and import NoisyAndCPD
from ..core.cpd.noisy_or import NoisyOrCPD
from ..core.cpd.tabular import TabularCPD

if TYPE_CHECKING:
    from ..core.node import Node


def fmt(x: float) -> str:
    return f"{x:.3g}"


def node_style(cpd) -> dict:
    """`marker` (matplotlib) and `fill` for a node, keyed off its CPD. Only a leaf
    premise is a box ("s"); every node with inputs is a circle ("o"), tinted by
    type."""
    if isinstance(cpd, IndependentEvidenceCPD):
        if not cpd.inputs:
            return {"marker": "s", "fill": "#dbe6f6"}   # premise (leaf)
        return {"marker": "o", "fill": "#ffffff"}       # conclusion
    if isinstance(cpd, NoisyOrCPD):
        return {"marker": "o", "fill": "#dcefdc"}       # OR gate
    if isinstance(cpd, NoisyAndCPD):
        return {"marker": "o", "fill": "#f6dcdc"}       # AND gate
    if isinstance(cpd, TabularCPD):
        # lavender, echoing the purple = undercut convention in the argument view
        return {"marker": "o", "fill": "#e6ddf3"}       # explicit table / splice
    return {"marker": "o", "fill": "#ffffff"}


def edge_lr(cpd, inp: "Node") -> Optional[float]:
    """The likelihood ratio on this edge, if it carries one (else None)."""
    if isinstance(cpd, IndependentEvidenceCPD):
        return cpd.lrs[cpd.inputs.index(inp)]
    return None


def edge_label(cpd, inp: "Node") -> str:
    """The per-edge parameter (`lr`, or activation `a`), if the CPD carries one."""
    if isinstance(cpd, IndependentEvidenceCPD):
        lr = cpd.lrs[cpd.inputs.index(inp)]
        return "" if lr is None else f"lr={fmt(lr)}"
    if isinstance(cpd, (NoisyOrCPD, NoisyAndCPD)):
        a = cpd.activations[cpd.inputs.index(inp)]
        return "" if a is None else f"a={fmt(a)}"
    return ""
