"""Graphviz DOT emitter (dependency-free): turns a compiled network into DOT
text you can render with any Graphviz tool."""
from __future__ import annotations

from typing import TYPE_CHECKING, Mapping, Optional

from .style import edge_label, fmt, node_style

if TYPE_CHECKING:
    from ..core.node import Node


def to_dot(bn, values: Optional[Mapping["Node", float]] = None, name: str = "network") -> str:
    """A Graphviz DOT description of `bn`; annotate with `values` (e.g. from
    `marginals(bn)`). Arrows point input -> node."""
    out = [
        f'digraph "{name}" {{',
        "  rankdir=BT;",
        '  node [fontname="Helvetica", style="filled", penwidth=0.8];',
        '  edge [fontname="Helvetica", fontsize=10, color="#555555"];',
    ]
    for node in bn.nodes:
        st = node_style(bn.compiled_cpd(node).cpd)
        label = node.name + (f"\\np={fmt(values[node])}" if values and node in values else "")
        out.append(
            f'  n{node.id} [label="{label}", shape={st["graphviz"]}, fillcolor="{st["fill"]}"];'
        )
    for node in bn.nodes:
        cpd = bn.compiled_cpd(node).cpd
        for inp in cpd.inputs:
            lbl = edge_label(cpd, inp)
            out.append(f"  n{inp.id} -> n{node.id}" + (f' [label="{lbl}"];' if lbl else ";"))
    out.append("}")
    return "\n".join(out)
