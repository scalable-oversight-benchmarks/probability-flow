"""Mermaid emitter (dependency-free): a `flowchart` description that renders in
many markdown viewers and notebooks without any local tooling."""
from __future__ import annotations

from typing import TYPE_CHECKING, Mapping, Optional

from .style import edge_label, fmt, node_style

if TYPE_CHECKING:
    from ..core.node import Node

# Mermaid bracket pair per node kind: [] box, () round, {} rhombus-ish.
_BRACKETS = {
    "premise": ("[", "]"),
    "conclusion": ("(", ")"),
    "or": ("{", "}"),
    "and": ("{", "}"),
    "table": ("{", "}"),
    "other": ("(", ")"),
}


def to_mermaid(bn, values: Optional[Mapping["Node", float]] = None) -> str:
    """A Mermaid `flowchart BT` for `bn`; annotate with `values`."""
    out = ["flowchart BT"]
    for node in bn.nodes:
        o, c = _BRACKETS[node_style(bn.compiled_cpd(node).cpd)["kind"]]
        label = node.name + (f"<br/>p={fmt(values[node])}" if values and node in values else "")
        out.append(f'  n{node.id}{o}"{label}"{c}')
    for node in bn.nodes:
        cpd = bn.compiled_cpd(node).cpd
        for inp in cpd.inputs:
            lbl = edge_label(cpd, inp)
            out.append(f"  n{inp.id} " + (f'-- "{lbl}" --> ' if lbl else "--> ") + f"n{node.id}")
    return "\n".join(out)
