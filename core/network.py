"""The compiled, immutable network.

`compile()` (via `Node.compile` or `BayesianNetwork.from_nodes`) walks inputs
from the target(s), validates (acyclic, shapes), topologically orders the nodes,
and snapshots each node's CPD as a log-table. Inference runs on this snapshot.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable

import numpy as np

if TYPE_CHECKING:
    from .node import Node


@dataclass(frozen=True)
class CompiledCPD:
    inputs: tuple              # tuple[Node]
    log_table: np.ndarray      # shape (*input_cards, node_card), last axis normalizes


class BayesianNetwork:
    def __init__(self, nodes: tuple["Node", ...], compiled: dict["Node", CompiledCPD]):
        self._nodes = tuple(nodes)
        self._index = {n: i for i, n in enumerate(self._nodes)}
        self._compiled = compiled

    @property
    def nodes(self) -> tuple["Node", ...]:
        return self._nodes

    @property
    def index(self) -> dict["Node", int]:
        return dict(self._index)

    def compiled_cpd(self, node: "Node") -> CompiledCPD:
        return self._compiled[node]

    @classmethod
    def from_nodes(cls, targets: Iterable["Node"]) -> "BayesianNetwork":
        targets = list(targets)

        # 1. collect everything upstream of the targets (transitive inputs).
        reachable: set["Node"] = set()
        stack = list(targets)
        while stack:
            n = stack.pop()
            if n in reachable:
                continue
            reachable.add(n)
            stack.extend(n.inputs)

        # 2. topological sort (inputs before node); detect cycles.
        topo: list["Node"] = []
        state: dict["Node", int] = {}  # 1 = visiting, 2 = done

        def visit(n: "Node") -> None:
            s = state.get(n, 0)
            if s == 2:
                return
            if s == 1:
                raise ValueError(f"cycle detected at {n!r}")
            state[n] = 1
            for inp in n.inputs:
                visit(inp)
            state[n] = 2
            topo.append(n)

        for n in sorted(reachable, key=lambda x: x.id):  # deterministic order
            visit(n)

        # 3. snapshot each CPD as a dense log-table (validation lives in TabularCPD).
        compiled: dict["Node", CompiledCPD] = {}
        for n in topo:
            tab = n.cpd.as_tabular()
            compiled[n] = CompiledCPD(
                inputs=tuple(tab.inputs),
                log_table=np.asarray(tab.log_table, dtype=float),
            )

        return cls(tuple(topo), compiled)
