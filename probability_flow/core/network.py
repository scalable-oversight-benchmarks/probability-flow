"""The compiled, immutable network.

`compile()` (via `Node.compile` or `BayesianNetwork.from_nodes`) walks inputs
from the target(s), validates (acyclic, shapes), topologically orders the nodes,
and snapshots each node's CPD as a log-table. Inference runs on this snapshot.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, Optional

import numpy as np

from .cpd.base import PendingWeightError

if TYPE_CHECKING:
    from .cpd.base import CPD
    from .node import Node


@dataclass(frozen=True)
class CompiledCPD:
    inputs: tuple["Node", ...]
    # the dense log-table (shape (*input_cards, node_card), last axis normalizes), or
    # None when an edge's weight is still unassigned — a *pending* node, kept so a
    # half-authored network can be inspected (topology, layout, drawing) before it is
    # a solvable probabilistic model. Any attempt to solve such a network is refused.
    log_table: Optional[np.ndarray]
    cpd: "CPD"                 # source distribution; the loopy solver asks it for messages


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

    @property
    def is_complete(self) -> bool:
        """Whether every node has its CPD fully specified (no pending edge weight).
        A complete network can be solved; an incomplete one can still be inspected
        and drawn (the renderer degrades gracefully), but not solved."""
        return all(c.log_table is not None for c in self._compiled.values())

    def pending_nodes(self) -> tuple["Node", ...]:
        """The nodes whose CPD is not yet fully specified (an edge weight is unset)."""
        return tuple(n for n in self._nodes if self._compiled[n].log_table is None)

    def require_complete(self, action: str = "solve") -> None:
        """Raise if any edge weight is unassigned — the guard the solvers call so a
        half-authored network fails clearly here instead of deep in the math."""
        pending = self.pending_nodes()
        if pending:
            names = ", ".join(repr(n.name) for n in pending[:5])
            more = "" if len(pending) <= 5 else f" (+{len(pending) - 5} more)"
            raise ValueError(
                f"cannot {action}: {len(pending)} node(s) still have unassigned edge "
                f"weights ({names}{more}). Assign every lr / activation, or just "
                "render() the network to preview its topology."
            )

    def render(self, **kwargs):
        """Draw this network with matplotlib. See
        `probability_flow.visualization.render` for options (matplotlib is
        imported lazily, only when this is called)."""
        from ..visualization import render

        return render(self, **kwargs)

    def max_depth(self, node: "Node" = None) -> int:
        """Longest directed input-path ending at `node` (a premise is depth 0); the
        network-wide maximum when `node` is None. Delegates to
        `probability_flow.metrics` (imported lazily, as with `render`)."""
        from ..metrics import max_depth

        return max_depth(self, node)

    def upstream_size(self, node: "Node") -> int:
        """How many nodes sit strictly upstream of `node` (its transitive inputs).
        Delegates to `probability_flow.metrics`."""
        from ..metrics import upstream_size

        return upstream_size(self, node)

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

        # 3. snapshot each CPD as a dense log-table (the exact solver and tests use
        #    it), and keep the source distribution (the loopy solver asks it for
        #    O(k) messages; arbitrary tables fall back to the dense default).
        compiled: dict["Node", CompiledCPD] = {}
        for n in topo:
            try:
                tab = n.cpd.as_tabular()
            except PendingWeightError:
                # an edge weight is still unassigned: keep the topology (so the node
                # can be laid out and drawn) but mark the table pending. Solving is
                # refused later by `require_complete`; drawing degrades gracefully.
                compiled[n] = CompiledCPD(
                    inputs=tuple(n.cpd.inputs), log_table=None, cpd=n.cpd)
                continue
            compiled[n] = CompiledCPD(
                inputs=tuple(tab.inputs),
                log_table=np.asarray(tab.log_table, dtype=float),
                cpd=n.cpd,
            )

        return cls(tuple(topo), compiled)
