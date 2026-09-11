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

    def masked_query(self, node: "Node", **kwargs):
        """Compile-once plan for batched subset-posterior queries:
        `q = bn.masked_query(target)`, then `q.batch(masks)` evaluates
        P(target) for many induced sub-networks at once (a node absent from a
        mask contributes nothing, as if the sub-network had been rebuilt over
        the subset). See `probability_flow.core.bp.masked.MaskedQuery` for
        the masking contract and the `max_iters` / `tol` / `damping` knobs
        (defaults mirror `LoopySolver`)."""
        from .bp.masked import MaskedQuery

        return MaskedQuery(self, node, **kwargs)

    def tree(self, target: "Node" = None, *, max_depth: int = None) -> str:
        """An indented, `tree(1)`-style text drawing of the network: each sink
        (target) on its own, with its inputs nested beneath it and the per-edge
        parameter (`lr=` / `a=`) and node prior annotated.

        This is exact only on a **polytree** — where every node has a single
        consumer, the nesting is the graph. On a loopy / shared graph a node feeds
        more than one place; it is expanded once (the first time it is reached) and
        every later reference is shown collapsed with a `↑` marker, so the drawing
        stays finite and readable but is no longer the whole structure. Use
        `render()` for the faithful picture there.

        `target` restricts the drawing to one sink's cone (default: every sink).
        `max_depth` caps the nesting (`None` = unbounded).
        """
        from ..visualization.style import edge_label

        if target is not None:
            roots = [target]
        else:
            consumed: set["Node"] = set()
            for n in self._nodes:
                consumed.update(self._compiled[n].inputs)
            roots = [n for n in self._nodes if n not in consumed]

        seen: set["Node"] = set()
        lines: list[str] = []

        def walk(node: "Node", prefix: str, connector: str, elabel: str,
                 depth: int) -> None:
            shared = node in seen
            bits = ([elabel] if elabel else []) + [f"p={node.prior:.2f}"]
            if shared:
                bits.append("↑")
            lines.append(f"{prefix}{connector}{node.name}  " + "  ".join(bits))
            if shared:
                return
            seen.add(node)
            if max_depth is not None and depth >= max_depth:
                return
            cpd = self._compiled[node].cpd
            inputs = self._compiled[node].inputs
            child_prefix = prefix + ("" if connector == "" else
                                     ("    " if connector.startswith("└") else "│   "))
            for i, inp in enumerate(inputs):
                last = i == len(inputs) - 1
                walk(inp, child_prefix, "└── " if last else "├── ",
                     edge_label(cpd, inp), depth + 1)

        for r in roots:
            walk(r, "", "", "", 0)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.tree()

    def __repr__(self) -> str:
        try:
            from ..metrics import is_polytree

            shape = "polytree" if is_polytree(self) else "loopy"
        except Exception:
            shape = "?"
        body = self.tree()
        if body.count("\n") + 1 > 200:        # keep an accidental repr of a huge net sane
            body = "\n".join(body.splitlines()[:200]) + "\n  … (truncated; use .tree())"
        header = f"BayesianNetwork: {len(self._nodes)} nodes, {shape}"
        return f"{header}\n{body}" if body else header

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


def require_evidence(network: "BayesianNetwork", evidence) -> None:
    """Guard the solvers take on every query: every observed node must be part
    of the compiled network. An observation on a node outside it used to be
    silently ignored by the loopy solver (the query answered as if nothing had
    been observed) and to surface as a bare `KeyError` in the exact one; either
    way the caller could not tell. The classic case is an EFFECT of an argument's
    target that the compile did not include."""
    if not evidence:
        return
    index = network.index
    unknown = [n for n in evidence if n not in index]
    if unknown:
        names = ", ".join(repr(getattr(n, "name", n)) for n in unknown)
        raise ValueError(
            f"evidence on node(s) not in the network: {names}; a node must be "
            "part of the compiled argument to be observed"
        )


def require_network(obj: object) -> "BayesianNetwork":
    """Guard the solvers take on construction: return `obj` if it is a compiled
    `BayesianNetwork`, else raise a `TypeError` that points at the likely fix.

    The solvers run on the compiled network, not on the authoring `Node` or the
    `aspic.Argument` handle. Passing one of those used to surface as a confusing
    `AttributeError` deep inside the solver (it called a `BayesianNetwork` method
    on the wrong object); this turns it into a message that names the fix."""
    if isinstance(obj, BayesianNetwork):
        return obj
    hint = ""
    if hasattr(obj, "bn"):            # e.g. an aspic.Argument handle
        hint = "; did you mean <argument>.bn?"
    elif hasattr(obj, "compile"):     # e.g. a Node
        hint = "; did you mean <node>.compile()?"
    raise TypeError(
        f"expected a compiled BayesianNetwork, got {type(obj).__name__}{hint}"
    )
