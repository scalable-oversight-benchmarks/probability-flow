"""Exact inference on loopy networks in time exponential in *treewidth*, not in
node count.

`ExactSolver` enumerates the whole joint (`2**n`) and dies around 22–25 nodes,
which is why every loopy path in the package had to choose between an exact
answer and a tractable one. That choice was false. Argument graphs are *locally*
tangled and *globally* thin: measured over the generator's output at
`share_prob` up to 1.0 and 800+ nodes, the induced width stays at the root's
branch count (5–10) and the per-branch width never exceeds 6. Junction-tree
inference costs `O(n * 2**width)`, so on those graphs it is exact at any size we
generate.

The algorithm, standard (Lauritzen & Spiegelhalter 1988; Shafer & Shenoy 1990):

1. **Moralize** — drop edge directions, and marry the parents of every node, so
   each CPD's family becomes a clique.
2. **Triangulate** by eliminating vertices in a **min-fill** order, recording the
   fill edges. The elimination cliques of that order are the candidate cliques.
3. Keep the **maximal** cliques and join them into a **clique tree** — a maximum
   spanning tree weighted by separator size, which is what gives the running
   intersection property.
4. **Assign** each node's CPD to one clique containing its whole family, and
   multiply the assigned factors into that clique's potential (log space).
5. **Propagate** by Shafer-Shenoy: one collect pass to a root clique and one
   distribute pass back out. A clique's belief is its potential plus every
   incoming message; a node's marginal is any containing clique's belief summed
   down to that node.

Shafer-Shenoy rather than Hugin because it never divides, so a zero-probability
configuration (an axiom, an impossible evidence combination) stays a clean
`-inf` instead of a `nan`.

The result is **exact** — the same fixed point `ExactSolver` returns, to
floating point — so unlike loopy BP it can carry `is_exact=True` at any size.
`max_width` guards the one way this can go wrong: a genuinely dense graph, where
`2**width` is as bad as `2**n`. Past the cap it raises rather than silently
grinding, and the caller can fall back to loopy BP with the honest flag.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np

from ._logmath import logsumexp
from .network import require_network

if TYPE_CHECKING:
    from .network import BayesianNetwork
    from .node import Node


class TreewidthError(RuntimeError):
    """The network's induced width exceeds `max_width`, so a junction tree would
    need a clique table too large to build. Raised instead of hanging; the caller
    can raise the cap or fall back to an approximate solver (flagged)."""


def _moral_graph(bn: "BayesianNetwork") -> dict:
    """Undirected adjacency of the moralized DAG: every node joined to its
    inputs, and all inputs of a node joined to each other."""
    adj: dict = {n: set() for n in bn.nodes}
    for n in bn.nodes:
        ins = list(bn.compiled_cpd(n).inputs)
        for i in ins:
            adj[n].add(i)
            adj[i].add(n)
        for a_i, a in enumerate(ins):
            for b in ins[a_i + 1:]:
                adj[a].add(b)
                adj[b].add(a)
    return adj


def _min_fill_cliques(adj: dict, max_width: int) -> tuple[list[frozenset], int]:
    """Eliminate vertices cheapest-fill-first, collecting each elimination
    clique. Returns `(cliques, width)`; `width` is the largest clique size minus
    one (the induced width of this order, an upper bound on treewidth)."""
    work = {v: set(nb) for v, nb in adj.items()}
    remaining = set(work)
    cliques: list[frozenset] = []
    width = 0
    while remaining:
        best, best_fill, best_deg = None, None, None
        for v in remaining:
            nb = work[v] & remaining
            fill = 0
            nb_list = list(nb)
            for i, a in enumerate(nb_list):
                for b in nb_list[i + 1:]:
                    if b not in work[a]:
                        fill += 1
            # tie-break on degree, then on a stable id so the order (and so the
            # resulting tree) is deterministic for a given network
            key = (fill, len(nb), v.id)
            if best_fill is None or key < best_fill:
                best, best_fill, best_deg = v, key, len(nb)
        nb = work[best] & remaining
        clique = frozenset(nb | {best})
        if len(clique) - 1 > max_width:
            raise TreewidthError(
                f"induced width {len(clique) - 1} exceeds max_width={max_width} "
                f"while eliminating {best!r}: a junction tree would need a table "
                f"of {2 ** len(clique)} entries. Raise max_width if you have the "
                "memory, or use an approximate solver (LoopySolver) and report "
                "is_exact=False."
            )
        width = max(width, len(clique) - 1)
        for a in nb:                       # connect the neighbourhood (fill in)
            work[a] |= nb - {a}
        cliques.append(clique)
        remaining.discard(best)
        del best_deg
    # drop non-maximal cliques
    cliques.sort(key=len, reverse=True)
    maximal: list[frozenset] = []
    for c in cliques:
        if not any(c <= m for m in maximal):
            maximal.append(c)
    return maximal, width


def _clique_tree(cliques: list[frozenset]) -> list[tuple[int, int]]:
    """Maximum spanning tree over the clique graph weighted by separator size —
    the standard construction that yields the running intersection property.
    Returns the tree's edges as index pairs."""
    n = len(cliques)
    if n <= 1:
        return []
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            w = len(cliques[i] & cliques[j])
            if w:
                edges.append((-w, i, j))
    edges.sort()
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree: list[tuple[int, int]] = []
    for _w, i, j in edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
            tree.append((i, j))
    if len(tree) != n - 1:                 # disconnected network: link the parts
        roots = {}
        for i in range(n):
            r = find(i)
            if r in roots:
                if find(roots[r]) != find(i):
                    tree.append((roots[r], i))
            else:
                roots[r] = i
        seen_roots = sorted({find(i) for i in range(n)})
        for a, b in zip(seen_roots, seen_roots[1:]):
            tree.append((a, b))
            parent[find(a)] = find(b)
    return tree


def _embed(log_table: np.ndarray, tvars: tuple, cvars: tuple) -> np.ndarray:
    """Broadcast a factor's log-table (axes = `tvars`) into a clique's variable
    order (`cvars`), as a shape-(…,1,…) array ready to add."""
    order = [v for v in cvars if v in tvars]
    perm = [tvars.index(v) for v in order]
    arr = np.transpose(log_table, perm)
    shape = [v.cardinality if v in tvars else 1 for v in cvars]
    return arr.reshape(shape)


class JunctionTreeSolver:
    """Exact marginals via clique-tree propagation.

    Same query surface as `ExactSolver` / `LoopySolver` — `marginal`, `prob`,
    `marginals`, all with optional `evidence` — but exponential in treewidth
    rather than in node count, so it stays exact on loopy graphs far past the
    brute-force wall.

    Parameters
    ----------
    network : BayesianNetwork
    max_width : int
        Refuse (raise `TreewidthError`) if the min-fill induced width exceeds
        this, rather than building an unusable clique table. 20 -> ~2M entries.
    """

    def __init__(self, network: "BayesianNetwork", *, max_width: int = 20):
        network = require_network(network)
        network.require_complete("solve")
        self.network = network
        self.max_width = max_width

        adj = _moral_graph(network)
        self.cliques, self.width = _min_fill_cliques(adj, max_width)
        self._cvars = [tuple(sorted(c, key=lambda n: n.id)) for c in self.cliques]
        self._edges = _clique_tree(self.cliques)
        self._nbrs: dict[int, list[int]] = {i: [] for i in range(len(self.cliques))}
        for i, j in self._edges:
            self._nbrs[i].append(j)
            self._nbrs[j].append(i)

        # each family (node + its inputs) lives in some clique, by construction
        self._assigned: dict[int, list] = {i: [] for i in range(len(self.cliques))}
        for n in network.nodes:
            c = network.compiled_cpd(n)
            family = frozenset((n, *c.inputs))
            for i, cl in enumerate(self.cliques):
                if family <= cl:
                    self._assigned[i].append((n, tuple(c.inputs) + (n,), c.log_table))
                    break
            else:                                  # pragma: no cover - defensive
                raise RuntimeError(
                    f"no clique contains the family of {n!r}; triangulation is "
                    "inconsistent (please report)")
        self._cache: dict = {}

    # -- propagation ---------------------------------------------------------

    def _potentials(self, evidence: dict) -> list[np.ndarray]:
        pots = []
        for i, cvars in enumerate(self._cvars):
            shape = tuple(v.cardinality for v in cvars)
            psi = np.zeros(shape)
            for _n, fvars, table in self._assigned[i]:
                psi = psi + _embed(np.asarray(table, dtype=float), fvars, cvars)
            pots.append(psi)
        for node, state in evidence.items():
            for i, cvars in enumerate(self._cvars):
                if node in cvars:
                    ind = np.full(node.cardinality, -np.inf)
                    ind[state] = 0.0
                    pots[i] = pots[i] + _embed(ind, (node,), cvars)
                    break
            else:
                raise ValueError(f"{node!r} is not a node of this network")
        return pots

    def _beliefs(self, evidence: dict) -> list[np.ndarray]:
        key = tuple(sorted((n.id, s) for n, s in evidence.items()))
        if key in self._cache:
            return self._cache[key]
        pots = self._potentials(evidence)
        nc = len(self.cliques)
        msg: dict[tuple[int, int], np.ndarray] = {}

        order: list[int] = []
        parent: dict[int, Optional[int]] = {0: None}
        stack = [0]
        seen = {0}
        while stack:                                   # DFS from clique 0
            i = stack.pop()
            order.append(i)
            for j in self._nbrs[i]:
                if j not in seen:
                    seen.add(j)
                    parent[j] = i
                    stack.append(j)

        def send(src: int, dst: int) -> np.ndarray:
            acc = pots[src]
            for k in self._nbrs[src]:
                if k != dst:
                    acc = acc + _embed(msg[(k, src)], self._sep(k, src),
                                       self._cvars[src])
            sep = self._sep(src, dst)
            axes = tuple(a for a, v in enumerate(self._cvars[src]) if v not in sep)
            out = logsumexp(acc, axis=axes) if axes else acc
            # logsumexp drops the summed axes; reorder what's left to `sep`
            kept = tuple(v for v in self._cvars[src] if v in sep)
            return _embed(out, kept, sep).reshape(
                tuple(v.cardinality for v in sep))

        for i in reversed(order):                      # collect: leaves -> root
            p = parent[i]
            if p is not None:
                msg[(i, p)] = send(i, p)
        for i in order:                                # distribute: root -> leaves
            for j in self._nbrs[i]:
                if parent.get(j) == i:
                    msg[(i, j)] = send(i, j)

        beliefs = []
        for i in range(nc):
            acc = pots[i]
            for k in self._nbrs[i]:
                acc = acc + _embed(msg[(k, i)], self._sep(k, i), self._cvars[i])
            beliefs.append(acc)
        self._cache[key] = beliefs
        return beliefs

    def _sep(self, i: int, j: int) -> tuple:
        return tuple(v for v in self._cvars[i] if v in self.cliques[j])

    # -- query surface -------------------------------------------------------

    def marginal(self, node: "Node", evidence: Optional[dict] = None) -> np.ndarray:
        """`P(node | evidence)` as a probability vector over the node's states."""
        ev = dict(evidence or {})
        if node in ev:
            out = np.zeros(node.cardinality)
            out[ev[node]] = 1.0
            return out
        beliefs = self._beliefs(ev)
        for i, cvars in enumerate(self._cvars):
            if node in cvars:
                axes = tuple(a for a, v in enumerate(cvars) if v is not node)
                lp = logsumexp(beliefs[i], axis=axes) if axes else beliefs[i]
                m = lp.max()
                if not np.isfinite(m):
                    raise ValueError(
                        "evidence has probability zero under this network")
                p = np.exp(lp - m)
                return p / p.sum()
        raise ValueError(f"{node!r} is not a node of this network")

    def prob(self, node: "Node", state: int,
             evidence: Optional[dict] = None) -> float:
        """`P(node = state | evidence)`."""
        return float(self.marginal(node, evidence)[state])

    def marginals(self, evidence: Optional[dict] = None) -> dict:
        """Every node's marginal from one propagation."""
        ev = dict(evidence or {})
        self._beliefs(ev)
        return {n: self.marginal(n, ev) for n in self.network.nodes}

    def __repr__(self) -> str:
        return (f"JunctionTreeSolver(cliques={len(self.cliques)}, "
                f"width={self.width})")
