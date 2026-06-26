"""Correlated evidence: independent-evidence with pairwise couplings.

The default `IndependentEvidenceCPD` treats inputs as conditionally independent
sources, so their weights of evidence add:

    logit P(node=1 | s) = logit(prior) + sum_i s_i * log(lr_i)        (fields only)

That double-counts *redundant* inputs (two reports of one fact, two clues from a
shared cause). This CPD adds pairwise couplings — the full pairwise Ising energy
on the input "sites":

    logit P(node=1 | s) = logit(prior) + sum_i s_i log(lr_i)
                          + sum_{(i,j)} J_ij s_i s_j                  (+ couplings)

A negative `J_ij` makes two inputs *sub-additive* when both fire (redundancy); a
positive one makes them synergistic. The coupling lives entirely inside this one
CPD factor, so it adds no edge to the factor graph and no loop to the solver, and
because the score is fed through a sigmoid the table is a valid distribution for
*any* real `J` (no coherence/Fréchet constraint).

`J` is the engine-native quantity. A caller that has a correlation or a pair of
conditional probabilities is responsible for the inverse map to `J`.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Mapping

import numpy as np

from .._logmath import log_sigmoid, logit, normalize
from .base import CPD, PendingWeightError
from .independent_evidence import IndependentEvidenceCPD, _rebin

if TYPE_CHECKING:
    from ..node import Node


# -- O(k) message machinery: fold coupled components as exact blocks ----------
#
# The independent message folds the score one input at a time (docs/fast_messages).
# With couplings the J_ij cross-terms break that, so instead we partition inputs
# into connected components of the coupling graph and fold whole components: each
# component's score sub-distribution is enumerated EXACTLY over its 2^|C| states
# (fields + internal couplings), and components — sharing no variables — combine
# as independent blocks. Isolated inputs are size-1 components, so a graph with no
# couplings reduces to the independent fold bit-for-bit.


def _components_over(
    indices: list[int], couplings: dict
) -> list[tuple[list[int], list[tuple[int, int, float]]]]:
    """Partition `indices` into connected components under the coupling edges that
    fall within `indices`. Returns [(members, internal_edges)], members as the
    original input positions, internal_edges as (i, j, J)."""
    idxset = set(indices)
    pos = {x: p for p, x in enumerate(indices)}
    parent = list(range(len(indices)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    edges = [(i, j, float(J)) for (i, j), J in couplings.items() if i in idxset and j in idxset]
    for i, j, _J in edges:
        parent[find(pos[i])] = find(pos[j])

    groups: dict[int, list[int]] = {}
    for x in indices:
        groups.setdefault(find(pos[x]), []).append(x)

    comps = []
    for members in groups.values():
        mset = set(members)
        internal = [(i, j, J) for (i, j, J) in edges if i in mset and j in mset]
        comps.append((members, internal))
    return comps


def _block_dist(members: list[int], edges: list[tuple[int, int, float]],
                lin_w: np.ndarray, p1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact (values, weights) over the 2^|members| joint states of one component:
    value = Σ_m lin_w[m]·s_m + Σ_(i,j,J) J·s_i·s_j; weight = Π_m Bernoulli(p1[m])."""
    c = len(members)
    vals = np.zeros(2 ** c)
    wts = np.ones(2 ** c)
    for mask in range(2 ** c):
        state = {m: (mask >> b) & 1 for b, m in enumerate(members)}
        v = sum(lin_w[m] * s for m, s in state.items())
        w = 1.0
        for m, s in state.items():
            w *= p1[m] if s else (1.0 - p1[m])
        for i, j, J in edges:
            v += J * state[i] * state[j]
        vals[mask] = v
        wts[mask] = w
    return vals, wts


def _fold(base: float, blocks: list[tuple[np.ndarray, np.ndarray]], n_buckets: int):
    """Convolve independent block sub-distributions onto a histogram capped at
    `n_buckets`, starting from the constant `base` (the bias)."""
    s = np.array([float(base)])
    wts = np.array([1.0])
    for bv, bw in blocks:
        s = (s[:, None] + bv[None, :]).ravel()
        wts = (wts[:, None] * bw[None, :]).ravel()
        if s.size > n_buckets:
            s, wts = _rebin(s, wts, n_buckets)
    return s, wts


class CorrelatedEvidenceCPD(IndependentEvidenceCPD):
    """`IndependentEvidenceCPD` plus pairwise input couplings. With no couplings
    it is identical to its parent (and `as_tabular` / messages agree to machine
    precision), so it is a strict generalization."""

    def __init__(self, node: "Node"):
        super().__init__(node)
        # (i, j) input-index pair with i < j  ->  coupling J (None until assigned)
        self._couplings: dict[tuple[int, int], float | None] = {}

    @classmethod
    def from_independent(cls, ind: IndependentEvidenceCPD) -> "CorrelatedEvidenceCPD":
        """Upgrade an existing independent-evidence CPD in place, preserving its
        inputs and lrs, so a node authored with `add_input(..., lr=...)` can gain
        a coupling without rebuilding."""
        cpd = cls(ind.node)
        cpd._inputs = list(ind._inputs)
        cpd._lrs = list(ind._lrs)
        return cpd

    @property
    def couplings(self) -> dict[tuple["Node", "Node"], float | None]:
        """Couplings keyed by the (input, input) node pair (insertion order)."""
        return {
            (self._inputs[i], self._inputs[j]): J
            for (i, j), J in self._couplings.items()
        }

    def add_coupling(self, input_a: "Node", input_b: "Node", coupling: float | None = None) -> None:
        """Couple two of this node's inputs. `coupling` may be left `None` to
        declare the pair before its strength is chosen (mirrors `lr=None`)."""
        try:
            i, j = self._inputs.index(input_a), self._inputs.index(input_b)
        except ValueError:
            raise ValueError(
                "both endpoints of a coupling must already be inputs of "
                f"{self.node!r}; add_input them first"
            ) from None
        if i == j:
            raise ValueError("cannot couple an input with itself")
        key = (min(i, j), max(i, j))
        if key in self._couplings:
            raise ValueError(
                f"{input_a.name!r} and {input_b.name!r} are already coupled on "
                f"{self.node!r}"
            )
        self._couplings[key] = None if coupling is None else float(coupling)

    def _score_tensor(self) -> np.ndarray:
        score = super()._score_tensor()  # fields (validates lr pending), shape (2,)*k
        k = len(self._inputs)
        for (i, j), J in self._couplings.items():
            if J is None:
                raise PendingWeightError(
                    f"coupling between {self._inputs[i]!r} and {self._inputs[j]!r} "
                    f"on {self.node!r} has no value; pass correlate(..., coupling=...)"
                )
            idx = [slice(None)] * k
            idx[i] = 1
            idx[j] = 1
            score[tuple(idx)] += J          # J s_i s_j, nonzero only where both = 1
        return score

    # -- O(k) messages: exact dense below the fan-in threshold, cluster-fold above
    #
    # Below MSG_EXACT_MAX the dense base message (marginalizing as_tabular, which
    # includes the couplings) is cheap and exact. Above it we fold coupled
    # components as exact blocks (see the module helpers): O(k + Σ_C 2^|C|), exact
    # within each component, the same capped-histogram approximation as the
    # independent CPD across components. With no couplings every component is a
    # singleton and this is the parent's `_score_dist` exactly.

    def _p1(self, msgs: Mapping["Node", np.ndarray], skip: "Node | None" = None) -> np.ndarray:
        return np.array([
            0.0 if inp is skip else float(np.exp(np.asarray(msgs[inp], dtype=float))[1])
            for inp in self._inputs
        ])

    def message_to_output(self, input_msgs: Mapping["Node", np.ndarray]) -> np.ndarray:
        k = len(self._inputs)
        if k <= self.MSG_EXACT_MAX:
            return CPD.message_to_output(self, input_msgs)
        beta = float(logit(self.node.prior))
        w = self._weights()
        p1 = self._p1(input_msgs)
        comps = _components_over(list(range(k)), dict(self._couplings))
        blocks = [_block_dist(m, e, w, p1) for m, e in comps]
        s, wts = _fold(beta, blocks, self.MSG_BUCKETS)
        p_node1 = float(np.sum(wts * np.exp(log_sigmoid(s))))
        with np.errstate(divide="ignore"):
            return normalize(np.log(np.array([1.0 - p_node1, p_node1])))

    def message_to_input(
        self,
        target_input: "Node",
        other_msgs: Mapping["Node", np.ndarray],
        output_msg: np.ndarray,
    ) -> np.ndarray:
        k = len(self._inputs)
        if k <= self.MSG_EXACT_MAX:
            return CPD.message_to_input(self, target_input, other_msgs, output_msg)
        beta = float(logit(self.node.prior))
        t = self._inputs.index(target_input)
        w = self._weights()
        p1 = self._p1(other_msgs, skip=target_input)
        rest = [i for i in range(k) if i != t]
        rest_couplings = {(i, j): J for (i, j), J in self._couplings.items() if t not in (i, j)}
        nbr = {}  # input position coupled to t -> J (the bonus when t is on)
        for (i, j), J in self._couplings.items():
            if i == t:
                nbr[j] = J
            elif j == t:
                nbr[i] = J

        g = {}
        for st in (0, 1):
            lin_w = w.copy()
            if st == 1:
                for j, J in nbr.items():
                    lin_w[j] += J                 # t's couplings become linear bonuses
            comps = _components_over(rest, rest_couplings)
            blocks = [_block_dist(m, e, lin_w, p1) for m, e in comps]
            s, wts = _fold(beta + w[t] * st, blocks, self.MSG_BUCKETS)
            g[st] = float(np.sum(wts * np.exp(log_sigmoid(s))))

        out = np.exp(np.asarray(output_msg, dtype=float))
        nu0 = out[0] + (out[1] - out[0]) * g[0]
        nu1 = out[0] + (out[1] - out[0]) * g[1]
        with np.errstate(divide="ignore"):
            return normalize(np.log(np.array([nu0, nu1])))
