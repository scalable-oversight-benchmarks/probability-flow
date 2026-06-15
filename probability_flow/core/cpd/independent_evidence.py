"""The default CPD: inputs are uncorrelated sources of evidence.

    logit P(node=1 | inputs) = logit(prior) + sum_{active i} log(LR_i)

Adding weights of evidence (log-LRs) is exactly Bayes for combining independent
likelihood ratios. Binary node and binary inputs only; for anything else use a
TabularCPD. Built up incrementally as `Node.add_input(x, lr=...)` is called.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Mapping

import numpy as np

from .._logmath import log_sigmoid, logit, normalize
from .base import CPD, PendingWeightError
from .tabular import TabularCPD

if TYPE_CHECKING:
    from ..node import Node


def _rebin(s: np.ndarray, wts: np.ndarray, n_buckets: int):
    """Merge a weighted set of score values onto at most `n_buckets` bins,
    keeping each bin's total weight and weighted-mean position (so the zeroth and
    first moments are preserved per bin)."""
    lo, hi = float(s.min()), float(s.max())
    if hi - lo < 1e-12:
        return np.array([lo]), np.array([float(wts.sum())])
    edges = np.linspace(lo, hi, n_buckets + 1)
    idx = np.clip(np.digitize(s, edges) - 1, 0, n_buckets - 1)
    bw = np.zeros(n_buckets)
    bs = np.zeros(n_buckets)
    np.add.at(bw, idx, wts)
    np.add.at(bs, idx, wts * s)
    keep = bw > 0
    return bs[keep] / bw[keep], bw[keep]


def _score_dist(beta: float, w: np.ndarray, p1: np.ndarray, n_buckets: int):
    """Distribution of the score S = beta + sum_i X_i w_i with X_i ~ Bernoulli(p1_i),
    as (values, weights). Inputs are folded in one at a time and the support is
    capped at `n_buckets` (an exact convolution would otherwise double each step)."""
    s = np.array([float(beta)])
    wts = np.array([1.0])
    for wi, pi in zip(w, p1):
        s = np.concatenate([s, s + wi])
        wts = np.concatenate([wts * (1.0 - pi), wts * pi])
        if s.size > n_buckets:
            s, wts = _rebin(s, wts, n_buckets)
    return s, wts


class IndependentEvidenceCPD(CPD):
    def __init__(self, node: "Node"):
        self.node = node
        self._inputs: list["Node"] = []
        self._lrs: list[float | None] = []

    @property
    def inputs(self) -> tuple["Node", ...]:
        return tuple(self._inputs)

    @property
    def lrs(self) -> tuple[float | None, ...]:
        return tuple(self._lrs)

    def add_term(self, input_node: "Node", lr=None) -> None:
        if self.node.cardinality != 2:
            raise ValueError(
                "IndependentEvidenceCPD requires a binary node; "
                f"{self.node!r} has cardinality {self.node.cardinality}"
            )
        if input_node.cardinality != 2:
            raise ValueError("IndependentEvidenceCPD requires binary inputs")
        if lr is not None and lr <= 0:
            raise ValueError("lr must be > 0")
        self._inputs.append(input_node)
        self._lrs.append(None if lr is None else float(lr))

    def _score_tensor(self) -> np.ndarray:
        """The log-odds score table `score[s_1,...,s_k] = logit(prior) + sum_i s_i log(lr_i)`,
        shape `(2,)*k`. Subclasses extend it (e.g. `CorrelatedEvidenceCPD` adds the
        pairwise `J_ij s_i s_j` couplings). Raises `PendingWeightError` if any
        weight is still unassigned."""
        for inp, lr in zip(self._inputs, self._lrs):
            if lr is None:
                raise PendingWeightError(
                    f"input {inp!r} of {self.node!r} has no lr; pass "
                    "add_input(..., lr=...) (use lr=1.0 for a deliberately neutral edge)"
                )
        k = len(self._inputs)
        # score[s_1, ..., s_k] = bias + sum_i s_i * log(lr_i), vectorized.
        score = np.full((2,) * k, float(logit(self.node.prior)))
        for axis, lr in enumerate(self._lrs):
            idx = [slice(None)] * k
            idx[axis] = 1
            score[tuple(idx)] += np.log(lr)
        return score

    def as_tabular(self) -> TabularCPD:
        if self.node.cardinality != 2:
            raise ValueError("IndependentEvidenceCPD requires a binary node")
        score = self._score_tensor()
        log_p1 = log_sigmoid(score)    # log sigmoid(score)
        log_p0 = log_sigmoid(-score)   # log (1 - sigmoid(score))
        log_table = np.stack([log_p0, log_p1], axis=-1)
        return TabularCPD(self.node, tuple(self._inputs), log_table=log_table)

    # -- O(k) messages: exact for small fan-in, bucketed above a threshold ----
    #
    # The node's probability is a sigmoid of a sum, which does not factorize, so
    # there is no exact linear message (see docs/fast_messages.md). At or below
    # MSG_EXACT_MAX inputs the exact dense message is cheap and used directly;
    # above it the score distribution is approximated with a capped histogram.
    MSG_EXACT_MAX = 12
    MSG_BUCKETS = 256

    def _weights(self) -> np.ndarray:
        return np.array([np.log(lr) for lr in self._lrs])

    def message_to_output(self, input_msgs: Mapping["Node", np.ndarray]) -> np.ndarray:
        if len(self._inputs) <= self.MSG_EXACT_MAX:
            return super().message_to_output(input_msgs)
        beta = float(logit(self.node.prior))
        w = self._weights()
        p1 = np.array([float(np.exp(np.asarray(input_msgs[inp], dtype=float))[1])
                       for inp in self._inputs])
        s, wts = _score_dist(beta, w, p1, self.MSG_BUCKETS)
        p_node1 = float(np.sum(wts * np.exp(log_sigmoid(s))))
        with np.errstate(divide="ignore"):
            return normalize(np.log(np.array([1.0 - p_node1, p_node1])))

    def message_to_input(
        self,
        target_input: "Node",
        other_msgs: Mapping["Node", np.ndarray],
        output_msg: np.ndarray,
    ) -> np.ndarray:
        if len(self._inputs) <= self.MSG_EXACT_MAX:
            return super().message_to_input(target_input, other_msgs, output_msg)
        beta = float(logit(self.node.prior))
        t = self._inputs.index(target_input)
        w_t = float(np.log(self._lrs[t]))
        # leave-one-out score distribution (every input except the target)
        w_other, p1_other = [], []
        for j, inp in enumerate(self._inputs):
            if inp is target_input:
                continue
            w_other.append(float(np.log(self._lrs[j])))
            p1_other.append(float(np.exp(np.asarray(other_msgs[inp], dtype=float))[1]))
        s, wts = _score_dist(beta, np.array(w_other), np.array(p1_other), self.MSG_BUCKETS)
        g0 = float(np.sum(wts * np.exp(log_sigmoid(s))))          # node off branch
        g1 = float(np.sum(wts * np.exp(log_sigmoid(s + w_t))))    # node on branch
        out = np.exp(np.asarray(output_msg, dtype=float))
        nu0 = out[0] + (out[1] - out[0]) * g0
        nu1 = out[0] + (out[1] - out[0]) * g1
        with np.errstate(divide="ignore"):
            return normalize(np.log(np.array([nu0, nu1])))
