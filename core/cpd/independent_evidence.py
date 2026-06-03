"""The default CPD: inputs are uncorrelated sources of evidence.

    logit P(node=1 | inputs) = logit(prior) + sum_{active i} log(LR_i)

Adding weights of evidence (log-LRs) is exactly Bayes for combining independent
likelihood ratios. Binary node and binary inputs only; for anything else use a
TabularCPD. Built up incrementally as `Node.add_input(x, lr=...)` is called.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .._logmath import logit
from .base import CPD
from .tabular import TabularCPD

if TYPE_CHECKING:
    from ..node import Node


class IndependentEvidenceCPD(CPD):
    def __init__(self, node: "Node"):
        self.node = node
        self._inputs: list["Node"] = []
        self._lrs: list[float] = []

    @property
    def inputs(self) -> tuple["Node", ...]:
        return tuple(self._inputs)

    @property
    def lrs(self) -> tuple[float, ...]:
        return tuple(self._lrs)

    def add_term(self, input_node: "Node", lr: float) -> None:
        if input_node.cardinality != 2:
            raise ValueError("IndependentEvidenceCPD requires binary inputs")
        if lr <= 0:
            raise ValueError("lr must be > 0")
        self._inputs.append(input_node)
        self._lrs.append(float(lr))

    def as_tabular(self) -> TabularCPD:
        if self.node.cardinality != 2:
            raise ValueError("IndependentEvidenceCPD requires a binary node")
        k = len(self._inputs)
        bias = logit(self.node.prior)

        # score[s_1, ..., s_k] = bias + sum_i s_i * log(lr_i), vectorized.
        score = np.full((2,) * k, float(bias))
        for axis, lr in enumerate(self._lrs):
            idx = [slice(None)] * k
            idx[axis] = 1
            score[tuple(idx)] += np.log(lr)

        log_p1 = -np.logaddexp(0.0, -score)  # log sigmoid(score)
        log_p0 = -np.logaddexp(0.0, score)   # log (1 - sigmoid(score))
        log_table = np.stack([log_p0, log_p1], axis=-1)
        return TabularCPD(self.node, tuple(self._inputs), log_table=log_table)
