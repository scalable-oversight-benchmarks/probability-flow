"""Exact inference by brute-force joint enumeration.

The ground-truth solver: obviously correct, exponential in the number of nodes,
for small graphs only. Specialized CPDs and (later) loopy BP are validated
against this. Supports conditioning on `evidence` so tests can exercise
colliders and explaining-away.
"""
from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Mapping, Optional

import numpy as np

from ._logmath import logsumexp
from .network import require_evidence, require_network

if TYPE_CHECKING:
    from .network import BayesianNetwork
    from .node import Node


class ExactSolver:
    def __init__(self, network: "BayesianNetwork"):
        network = require_network(network)
        network.require_complete()
        self.network = network

    def marginal(
        self,
        node: "Node",
        evidence: Optional[Mapping["Node", int]] = None,
    ) -> np.ndarray:
        """P(node | evidence) as a normalized vector over the node's states."""
        bn = self.network
        nodes = bn.nodes
        index = bn.index
        evidence = dict(evidence or {})
        require_evidence(bn, evidence)

        cards = [n.cardinality for n in nodes]
        comp = [bn.compiled_cpd(n) for n in nodes]
        comp_input_pos = [[index[i] for i in c.inputs] for c in comp]
        node_pos = [index[n] for n in nodes]
        q_pos = index[node]

        log_acc = np.full(node.cardinality, -np.inf)
        for assignment in itertools.product(*(range(c) for c in cards)):
            if any(assignment[index[en]] != ev for en, ev in evidence.items()):
                continue
            lp = 0.0
            for ni in range(len(nodes)):
                in_states = tuple(assignment[p] for p in comp_input_pos[ni])
                lp += comp[ni].log_table[in_states + (assignment[node_pos[ni]],)]
            qs = assignment[q_pos]
            log_acc[qs] = np.logaddexp(log_acc[qs], lp)

        with np.errstate(divide="ignore"):     # log 0 = -inf is the signal here
            total = logsumexp(log_acc)
        if not np.isfinite(total):
            raise ValueError("evidence has zero probability")
        return np.exp(log_acc - total)

    def prob(
        self,
        node: "Node",
        state: int = 1,
        evidence: Optional[Mapping["Node", int]] = None,
    ) -> float:
        """Scalar P(node = state | evidence)."""
        return float(self.marginal(node, evidence)[state])
