"""Loopy belief propagation (sum-product) over a compiled network.

The production inference engine. It treats each node's CPD as a factor over
(node, inputs) and passes messages on the factor graph, talking to CPDs ONLY
through the message contract (`message_to_output` / `message_to_input`). Exact on
polytrees (it converges to the true marginals); on graphs with loops it iterates
to a fixed point that approximates them, and is validated against `ExactSolver`.

A factor is identified by its output node (each node has exactly one CPD). The
variables touching factor `f` are its output node and that node's inputs; the
factors touching variable `v` are `v`'s own factor plus the factors of every
node `v` feeds into.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Mapping, Optional

import numpy as np

from .._logmath import normalize
from ..network import require_evidence, require_network
from .message import uniform

if TYPE_CHECKING:
    from ..cpd.base import CPD
    from ..network import BayesianNetwork
    from ..node import Node


class LoopySolver:
    """Sum-product belief propagation, with the same query surface as
    `ExactSolver`: `marginal(node, evidence=...)` and `prob(...)`.

    `max_iters` / `tol` bound the iteration (convergence is measured as the
    largest change in any belief between sweeps); `damping` in [0, 1) blends each
    new message with the previous one, which can tame oscillation on loopy graphs.
    Results are cached per evidence set, so iterating over many `marginal` calls
    runs propagation once.
    """

    def __init__(
        self,
        network: "BayesianNetwork",
        *,
        max_iters: int = 200,
        tol: float = 1e-10,
        damping: float = 0.0,
    ):
        if not 0.0 <= damping < 1.0:
            raise ValueError("damping must be in [0, 1)")
        network = require_network(network)
        network.require_complete()
        self.network = network
        self.max_iters = max_iters
        self.tol = tol
        self.damping = damping

        nodes = network.nodes
        self._nodes = nodes
        self._cards = {n: n.cardinality for n in nodes}

        # Hold each node's source distribution and ask it for messages through the
        # contract. Structured distributions answer in O(k); an arbitrary
        # TabularCPD falls back to the dense default (which reads its own stored
        # table, no recompute). The compiled network already references these
        # nodes, so this adds no coupling beyond what compile() established.
        self._factor: dict["Node", "CPD"] = {}
        self._inputs: dict["Node", tuple["Node", ...]] = {}
        for n in nodes:
            c = network.compiled_cpd(n)
            self._factor[n] = c.cpd
            self._inputs[n] = tuple(c.inputs)

        # The factors touching variable v: its own factor (n == v) plus every
        # factor whose inputs include v.
        self._factors_of: dict["Node", list["Node"]] = {n: [n] for n in nodes}
        for n in nodes:
            for i in self._inputs[n]:
                self._factors_of[i].append(n)

        self._cache: dict[frozenset, dict["Node", np.ndarray]] = {}
        self.last_iters = 0
        self.last_converged = False

    # -- public query surface (mirrors ExactSolver) -------------------------

    def marginals(
        self, evidence: Optional[Mapping["Node", int]] = None
    ) -> dict["Node", np.ndarray]:
        """All node beliefs under `evidence`, as normalized probability vectors."""
        key = frozenset((evidence or {}).items())
        if key not in self._cache:
            require_evidence(self.network, evidence)
            self._cache[key] = self._run(dict(evidence or {}))
        return self._cache[key]

    def marginal(
        self, node: "Node", evidence: Optional[Mapping["Node", int]] = None
    ) -> np.ndarray:
        """P(node | evidence) as a normalized vector over the node's states."""
        return self.marginals(evidence)[node]

    def prob(
        self,
        node: "Node",
        state: int = 1,
        evidence: Optional[Mapping["Node", int]] = None,
    ) -> float:
        """Scalar P(node = state | evidence)."""
        return float(self.marginal(node, evidence)[state])

    # -- the propagation itself ---------------------------------------------

    def _run(self, evidence: Mapping["Node", int]) -> dict["Node", np.ndarray]:
        # log-space arithmetic legitimately produces -inf (log 0); under
        # contradictory evidence a whole message can be -inf, which surfaces as
        # NaN beliefs (caught below) — neither warrants a numpy warning.
        with np.errstate(divide="ignore", invalid="ignore"):
            return self._sweeps(evidence)

    def _sweeps(self, evidence: Mapping["Node", int]) -> dict["Node", np.ndarray]:
        nodes = self._nodes

        # Evidence enters as a per-variable unary term: a delta at the observed
        # state, otherwise flat. It is added wherever v's incoming messages are
        # summed (both variable->factor messages and the final belief).
        ev_term: dict["Node", np.ndarray] = {}
        for v in nodes:
            card = self._cards[v]
            if v in evidence:
                t = np.full(card, -np.inf)
                t[evidence[v]] = 0.0
            else:
                t = np.zeros(card)
            ev_term[v] = t

        # factor->variable and variable->factor messages, keyed by (factor, var)
        # and (var, factor); factors are identified by their output node.
        m_fv: dict[tuple["Node", "Node"], np.ndarray] = {}
        m_vf: dict[tuple["Node", "Node"], np.ndarray] = {}
        for v in nodes:
            for f in self._factors_of[v]:
                m_fv[(f, v)] = uniform(self._cards[v])
                m_vf[(v, f)] = uniform(self._cards[v])

        beliefs = {v: np.exp(normalize(ev_term[v])) for v in nodes}

        for sweep in range(1, self.max_iters + 1):
            # 1. variable -> factor: sum incoming factor messages except f's own.
            for v in nodes:
                fs = self._factors_of[v]
                for f in fs:
                    acc = ev_term[v].copy()
                    for g in fs:
                        if g is f:
                            continue
                        acc = acc + m_fv[(g, v)]
                    m_vf[(v, f)] = normalize(acc)

            # 2. factor -> variable, via the CPD message contract.
            new_fv: dict[tuple["Node", "Node"], np.ndarray] = {}
            for f in nodes:
                cpd = self._factor[f]
                ins = self._inputs[f]
                in_msgs = {i: m_vf[(i, f)] for i in ins}
                out_msg = cpd.message_to_output(in_msgs)          # f -> its node
                new_fv[(f, f)] = out_msg
                node_to_factor = m_vf[(f, f)]                     # node -> factor f
                for a in ins:
                    others = {i: m_vf[(i, f)] for i in ins if i is not a}
                    new_fv[(f, a)] = cpd.message_to_input(a, others, node_to_factor)

            if self.damping > 0.0:
                d = self.damping
                for k, v in new_fv.items():
                    new_fv[k] = normalize((1.0 - d) * v + d * m_fv[k])
            m_fv = new_fv

            # 3. beliefs and convergence (largest change in any belief).
            new_beliefs = {}
            delta = 0.0
            for v in nodes:
                acc = ev_term[v].copy()
                for f in self._factors_of[v]:
                    acc = acc + m_fv[(f, v)]
                b = np.exp(normalize(acc))
                if not np.all(np.isfinite(b)):
                    # every state of v ruled out: the evidence is contradictory.
                    # Raise (matching ExactSolver) instead of returning NaN beliefs.
                    raise ValueError("evidence has zero probability")
                new_beliefs[v] = b
                delta = max(delta, float(np.max(np.abs(b - beliefs[v]))))
            beliefs = new_beliefs

            if delta < self.tol:
                self.last_converged = True
                self.last_iters = sweep
                return beliefs

        self.last_converged = False
        self.last_iters = self.max_iters
        return beliefs
