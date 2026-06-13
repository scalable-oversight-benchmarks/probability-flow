"""Noisy-AND gate (native conjunction). See docs/noisy_and.md for the choice
of this form over the De Morgan dual."""
from __future__ import annotations

from typing import TYPE_CHECKING, Mapping

import numpy as np

from .._logmath import normalize
from .base import CPD, PendingWeightError
from .tabular import TabularCPD

if TYPE_CHECKING:
    from ..node import Node


class NoisyAndCPD(CPD):
    """Native (conjunctive) noisy-AND.

    The effect requires **all** conditions present; each present condition
    independently succeeds with probability ``activation_i``; any absent
    condition turns the effect off::

        P(node=1 | x) = (1 - leak) * prod_i activation_i   if every x_i = 1
                      = 0                                   if any x_i = 0

    ``leak`` is a global *inhibitor* (dual to noisy-OR's producer-leak): the
    effect can fail even when every condition holds, so
    ``P(node=1 | all present) = (1 - leak) * prod(activations)``. Binary node
    and binary inputs.

    An incremental-builder CPD: declare with ``node.noisy_and(leak=...)`` then
    wire conditions with ``add_input(cond, activation=...)``. ``node.prior`` is
    ignored.
    """

    def __init__(self, node: "Node", leak: float = 0.0):
        if not 0.0 <= leak <= 1.0:
            raise ValueError("leak must be a probability in [0, 1]")
        self.node = node
        self.leak = float(leak)
        self._inputs: list["Node"] = []
        self._activations: list[float | None] = []

    @property
    def inputs(self) -> tuple["Node", ...]:
        return tuple(self._inputs)

    @property
    def activations(self) -> tuple[float | None, ...]:
        return tuple(self._activations)

    def add_term(self, input_node: "Node", activation=None) -> None:
        if self.node.cardinality != 2:
            raise ValueError(
                f"NoisyAndCPD requires a binary node; {self.node!r} has "
                f"cardinality {self.node.cardinality}"
            )
        if input_node.cardinality != 2:
            raise ValueError("NoisyAndCPD requires binary inputs")
        if activation is not None and not 0.0 <= activation <= 1.0:
            raise ValueError("activation must be a probability in [0, 1]")
        self._inputs.append(input_node)
        self._activations.append(None if activation is None else float(activation))

    def as_tabular(self) -> TabularCPD:
        for inp, a in zip(self._inputs, self._activations):
            if a is None:
                raise PendingWeightError(
                    f"input {inp!r} of {self.node!r} has no activation; pass "
                    "add_input(..., activation=...)"
                )
        k = len(self._inputs)
        # P(node=1 | x) is nonzero only when every condition is present.
        p1 = np.zeros((2,) * k)
        p1[(1,) * k] = (1.0 - self.leak) * float(np.prod(self._activations))
        p0 = 1.0 - p1
        with np.errstate(divide="ignore"):
            log_table = np.stack([np.log(p0), np.log(p1)], axis=-1)
        return TabularCPD(self.node, tuple(self._inputs), log_table=log_table)

    # -- exact O(k) messages (the effect fires only in the all-present corner) -

    def message_to_output(self, input_msgs: Mapping["Node", np.ndarray]) -> np.ndarray:
        # nu(node=1) = (1-leak) * prod_i [ a_i * p_i(1) ];  nu(node=0) = 1 - nu(1).
        with np.errstate(divide="ignore"):
            log_nu1 = np.log(1.0 - self.leak)
            for inp, a in zip(self._inputs, self._activations):
                p = np.exp(np.asarray(input_msgs[inp], dtype=float))
                log_nu1 = log_nu1 + np.log(a * p[1])
            log_nu0 = np.log(-np.expm1(log_nu1))      # log(1 - nu1), stable
        return np.array([log_nu0, log_nu1])

    def message_to_input(
        self,
        target_input: "Node",
        other_msgs: Mapping["Node", np.ndarray],
        output_msg: np.ndarray,
    ) -> np.ndarray:
        t = self._inputs.index(target_input)
        out = np.exp(np.asarray(output_msg, dtype=float))      # [out(0), out(1)]
        # product over the OTHER inputs of [ a_i * p_i(1) ]
        q_excl = 1.0
        for inp, a in zip(self._inputs, self._activations):
            if inp is target_input:
                continue
            p = np.exp(np.asarray(other_msgs[inp], dtype=float))
            q_excl = q_excl * (a * p[1])
        gain = (1.0 - self.leak) * self._activations[t] * q_excl
        nu0 = out[0]
        nu1 = out[0] + (out[1] - out[0]) * gain
        with np.errstate(divide="ignore"):
            return normalize(np.log(np.array([nu0, nu1])))
