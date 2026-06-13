"""Noisy-OR gate: the effect fires if any present cause fires."""
from __future__ import annotations

from typing import TYPE_CHECKING, Mapping

import numpy as np

from .._logmath import normalize
from .base import CPD, PendingWeightError
from .tabular import TabularCPD

if TYPE_CHECKING:
    from ..node import Node


class NoisyOrCPD(CPD):
    """``P(node=1 | x) = 1 - (1 - leak) * prod_{i: x_i=1} (1 - activation_i)``.

    Each present cause independently fires the effect; ``activation_i`` (a.k.a.
    link probability / causal strength in the literature) is
    ``P(effect | only cause i present)``, and ``leak`` is
    ``P(effect=1 | all causes absent)``. Binary node and binary inputs.

    An incremental-builder CPD: declare with ``node.noisy_or(leak=...)`` then
    wire causes with ``add_input(cause, activation=...)``. ``node.prior`` is
    ignored (the table is fully determined by the activations and leak).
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
                f"NoisyOrCPD requires a binary node; {self.node!r} has "
                f"cardinality {self.node.cardinality}"
            )
        if input_node.cardinality != 2:
            raise ValueError("NoisyOrCPD requires binary inputs")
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
        # log P(node=0 | x) = log(1-leak) + sum_{i: x_i=1} log(1 - a_i)
        with np.errstate(divide="ignore"):
            log_p0 = np.full((2,) * k, float(np.log(1.0 - self.leak)))
            for axis, a in enumerate(self._activations):
                idx = [slice(None)] * k
                idx[axis] = 1
                log_p0[tuple(idx)] += np.log(1.0 - a)
            p1 = -np.expm1(log_p0)          # 1 - exp(log_p0), stable near 0
            log_p1 = np.log(p1)
        log_table = np.stack([log_p0, log_p1], axis=-1)
        return TabularCPD(self.node, tuple(self._inputs), log_table=log_table)

    # -- exact O(k) messages (the noisy-OR table factorizes over inputs) ------

    def message_to_output(self, input_msgs: Mapping["Node", np.ndarray]) -> np.ndarray:
        # nu(node=0) = (1-leak) * prod_i [ p_i(0) + (1-a_i) p_i(1) ];  nu(node=1) = 1 - nu(0).
        with np.errstate(divide="ignore"):
            log_nu0 = np.log(1.0 - self.leak)
            for inp, a in zip(self._inputs, self._activations):
                p = np.exp(np.asarray(input_msgs[inp], dtype=float))
                log_nu0 = log_nu0 + np.log(p[0] + (1.0 - a) * p[1])
            log_nu1 = np.log(-np.expm1(log_nu0))      # log(1 - nu0), stable
        return np.array([log_nu0, log_nu1])

    def message_to_input(
        self,
        target_input: "Node",
        other_msgs: Mapping["Node", np.ndarray],
        output_msg: np.ndarray,
    ) -> np.ndarray:
        t = self._inputs.index(target_input)
        out = np.exp(np.asarray(output_msg, dtype=float))      # [out(0), out(1)]
        # product over the OTHER inputs of [ p_i(0) + (1-a_i) p_i(1) ]
        p_excl = 1.0
        for inp, a in zip(self._inputs, self._activations):
            if inp is target_input:
                continue
            p = np.exp(np.asarray(other_msgs[inp], dtype=float))
            p_excl = p_excl * (p[0] + (1.0 - a) * p[1])
        base = (1.0 - self.leak) * p_excl
        nu0 = out[1] + (out[0] - out[1]) * base
        nu1 = out[1] + (out[0] - out[1]) * base * (1.0 - self._activations[t])
        with np.errstate(divide="ignore"):
            return normalize(np.log(np.array([nu0, nu1])))
