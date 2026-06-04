"""Noisy-AND gate (native conjunction). See docs/noisy_and.md for the choice
of this form over the De Morgan dual."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .base import CPD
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
                raise ValueError(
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
