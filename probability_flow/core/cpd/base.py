"""The CPD contract.

A node's conditional distribution is a polymorphic object. The production
inference engine (later) talks to it ONLY through the `message_to_*` methods,
which structured CPDs implement without materializing a dense table.

`as_tabular()` returns the dense log-probability table. It is REFERENCE ONLY:
used by the exact solver and unit tests on small graphs, never on the production
path. This is the rule that keeps inference from blowing up at 2**k.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Mapping

import numpy as np

from .._logmath import logsumexp, normalize

if TYPE_CHECKING:
    from ..node import Node
    from .tabular import TabularCPD


class PendingWeightError(ValueError):
    """An edge exists but its weight (an LR, or a noisy activation) is not yet
    assigned, so the CPD cannot be made into a probability table. Subclasses
    `ValueError` so existing handlers still catch it; raised distinctly so
    `BayesianNetwork.from_nodes` can tell a *pending* network (one still being
    authored — topology drawn, weights TBD) from a genuinely malformed one."""


class CPD(ABC):
    node: "Node"  # the node this CPD is for

    @property
    @abstractmethod
    def inputs(self) -> tuple["Node", ...]:
        """Ordered inputs; table axis i corresponds to inputs[i]."""

    @abstractmethod
    def as_tabular(self) -> "TabularCPD":
        """Dense log-table reference. Exponential in #inputs; small graphs only."""

    # --- production interface (sum-product BP messages) --------------------
    #
    # A CPD is a factor over (node, inputs); messages are normalized log-vectors
    # over a single node's states. These default implementations are DENSE: they
    # marginalize the factor's `as_tabular()` table, so they are correct for any
    # CPD but cost O(2**k). Structured CPDs override them with O(k) math in M3;
    # the engine only ever calls these two methods, so it is unaffected.

    def message_to_output(self, input_msgs: Mapping["Node", np.ndarray]) -> np.ndarray:
        """Factor -> its own node. Combine the incoming input messages and
        marginalize the inputs out, leaving a distribution over the node."""
        table = self.as_tabular().log_table          # (*input_cards, node_card)
        inputs = self.inputs
        if not inputs:
            return normalize(table)                  # premise: just the prior
        acc = table
        for axis, inp in enumerate(inputs):
            m = np.asarray(input_msgs[inp], dtype=float)
            shape = [1] * table.ndim
            shape[axis] = m.shape[0]
            acc = acc + m.reshape(shape)
        out = logsumexp(acc, axis=tuple(range(len(inputs))))
        return normalize(out)

    def message_to_input(
        self,
        target_input: "Node",
        other_msgs: Mapping["Node", np.ndarray],
        output_msg: np.ndarray,
    ) -> np.ndarray:
        """Factor -> one input. Combine the node's message (`output_msg`) and the
        other inputs' messages, then marginalize everything except `target_input`."""
        table = self.as_tabular().log_table
        inputs = self.inputs
        target_axis = inputs.index(target_input)

        out = np.asarray(output_msg, dtype=float)
        acc = table + out.reshape([1] * (table.ndim - 1) + [out.shape[0]])
        for axis, inp in enumerate(inputs):
            if axis == target_axis:
                continue
            m = np.asarray(other_msgs[inp], dtype=float)
            shape = [1] * table.ndim
            shape[axis] = m.shape[0]
            acc = acc + m.reshape(shape)
        keep = target_axis
        reduce_axes = tuple(i for i in range(table.ndim) if i != keep)
        return normalize(logsumexp(acc, axis=reduce_axes))
