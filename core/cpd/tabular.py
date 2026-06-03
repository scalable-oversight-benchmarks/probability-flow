"""Arbitrary dense CPD. Inherently 2**k for k binary inputs; the fallback and
the reference behind `as_tabular()`."""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np

from .._logmath import logsumexp
from .base import CPD

if TYPE_CHECKING:
    from ..node import Node


class TabularCPD(CPD):
    """P(node | inputs) as a dense table.

    Stored in log-space with shape (*input_cardinalities, node_cardinality); the
    last axis is the node and normalizes (logsumexp over it == 0).

    Construct with either probabilities (`table=`) or log-probabilities
    (`log_table=`). Probabilities are the ergonomic hand-built form.
    """

    def __init__(
        self,
        node: "Node",
        inputs: Sequence["Node"],
        table=None,
        *,
        log_table=None,
    ):
        self.node = node
        self._inputs = tuple(inputs)
        expected = tuple(i.cardinality for i in self._inputs) + (node.cardinality,)

        if (table is None) == (log_table is None):
            raise ValueError("provide exactly one of `table` or `log_table`")

        if table is not None:
            arr = np.asarray(table, dtype=float)
            if arr.shape != expected:
                raise ValueError(f"table shape {arr.shape} != expected {expected}")
            if not np.allclose(arr.sum(axis=-1), 1.0):
                raise ValueError("each row (last axis) must sum to 1")
            with np.errstate(divide="ignore"):
                self._log_table = np.log(arr)
        else:
            arr = np.asarray(log_table, dtype=float)
            if arr.shape != expected:
                raise ValueError(f"log_table shape {arr.shape} != expected {expected}")
            if not np.allclose(logsumexp(arr, axis=-1), 0.0, atol=1e-8):
                raise ValueError("each row (last axis) must normalize (logsumexp == 0)")
            self._log_table = arr

    @property
    def inputs(self) -> tuple["Node", ...]:
        return self._inputs

    @property
    def log_table(self) -> np.ndarray:
        return self._log_table

    def as_tabular(self) -> "TabularCPD":
        return self
