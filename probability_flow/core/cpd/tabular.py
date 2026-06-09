"""Arbitrary dense CPD. Inherently 2**k for k binary inputs; the fallback and
the reference behind `as_tabular()`."""
from __future__ import annotations

import itertools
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

    The table fully specifies `P(node | inputs)`, so `node.prior` is ignored
    (unlike `IndependentEvidenceCPD`, where `prior` is the log-odds bias).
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

    def __repr__(self) -> str:
        """A readable rendering of the table: one row per input combination,
        columns for each input's state then `P(node=j)`. (Reference-only object,
        so a verbose repr is fine; rows are elided past 64.)"""
        probs = np.exp(self._log_table)
        cond = (" | " + ", ".join(repr(i.name) for i in self._inputs)
                if self._inputs else "")
        title = f"TabularCPD  P({self.node.name!r}{cond})"

        headers = [i.name for i in self._inputs] + [
            f"P(={j})" for j in range(self.node.cardinality)
        ]
        combos = list(itertools.product(
            *[range(i.cardinality) for i in self._inputs]
        )) or [()]
        max_rows = 64
        body = []
        for combo in combos[:max_rows]:
            dist = np.atleast_1d(probs[combo] if combo else probs)
            body.append([str(c) for c in combo] + [f"{p:.4f}" for p in dist])

        widths = [max(len(headers[c]), *(len(r[c]) for r in body))
                  for c in range(len(headers))]
        segs = ["─" * (w + 2) for w in widths]

        def row(cells):
            inner = "│".join(f" {s.rjust(widths[c])} " for c, s in enumerate(cells))
            return f"│{inner}│"

        lines = [
            title,
            "╭" + "┬".join(segs) + "╮",
            row(headers),
            "├" + "┼".join(segs) + "┤",
            *(row(r) for r in body),
            "╰" + "┴".join(segs) + "╯",
        ]
        if len(combos) > max_rows:
            lines.append(f"... ({len(combos) - max_rows} more rows)")
        return "\n".join(lines)
