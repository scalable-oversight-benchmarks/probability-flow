"""The CPD contract.

A node's conditional distribution is a polymorphic object. The production
inference engine (later) talks to it ONLY through the `message_to_*` methods,
which structured CPDs implement without materializing a dense table.

`as_tabular()` returns the dense log-probability table. It is REFERENCE ONLY:
used by the exact oracle and unit tests on small graphs, never on the production
path. This is the rule that keeps inference from blowing up at 2**k.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..node import Node
    from .tabular import TabularCPD


class CPD(ABC):
    node: "Node"  # the node this CPD is for

    @property
    @abstractmethod
    def inputs(self) -> tuple["Node", ...]:
        """Ordered inputs; table axis i corresponds to inputs[i]."""

    @abstractmethod
    def as_tabular(self) -> "TabularCPD":
        """Dense log-table reference. Exponential in #inputs; small graphs only."""

    # --- production interface (lands in M2) --------------------------------
    def message_to_child(self, input_msgs):
        raise NotImplementedError("BP messages land in M2")

    def message_to_parent(self, target_input, other_msgs, child_msg):
        raise NotImplementedError("BP messages land in M2")
