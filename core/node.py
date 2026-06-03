"""The authoring layer: a mutable graph of `Node`s wired with `add_input`.

Build by hand, then `compile()` into an immutable, vectorized `BayesianNetwork`.
Identity is the object itself; `name` is a (non-unique) label and `id` is a
unique handle for serialization / UI.
"""
from __future__ import annotations

import itertools
import warnings
from typing import TYPE_CHECKING

from .cpd.independent_evidence import IndependentEvidenceCPD

if TYPE_CHECKING:
    from .cpd.base import CPD
    from .network import BayesianNetwork


class Node:
    _id_counter = itertools.count()

    def __init__(self, name: str, prior: float = 0.5, cardinality: int = 2):
        if not 0.0 <= prior <= 1.0:
            raise ValueError("prior must be in [0, 1]")
        if cardinality < 2:
            raise ValueError("cardinality must be >= 2")
        self.name = name
        self.prior = float(prior)
        self.cardinality = int(cardinality)
        self.id = next(Node._id_counter)
        self._cpd: "CPD" = IndependentEvidenceCPD(self)

    @property
    def cpd(self) -> "CPD":
        return self._cpd

    @property
    def inputs(self) -> tuple["Node", ...]:
        return self._cpd.inputs

    def add_input(self, other, lr=1.0):
        """Wire `other` as an input. Returns the added node(s) for chaining.

        `other` may be a single Node or a list; `lr` may be a scalar (broadcast)
        or a list aligned with `other`. Only valid while the node still uses the
        default IndependentEvidenceCPD.
        """
        if isinstance(other, (list, tuple)):
            others = list(other)
            if isinstance(lr, (list, tuple)):
                lrs = list(lr)
                if len(lrs) != len(others):
                    raise ValueError("lr list length must match number of inputs")
            else:
                lrs = [lr] * len(others)
            return [self.add_input(o, single_lr) for o, single_lr in zip(others, lrs)]

        if not isinstance(self._cpd, IndependentEvidenceCPD):
            raise TypeError(
                "add_input only works while the node uses the default "
                "IndependentEvidenceCPD; this node has a custom CPD (set_cpd)"
            )
        self._cpd.add_term(other, lr)
        return other

    def set_cpd(self, cpd: "CPD") -> None:
        """Replace this node's CPD with an explicit one (e.g. a TabularCPD)."""
        if cpd.node is not self:
            raise ValueError("cpd.node must be this node")
        if isinstance(self._cpd, IndependentEvidenceCPD) and self._cpd.inputs:
            warnings.warn(
                f"set_cpd on {self!r} discards {len(self._cpd.inputs)} add_input term(s)",
                stacklevel=2,
            )
        self._cpd = cpd

    def compile(self) -> "BayesianNetwork":
        from .network import BayesianNetwork

        return BayesianNetwork.from_nodes([self])

    def __repr__(self) -> str:
        return f"Node({self.name!r}, id={self.id})"
