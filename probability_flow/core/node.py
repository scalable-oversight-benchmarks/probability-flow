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

    def add_input(self, other, **edge_kwargs):
        """Wire `other` as an input. Returns the added node(s) for chaining.

        Per-edge keyword arguments are forwarded to the node's current CPD
        builder's `add_term`: `lr=` for the default IndependentEvidenceCPD,
        `activation=` for a `.noisy_or()` / `.noisy_and()` node. Each kwarg may
        be a scalar (broadcast) or a list aligned with `other` (which may itself
        be a single Node or a list).

        Parameters are left unset by default so topology can be scaffolded
        before weights are chosen; `compile()` raises if any term is still
        unset. (Pass `lr=1.0` for a deliberately neutral IndependentEvidence
        edge.)

        Only valid while the node's CPD is an incremental builder (it exposes
        `add_term`); a node with a fully-specified CPD such as `TabularCPD`
        rejects `add_input` — specify its table directly.
        """
        if isinstance(other, (list, tuple)):
            others = list(other)
            for key, val in edge_kwargs.items():
                if isinstance(val, (list, tuple)) and len(val) != len(others):
                    raise ValueError(f"{key} list length must match number of inputs")
            per_input = [
                {
                    key: (val[i] if isinstance(val, (list, tuple)) else val)
                    for key, val in edge_kwargs.items()
                }
                for i in range(len(others))
            ]
            return [self.add_input(o, **kw) for o, kw in zip(others, per_input)]

        add_term = getattr(self._cpd, "add_term", None)
        if add_term is None:
            raise TypeError(
                f"add_input is not supported on {type(self._cpd).__name__} "
                "(a fully-specified CPD, not an incremental builder); specify "
                "its table directly"
            )
        add_term(other, **edge_kwargs)
        return other

    def set_cpd(self, cpd: "CPD") -> None:
        """Replace this node's CPD with an explicit one (e.g. a TabularCPD)."""
        if cpd.node is not self:
            raise ValueError("cpd.node must be this node")
        existing = getattr(self._cpd, "inputs", ())
        if existing:
            warnings.warn(
                f"set_cpd on {self!r} discards {len(existing)} add_input term(s)",
                stacklevel=2,
            )
        self._cpd = cpd

    def correlate(self, input_a, input_b, coupling: float | None = None) -> "Node":
        """Couple two of this node's inputs, accounting for redundancy / shared
        cause; returns self for chaining. Upgrades the default
        `IndependentEvidenceCPD` to a `CorrelatedEvidenceCPD` in place (preserving
        the lrs already wired with `add_input`), then records the pairwise coupling
        `J` (negative = redundant / sub-additive, positive = synergistic). Both
        endpoints must already be inputs. `coupling` may be omitted to scaffold the
        pair before its value is set.
        """
        from .cpd.correlated_evidence import CorrelatedEvidenceCPD

        if not isinstance(self._cpd, CorrelatedEvidenceCPD):
            if not isinstance(self._cpd, IndependentEvidenceCPD):
                raise TypeError(
                    f"correlate requires the default independent-evidence CPD; "
                    f"{type(self._cpd).__name__} does not support couplings"
                )
            self._cpd = CorrelatedEvidenceCPD.from_independent(self._cpd)
        self._cpd.add_coupling(input_a, input_b, coupling)
        return self

    def noisy_or(self, leak: float = 0.0) -> "Node":
        """Make this node a noisy-OR of its inputs; returns self for chaining.

        Wire causes with `add_input(cause, activation=...)`. `leak` is
        `P(node=1 | all causes absent)`.
        """
        from .cpd.noisy_or import NoisyOrCPD

        self.set_cpd(NoisyOrCPD(self, leak=leak))
        return self

    def noisy_and(self, leak: float = 0.0) -> "Node":
        """Make this node a (native conjunction) noisy-AND; returns self.

        Wire conditions with `add_input(cond, activation=...)`. `leak` is a
        global inhibitor: `P(node=1 | all present) = (1-leak)*prod(activations)`.
        See docs/noisy_and.md.
        """
        from .cpd.noisy_and import NoisyAndCPD

        self.set_cpd(NoisyAndCPD(self, leak=leak))
        return self

    def compile(self) -> "BayesianNetwork":
        from .network import BayesianNetwork

        return BayesianNetwork.from_nodes([self])

    def __repr__(self) -> str:
        return f"Node({self.name!r}, id={self.id})"
