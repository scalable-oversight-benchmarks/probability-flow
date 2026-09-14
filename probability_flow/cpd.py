"""Conditional probability distributions.

**One concept, not two.**  Every variable in a graph has exactly one CPD, and its
conditioning set is exactly that variable's parents.  A prior is not a separate
kind of thing: it is the zero-parent CPD.  This is why "priors only on uncaused
variables" needs no enforcement here -- a variable has one CPD and the graph
fixes its scope, so a caused variable cannot also carry a prior.  The illegal
state is unrepresentable rather than validated against.

A CPD is a mapping from an assignment of the parents to a distribution over the
child's states.  `Table` writes every row out explicitly.  Compact parameterised
forms (noisy-OR and friends) will subclass `CPD` and *materialise* to the same
rows, so they can be tested against a table they are supposed to equal.
"""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod

TOL = 1e-9


class CPD(ABC):
    """P(child | parents).

    Subclasses supply `distribution(assignment)`; everything else -- validation,
    iteration over rows -- is shared.  `parents` is an ordered tuple and row keys
    are tuples of *state indices* in that order.
    """

    child: "Variable"           # noqa: F821
    parents: "tuple[Variable, ...]"  # noqa: F821

    @abstractmethod
    def distribution(self, assignment: "tuple[int, ...]") -> "tuple[float, ...]":
        """The distribution over `child.states` given one parent assignment."""

    def rows(self):
        """Every (assignment, distribution) pair, in odometer order."""
        for a in itertools.product(*(range(len(p.states)) for p in self.parents)):
            yield a, self.distribution(a)

    def validate(self) -> None:
        """Check every row is a probability distribution over the child's states."""
        n = len(self.child.states)
        for assignment, dist in self.rows():
            if len(dist) != n:
                raise ValueError(
                    f"CPD for {self.child.name!r}: row {self._label(assignment)} has "
                    f"{len(dist)} probabilities, expected {n} (one per state)"
                )
            if any(p < -TOL or p > 1 + TOL for p in dist):
                raise ValueError(
                    f"CPD for {self.child.name!r}: row {self._label(assignment)} has a "
                    f"probability outside [0, 1]: {tuple(dist)}"
                )
            total = sum(dist)
            if abs(total - 1.0) > 1e-6:
                raise ValueError(
                    f"CPD for {self.child.name!r}: row {self._label(assignment)} sums "
                    f"to {total!r}, not 1"
                )

    def _label(self, assignment) -> str:
        if not self.parents:
            return "()"
        return "(" + ", ".join(
            f"{p.name}={p.states[i]}" for p, i in zip(self.parents, assignment)
        ) + ")"

    def as_table(self) -> "Table":
        """Materialise to an explicit `Table`.

        Every parameterised form must be able to write itself out in full.  That
        keeps the semantics inspectable and gives each compact form an obvious
        test: it must equal the table it claims to abbreviate.
        """
        return Table(self.child, self.parents, dict(self.rows()))


class Table(CPD):
    """A CPD with every row written out explicitly.

    Rows are keyed by a tuple of parent states, in `parents` order.  Each value is
    either a full distribution over the child's states, or -- for a binary child
    -- a single float meaning P(child = its *last* state), i.e. P(true).

        Table(alarm, [burglary, quake], {
            ("false", "false"): 0.001,
            ("false", "true"):  0.290,
            ("true",  "false"): 0.940,
            ("true",  "true"):  0.950,
        })

    A zero-parent table is a prior, and its single row is keyed by the empty
    tuple; `Table.prior(v, 0.001)` is the readable spelling.
    """

    def __init__(self, child, parents, rows: dict):
        self.child = child
        self.parents = tuple(parents)
        self._rows: "dict[tuple[int, ...], tuple[float, ...]]" = {}

        for key, value in rows.items():
            assignment = self._normalise_key(key)
            self._rows[assignment] = self._normalise_value(assignment, value)

        missing = [
            a for a in itertools.product(
                *(range(len(p.states)) for p in self.parents)
            ) if a not in self._rows
        ]
        if missing:
            shown = ", ".join(self._label(a) for a in missing[:4])
            more = f" (and {len(missing) - 4} more)" if len(missing) > 4 else ""
            raise ValueError(
                f"CPD for {self.child.name!r} is missing {len(missing)} row(s): "
                f"{shown}{more}. Every combination of the parents needs a row."
            )
        self.validate()

    @classmethod
    def prior(cls, child, value) -> "Table":
        """The zero-parent case: P(child), with no conditioning."""
        return cls(child, (), {(): value})

    def _normalise_key(self, key) -> "tuple[int, ...]":
        if not isinstance(key, tuple):
            key = (key,)
        if len(key) != len(self.parents):
            raise ValueError(
                f"CPD for {self.child.name!r}: row key {key!r} has {len(key)} "
                f"entries but there are {len(self.parents)} parent(s) "
                f"({', '.join(p.name for p in self.parents)})"
            )
        return tuple(p.index(s) for p, s in zip(self.parents, key))

    def _normalise_value(self, assignment, value) -> "tuple[float, ...]":
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if not self.child.is_binary:
                raise ValueError(
                    f"CPD for {self.child.name!r}: row {self._label(assignment)} is a "
                    f"single number, but {self.child.name!r} has "
                    f"{len(self.child.states)} states -- give a probability per state"
                )
            p = float(value)
            return (1.0 - p, p)
        return tuple(float(x) for x in value)

    def distribution(self, assignment):
        return self._rows[tuple(assignment)]

    def as_table(self) -> "Table":
        return self

    def __repr__(self) -> str:
        if not self.parents:
            return f"Table.prior({self.child.name!r}, {self._rows[()]})"
        names = ", ".join(p.name for p in self.parents)
        return f"Table({self.child.name!r} | {names}; {len(self._rows)} rows)"
