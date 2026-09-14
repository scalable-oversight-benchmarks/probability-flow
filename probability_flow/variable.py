"""Variables: the nodes of a causal graph.

A `Variable` is a name plus the discrete states it can take.  It carries **no**
probability of its own.  Where a variable's probability lives is decided by the
graph: every variable has exactly one CPD, whose conditioning set is exactly its
parents (see `cpd.py`).  A parentless variable's CPD is the zero-parent case --
what would elsewhere be called a prior.
"""

from __future__ import annotations

BINARY: tuple[str, str] = ("false", "true")


class Variable:
    """A discrete random variable.

    Identity is by object, not by name: two variables with the same name are two
    variables.  The graph is responsible for rejecting duplicate names, so that
    serialization and rendering have something stable to key on.
    """

    __slots__ = ("name", "states")

    def __init__(self, name: str, states: "tuple[str, ...]" = BINARY):
        if not name or not name.strip():
            raise ValueError("a variable needs a non-empty name")
        states = tuple(states)
        if len(states) < 2:
            raise ValueError(
                f"{name!r}: a variable needs at least two states, got {states!r}"
            )
        if len(set(states)) != len(states):
            raise ValueError(f"{name!r}: duplicate states in {states!r}")
        self.name = name
        self.states = states

    @property
    def is_binary(self) -> bool:
        return len(self.states) == 2

    def index(self, state) -> int:
        """The position of `state`, accepting either the label or the index.

        Accepting both is deliberate: `True`/`1` is the natural way to talk about
        a binary variable, and a label is the readable way to talk about any
        other.  Everything internal works in indices.
        """
        if isinstance(state, bool):
            if not self.is_binary:
                raise ValueError(
                    f"{self.name!r} has states {self.states}; a bool is only "
                    "meaningful for a binary variable"
                )
            return 1 if state else 0
        if isinstance(state, int):
            if not 0 <= state < len(self.states):
                raise IndexError(
                    f"{self.name!r}: state index {state} out of range for "
                    f"{self.states}"
                )
            return state
        try:
            return self.states.index(state)
        except ValueError:
            raise KeyError(
                f"{self.name!r} has no state {state!r}; states are {self.states}"
            ) from None

    def __repr__(self) -> str:
        if self.is_binary:
            return f"Variable({self.name!r})"
        return f"Variable({self.name!r}, states={self.states!r})"
