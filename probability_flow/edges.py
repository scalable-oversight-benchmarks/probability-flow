"""Edges.

An edge is an object rather than a bare pair, so that the kind of relation it
expresses is part of the model instead of a convention in someone's head.  The
base class carries only the two endpoints.  Everything else is a subclass, and
subclassing is the intended way to add a kind we have not thought of -- nothing
in the library tests for "one of exactly these three".

The kinds here are the ones the causal formalism needs:

- `Causal` -- the ordinary relation.  The source is one of the things that
  brings the target about, and the target's CPD says how strongly.
- `Constitutive` -- the source is part of what the target *means*, not a cause
  of it.  A constitutive edge must point into a `Definitional` node, and a
  definitional node's incoming edges must all be constitutive.  Those two rules
  together say one thing: **a node's incoming edges are either all constitutive
  or none are.**  Mixing is what is ruled out.

`Gating` is not here yet.  It is a genuinely different shape, because a gate
targets an *edge* rather than a node.
"""

from __future__ import annotations


class Edge:
    """A directed relation from `source` to `target`."""

    __slots__ = ("source", "target")

    #: Shown in errors and renderings; subclasses override.
    kind = "edge"

    def __init__(self, source, target):
        self.source = source
        self.target = target

    @property
    def endpoints(self):
        return (self.source, self.target)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.source.name!r} -> {self.target.name!r})"


class Causal(Edge):
    """`source` is among the things that bring `target` about."""

    __slots__ = ()
    kind = "causal"


class Constitutive(Edge):
    """`source` is part of what `target` means.

    Not a cause: a definitional node does not *happen because of* its
    constituents, it *is* them.  Must point into a `Definitional` node.
    """

    __slots__ = ()
    kind = "constitutive"
