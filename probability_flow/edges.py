"""Edges.

An edge is an object rather than a bare pair, so that the kind of relation it
expresses is part of the model instead of a convention in someone's head.  The
base class carries only the two endpoints.  Everything else is a subclass, and
subclassing is the intended way to add a kind we have not thought of: nothing
in the library tests for "one of exactly these three".

The kinds here are the ones the causal formalism needs:

- `Causal`: the ordinary relation.  The source is one of the things that
  brings the target about, and the target's CPD says how strongly.
- `Constitutive`: the source is part of what the target *means*, not a cause
  of it.  A constitutive edge must point into a `Definition` node, and a
  definitional node's incoming edges must all be constitutive.  Those two rules
  together say one thing: a node's incoming edges are either all constitutive
  or none are. Mixing is what is ruled out.

GATING IS A KIND OF EDGE, and it has been in the spec and in the renderer for a
long time.  What is absent here is only an `Edge` SUBCLASS alongside the two
above, and the reason is that a gate targets an *edge* rather than a node: it
says which of two weights another edge uses, so it hangs off the child's CPD as
a `Gate` object and is recovered from there.  `viz` lifts gates out of the CPDs
when it builds a scene and draws them with their own colour and glyph, so a
reader looking for gating finds it in `independent.py` and `viz.py` rather than
in this file.

A WEIGHT OF ZERO ANSWERS A DRAWING QUESTION AND NOT AN IDENTITY ONE, and the two
are easy to confuse because they look at the same number.  `viz` tests a gate
source's own weight for ~0 to decide whether its edge should be DRAWN -- an edge
carrying no evidence of its own is redundant next to the switch glyph, so it is
marked inert and suppressed.  That is legitimate.  What the same zero cannot
answer is "is this a gating edge", because an ordinary cause may honestly carry
zero weight.  For identity the test is whether the variable appears as a
`gates[].source` on the child's CPD, and that is unambiguous on its own with no
reference to any weight.  One number, two questions, and it answers only the
first.

That distinction is worth stating positively, because the earlier wording here
-- "Gating is not here yet" -- was true of this module's class hierarchy and
false about the model, and it was read as evidence that the format had no such
kind.  A gating edge then got proposed as a new one, to somebody who had settled
it long before.  A comment that is accurate about a class and wrong about the
thing the class represents is the more expensive kind of stale.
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
    constituents, it *is* them.  Must point into a `Definition` node.
    """

    __slots__ = ()
    kind = "constitutive"
