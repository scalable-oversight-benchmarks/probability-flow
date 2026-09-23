"""Virtual evidence: the possibility of an observation, and the observation.

Two steps, deliberately separate.

**Topology first.** `x.add_evidence("witness", p_if=0.9, p_if_not=0.2)` hangs a
childless node off `x` and returns a handle to it.  That says an observation of
this kind is *possible*.  It asserts nothing, and it changes nothing: an
unobserved evidence node is off-path, and here that is structural rather than
incidental -- inference does not enumerate it at all (a childless unobserved node
marginalises to 1, so dropping it is exact, and it keeps the joint from doubling
for every possibility you declare).

**A variable carries at most one, and that is a modelling constraint rather than
a convenience.** Virtual evidence models the uncertainty of *observing* a
variable, not additional facts about it. Two eyewitnesses are not two of these on
one claim: they are two explicitly modelled eyewitness variables, each with its
own single channel -- because what you know is not that someone *is* an
eyewitness but that they **said** they witnessed it, which is a separate
proposition with its own causes and its own uncertainty. So wanting a second one
is the signal that a second thing needs modelling explicitly, and `graph.add`
refuses an `Evidence` node built by hand rather than leaving the rule to
convention.

**Observation second, and it is three-state.** `witness.observe(True)`,
`witness.observe(False)`, `witness.observe(None)`.

    None         nobody looked
    True         looked, and the observation came out positive
    False        looked, and the observation came out negative

`observed` is a member of the node's own outcomes, or `None`.  The library is
agnostic about what those outcomes are -- booleans, strings, numbers -- so the
same scheme covers a binary witness and a three-way assay without a second
convention.  `None` is the one value with special treatment, and `Variable`
refuses it as a state, so "nobody looked" can never collide with an outcome
somebody named.

`None` is not a synonym for `False`.  "We have no witness" and "the witness says
no" are different states of the world and they move the posterior in opposite
directions -- the second is evidence, the first is not.  Making the third state
first-class settles that by construction rather than by convention.

One sharp edge to know about: `if node.observed:` is never a safe test, and not
only because of `False`. **Any falsy outcome breaks it** -- outcomes `(0, 1)` or
`("", "x")` make a genuine observation of `0` or `""` indistinguishable from
nobody having looked. Use `node.observed is None`, or `node.is_observed`.
"""

from __future__ import annotations

import math

from .variable import Variable


class Evidence(Variable):
    """A virtual-evidence node: a childless child of the variable it is about.

    Created by `Variable.add_evidence`, never directly -- it needs a parent, a
    CPD and a place in the graph, and the parent's method is what arranges all
    three.
    """

    __slots__ = ("about", "label")

    def __init__(self, about: Variable, label: str, name: str, states=None,
                 *, id=None, description=None):
        super().__init__(name, id=id, description=description,
                         **({"states": states} if states is not None else {}))
        self.about = about
        self.label = label

    # -- what it is worth --------------------------------------------------

    def _require_binary(self, what: str) -> None:
        """Both ends have to be binary for these to mean anything.

        The instrument must have two outcomes, or there is no single "positive".
        And **the variable it is about** must be binary, or there is no single
        "given it holds" -- with a three-state parent these would quietly return
        the middle row and a ratio between two arbitrary states.
        """
        if not self.is_binary:
            raise ValueError(
                f"{self.name!r} has outcomes {self.states}, so {what} is not a "
                "single number; read the CPD directly"
            )
        if not self.about.is_binary:
            raise ValueError(
                f"{self.about.name!r} has states {self.about.states}, so {what} is "
                f"not defined: there is no single 'given {self.about.name} holds'. "
                "Read the CPD directly -- it has one row per state."
            )

    @property
    def p_if(self) -> float:
        """P(this observation is positive | the variable it is about is true)."""
        self._require_binary("p_if")
        return self.graph.cpd(self).distribution((1,))[1]

    @property
    def p_if_not(self) -> float:
        self._require_binary("p_if_not")
        return self.graph.cpd(self).distribution((0,))[1]

    @property
    def likelihood_ratio(self) -> float:
        """`p_if / p_if_not`.

        A genuine likelihood ratio, not an odds ratio: this node has exactly one
        parent, so its two numbers *are* the two conditionals and their ratio has
        nothing else in it.  The edge-locality that makes "LR" ambiguous
        elsewhere needs a second parent before it can arise.
        """
        self._require_binary("a single likelihood ratio")
        p1, p0 = self.p_if, self.p_if_not
        if p0 == 0.0:
            # a deterministic instrument: it never reports positive unless the
            # variable holds, so a positive report settles it. Infinite is the
            # right answer, not a crash.
            return math.inf if p1 > 0.0 else float("nan")
        return p1 / p0

    def __repr__(self) -> str:
        state = "unobserved" if not self.is_observed else f"observed {self.observed!r}"
        return f"Evidence({self.name!r} about {self.about.name!r}, {state})"

