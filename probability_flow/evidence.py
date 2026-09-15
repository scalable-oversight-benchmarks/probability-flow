"""Virtual evidence: the possibility of an observation, and the observation.

Two steps, deliberately separate.

**Topology first.** `x.add_evidence("witness", p_if=0.9, p_if_not=0.2)` hangs a
childless node off `x` and returns a handle to it.  That says an observation of
this kind is *possible*.  It asserts nothing, and it changes nothing: an
unobserved evidence node is off-path, and here that is structural rather than
incidental -- inference does not enumerate it at all (a childless unobserved node
marginalises to 1, so dropping it is exact, and it keeps the joint from doubling
for every possibility you declare).

**Observation second, and it is three-state.** `witness.observe(True)`,
`witness.observe(False)`, `witness.unobserve()`.

    UNOBSERVED   nobody looked
    True         looked, and the observation came out positive
    False        looked, and the observation came out negative

`UNOBSERVED` is not a synonym for `False`.  "We have no witness" and "the witness
says no" are different states of the world and they move the posterior in
different directions -- the second is evidence, the first is not.  That has been
an unsettled convention for a long time; making the third state first-class
retires it by construction rather than by decree.

`bool(UNOBSERVED)` raises on purpose.  `if node.observed:` is precisely the
confusion this exists to prevent, so it fails loudly instead of quietly treating
"nobody looked" as "looked and it was true".
"""

from __future__ import annotations

from .variable import Variable


class _Unobserved:
    """The third state.  A singleton, so `is UNOBSERVED` is the test."""

    __slots__ = ()
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "UNOBSERVED"

    def __bool__(self):
        raise TypeError(
            "UNOBSERVED has no truth value on purpose: `if node.observed:` would "
            "read 'nobody looked' as 'looked and it was true'. Test it with "
            "`is UNOBSERVED`, or use `node.is_observed`."
        )


UNOBSERVED = _Unobserved()


class Evidence(Variable):
    """A virtual-evidence node: a childless child of the variable it is about.

    Created by `Variable.add_evidence`, never directly -- it needs a parent, a
    CPD and a place in the graph, and the parent's method is what arranges all
    three.
    """

    __slots__ = ("about", "label", "_observed")

    def __init__(self, about: Variable, label: str, name: str):
        super().__init__(name)
        self.about = about
        self.label = label
        self._observed = UNOBSERVED

    # -- the observation ---------------------------------------------------

    @property
    def observed(self):
        """`UNOBSERVED`, `True` or `False`."""
        return self._observed

    @property
    def is_observed(self) -> bool:
        """Whether anybody looked -- the safe spelling of the truthiness test."""
        return self._observed is not UNOBSERVED

    def observe(self, state=True) -> "Evidence":
        """Record what was seen.  `observe(UNOBSERVED)` is `unobserve()`."""
        if state is UNOBSERVED or state is None:
            self._observed = UNOBSERVED
        else:
            self._observed = bool(self.index(state))
        return self

    def unobserve(self) -> "Evidence":
        """Go back to nobody having looked."""
        self._observed = UNOBSERVED
        return self

    # -- what it is worth --------------------------------------------------

    @property
    def p_if(self) -> float:
        """P(this observation is positive | the variable it is about is true)."""
        return self.graph.cpd(self).distribution((1,))[1]

    @property
    def p_if_not(self) -> float:
        return self.graph.cpd(self).distribution((0,))[1]

    @property
    def likelihood_ratio(self) -> float:
        """`p_if / p_if_not`.

        A genuine likelihood ratio, not an odds ratio: this node has exactly one
        parent, so its two numbers *are* the two conditionals and their ratio has
        nothing else in it.  The edge-locality that makes "LR" ambiguous
        elsewhere needs a second parent before it can arise.
        """
        return self.p_if / self.p_if_not

    def __repr__(self) -> str:
        state = "unobserved" if not self.is_observed else f"observed {self._observed}"
        return f"Evidence({self.name!r} about {self.about.name!r}, {state})"
