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

`observed` returns a member of the node's own `states`, so the scheme extends to a
categorical instrument -- outcomes like `("negative", "inconclusive", "positive")`
-- without a second convention.  `observed_index` is the integer view, where
unobserved is `-1`, for serialization.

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

    def __init__(self, about: Variable, label: str, name: str, states=None):
        super().__init__(name, **({"states": states} if states else {}))
        self.about = about
        self.label = label
        self._observed = UNOBSERVED

    # -- the observation ---------------------------------------------------

    @property
    def observed(self):
        """What was seen: one of this node's states, or `UNOBSERVED`.

        For a binary observation the states are `True` and `False`, so this is
        the Python literal itself.  For a categorical one it is the state label.
        Either way it is a member of `self.states`, which is what lets the scheme
        extend without inventing a second convention.
        """
        if self._observed is UNOBSERVED:
            return UNOBSERVED
        return self.states[self._observed]

    @property
    def observed_index(self) -> int:
        """The observation as an integer: a state index, or **-1** for unobserved.

        This is the serialization-facing view -- use it for a wire format or for
        arithmetic.  It is deliberately *not* what `observed` returns, because
        -1 is unsafe in the ergonomic path: Python already gives it a meaning on
        sequences, so `states[-1]` silently yields the *last* state instead of
        raising, turning "nobody looked" into the most extreme observation. That
        is the worst direction for the error to go. `bool(-1)` is also `True`
        while `bool(0)` is `False`, so the truthiness collisions return too.
        """
        return -1 if self._observed is UNOBSERVED else self._observed

    @property
    def is_observed(self) -> bool:
        """Whether anybody looked -- the safe spelling of the truthiness test."""
        return self._observed is not UNOBSERVED

    def observe(self, state=True) -> "Evidence":
        """Record what was seen.  `observe(UNOBSERVED)` is `unobserve()`."""
        if state is UNOBSERVED or state is None:
            self._observed = UNOBSERVED
        elif isinstance(state, int) and not isinstance(state, bool) and state < 0:
            raise ValueError(
                f"{self.name!r}.observe({state}): negative indices are not accepted, "
                "because Python would read -1 as the last state rather than as "
                "'unobserved'. Use unobserve(), or observe(UNOBSERVED)."
            )
        else:
            self._observed = self.index(state)
        return self

    def unobserve(self) -> "Evidence":
        """Go back to nobody having looked."""
        self._observed = UNOBSERVED
        return self

    # -- what it is worth --------------------------------------------------

    def _require_binary(self, what: str) -> None:
        if not self.is_binary:
            raise ValueError(
                f"{self.name!r} has outcomes {self.states}, so {what} is not a "
                "single number; read the CPD directly"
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
        return self.p_if / self.p_if_not

    def __repr__(self) -> str:
        state = "unobserved" if not self.is_observed else f"observed {self.observed}"
        return f"Evidence({self.name!r} about {self.about.name!r}, {state})"
