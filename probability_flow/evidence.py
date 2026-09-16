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

One sharp edge to know about: `None` and `False` are both falsy, so
`if node.observed:` cannot tell "nobody looked" from "the witness said no".
Use `node.observed is None`, or `node.is_observed`.
"""

from __future__ import annotations

from .variable import Variable


class Evidence(Variable):
    """A virtual-evidence node: a childless child of the variable it is about.

    Created by `Variable.add_evidence`, never directly -- it needs a parent, a
    CPD and a place in the graph, and the parent's method is what arranges all
    three.
    """

    __slots__ = ("about", "label")

    def __init__(self, about: Variable, label: str, name: str, states=None):
        super().__init__(name, **({"states": states} if states else {}))
        self.about = about
        self.label = label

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
        state = "unobserved" if not self.is_observed else f"observed {self.observed!r}"
        return f"Evidence({self.name!r} about {self.about.name!r}, {state})"


class Instruments:
    """The instruments declared on one variable, addressed by label.

        ill.evidence.assay.observe("negative")
        ill.evidence["assay"].observe("negative")
        for instrument in ill.evidence: ...

    This is a namespace rather than the instrument itself even when there is only
    one, because a variable may carry several and having `.evidence` mean "the
    node" sometimes and "the collection" other times is the kind of
    context-dependence that makes code unreadable at the call site.
    """

    __slots__ = ("_owner",)

    def __init__(self, owner):
        object.__setattr__(self, "_owner", owner)

    def _all(self) -> "tuple[Evidence, ...]":
        owner = object.__getattribute__(self, "_owner")
        return tuple(
            c for c in owner.graph.children(owner) if isinstance(c, Evidence)
        )

    def __getattr__(self, label: str) -> "Evidence":
        try:
            return self[label]
        except KeyError as e:
            raise AttributeError(str(e)) from None

    def __getitem__(self, label: str) -> "Evidence":
        for e in self._all():
            if e.label == label:
                return e
        owner = object.__getattribute__(self, "_owner")
        known = ", ".join(repr(e.label) for e in self._all()) or "none"
        raise KeyError(
            f"{owner.name!r} has no instrument labelled {label!r}; it has {known}. "
            "Declare one with add_evidence()."
        )

    def __iter__(self):
        return iter(self._all())

    def __len__(self) -> int:
        return len(self._all())

    def __contains__(self, label) -> bool:
        return any(e.label == label for e in self._all())

    def __repr__(self) -> str:
        owner = object.__getattribute__(self, "_owner")
        labels = ", ".join(e.label for e in self._all()) or "none declared"
        return f"<instruments on {owner.name!r}: {labels}>"
