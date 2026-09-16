"""Variables: the nodes of a causal graph.

A `Variable` is a name plus the discrete states it can take.  It carries **no**
probability of its own.  Where a variable's probability lives is decided by the
graph: every variable has exactly one CPD, whose conditioning set is exactly its
parents (see `cpd.py`).  A parentless variable's CPD is the zero-parent case --
what would elsewhere be called a prior.

A variable added to a graph remembers it, so the readable spellings

    burglary.causes(alarm)
    burglary.set_prior(0.001)
    alarm.set_cpd(...)

work as well as the graph-level ones.  A variable belongs to at most one graph.
"""

from __future__ import annotations

#: The states of a binary variable are Python's own booleans.  There is no
#: reason to spell them "true"/"false" when `True`/`False` exist and are what
#: every caller would reach for first.
BINARY: "tuple[bool, bool]" = (False, True)

#: `None` is reserved. A variable's states may be anything else -- booleans,
#: strings, numbers, whatever reads best for the model -- and the library is
#: agnostic about which. `None` alone is special, because it is what an
#: unobserved observation reads as, so allowing it as a state would make "nobody
#: looked" indistinguishable from a state someone deliberately named. Reserving
#: it is what makes that collision impossible rather than merely unlikely.


class Variable:
    """A discrete random variable.

    Identity is by object, not by name: two variables with the same name are two
    variables.  The graph rejects duplicate names, so rendering and serialization
    have something stable to key on.
    """

    __slots__ = ("name", "states", "_graph", "_observed")

    def __init__(self, name: str, states=BINARY):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("a variable needs a non-empty name")
        states = tuple(states)
        if len(states) < 2:
            raise ValueError(
                f"{name!r}: a variable needs at least two states, got {states!r}"
            )
        if len(set(states)) != len(states):
            raise ValueError(f"{name!r}: duplicate states in {states!r}")
        if any(st is None for st in states):
            raise ValueError(
                f"{name!r}: None is reserved and cannot be a state. It is what an "
                "unobserved observation reads as, so a state named None would be "
                "indistinguishable from nobody having looked. Every other value is "
                "fine -- use a string, a number, or anything else that reads well."
            )
        self.name = name
        self.states = states
        self._graph = None
        self._observed = None

    # -- states ------------------------------------------------------------

    @property
    def is_binary(self) -> bool:
        return self.states == BINARY

    def index(self, state) -> int:
        """The position of `state`.

        The state itself is looked up first, so a variable whose states are
        numbers behaves the way you would expect (`states=(10, 20, 30)`, and
        `index(10)` is 0).  An integer that is not itself a state is then read as
        a position, which is what makes `index(1)` work on a binary variable.
        """
        if state is None:
            raise ValueError(
                f"{self.name!r}: None is not a state -- it is reserved for an "
                "unobserved observation"
            )
        try:
            return self.states.index(state)
        except ValueError:
            pass
        if isinstance(state, int) and not isinstance(state, bool):
            if not 0 <= state < len(self.states):
                raise IndexError(
                    f"{self.name!r}: state index {state} out of range for {self.states}"
                )
            return state
        if isinstance(state, bool):
            raise ValueError(
                f"{self.name!r} has states {self.states}; a bool is only meaningful "
                "for a binary variable"
            )
        raise KeyError(
            f"{self.name!r} has no state {state!r}; states are {self.states}"
        )

    # -- observation -------------------------------------------------------

    @property
    def observed(self):
        """What this variable was observed to be, or `None` if it was not.

        A *direct* observation: the variable itself is known.  For an uncertain
        one, declare an instrument with `add_evidence` and observe that instead.
        """
        return None if self._observed is None else self.states[self._observed]

    @property
    def is_observed(self) -> bool:
        """Whether this was observed -- the safe spelling of the truthiness test.

        `None` and `False` are both falsy, so `if v.observed:` cannot tell "not
        observed" from "observed to be False".
        """
        return self._observed is not None

    def observe(self, state=..., **channels) -> "Variable":
        """Record an observation.  Returns self.

        **Direct** -- the variable itself is known, so the posterior is certain::

            ill.observe(True)
            ill.observe(None)          # forget it again

        **Through an instrument** -- name the channel, and what it reported::

            ill.observe(assay="negative")
            guilty.observe(witness=True, cctv=False)

        The two are kept apart on purpose.  `ill.observe(True)` always means
        *ill is true*, never *the one channel fired*: those give different
        posteriors, and guessing between them from context is exactly the kind of
        silent difference that is impossible to notice afterwards.  Both can be
        given at once if both happened.
        """
        if state is not ... :
            self._observed = None if state is None else self.index(state)
        for label, value in channels.items():
            self.channel(label).observe(value)
        if state is ... and not channels:
            raise TypeError(
                f"{self.name!r}.observe() needs something to record: a state for a "
                "direct observation, or channel=value for an instrument"
            )
        return self

    def channel(self, label: str):
        """The instrument on this variable with that label.

        Lets an observation be addressed without having kept the handle
        `add_evidence` returned: `ill.channel("assay").observe("negative")`.
        """
        for e in self.evidence:
            if e.label == label:
                return e
        known = ", ".join(repr(e.label) for e in self.evidence) or "none"
        raise KeyError(
            f"{self.name!r} has no instrument labelled {label!r}; it has {known}. "
            "Declare one with add_evidence()."
        )

    # -- graph-bound conveniences -----------------------------------------

    @property
    def graph(self):
        if self._graph is None:
            raise ValueError(
                f"{self.name!r} has not been added to a graph yet; use "
                "graph.add(variable) or graph.add_variable(name)"
            )
        return self._graph

    def causes(self, effect: "Variable", p_if=None, p_if_not=None) -> "Variable":
        """Declare that this variable causes `effect`.  Returns `effect`.

        With `p_if` / `p_if_not` it also sets the effect's CPD outright:
        P(effect | this) and P(effect | not this).  That is only well defined
        while this is the effect's *only* cause -- with two causes there is no
        combination rule until you give one -- so it raises otherwise rather
        than inventing one.
        """
        self.graph.add_edge(self, effect)
        if p_if is None and p_if_not is None:
            return effect
        if p_if is None or p_if_not is None:
            raise ValueError(
                f"{self.name!r}.causes({effect.name!r}, ...): give both p_if and "
                "p_if_not, or neither"
            )
        parents = self.graph.parents(effect)
        if parents != (self,):
            others = ", ".join(p.name for p in parents if p is not self)
            raise ValueError(
                f"cannot set {effect.name!r} from this edge alone: it is also caused "
                f"by {others}. Two causes need a rule for how they combine -- set "
                f"{effect.name!r}'s CPD explicitly."
            )
        self.graph.set_cpd(effect, {(True,): p_if, (False,): p_if_not})
        return effect

    def add_evidence(self, label: str = "evidence", *, p_if: float = None,
                     p_if_not: float = None, outcomes=None, table=None):
        """Declare that an observation of this variable is *possible*.

        Hangs a childless `Evidence` node off this one and returns it.  Declaring
        the possibility changes nothing until somebody observes it.

        **Binary** (the usual case): `p_if = P(observation positive | this is
        true)` and `p_if_not = P(observation positive | this is false)`.

        **Categorical**: pass `outcomes` and a `table` giving one distribution
        over those outcomes per state of this variable, in `self.states` order --
        an instrument that can come back inconclusive, say. The observation
        machinery is the same; only the number of outcomes differs.

        `label` names the observation; the node is addressable afterwards as
        `graph[f"{this.name}:{label}"]`, so it survives a round-trip through
        anything that keys on names.  A variable may carry several -- independent
        witnesses are a real thing, and their likelihood ratios compose.
        """
        from .evidence import Evidence

        graph = self.graph
        name = f"{self.name}:{label}"
        if any(e.label == label for e in self.evidence):
            raise ValueError(
                f"{self.name!r} already has an observation labelled {label!r}; "
                "give this one a different label"
            )
        binary = p_if is not None or p_if_not is not None
        categorical = outcomes is not None or table is not None
        if binary == categorical:
            raise ValueError(
                f"{self.name!r}.add_evidence({label!r}): give either "
                "p_if/p_if_not (a binary observation) or outcomes/table (a "
                "categorical one), not both and not neither"
            )
        if binary:
            if p_if is None or p_if_not is None:
                raise ValueError(
                    f"{self.name!r}.add_evidence({label!r}): give both p_if and "
                    "p_if_not, or neither"
                )
            node = Evidence(self, label, name)
        else:
            if outcomes is None or table is None:
                raise ValueError(
                    f"{self.name!r}.add_evidence({label!r}): a categorical "
                    "observation needs both outcomes and table"
                )
            node = Evidence(self, label, name, states=tuple(outcomes))
        graph.add(node)
        graph.add_edge(self, node)
        if binary:
            graph.set_cpd(node, {(True,): p_if, (False,): p_if_not})
        else:
            from .cpd import CPT
            graph.set_cpd(node, CPT(causes=[self], table=table))
        return node

    @property
    def evidence(self) -> tuple:
        """Every observation declared on this variable, in declaration order."""
        from .evidence import Evidence
        return tuple(c for c in self.graph.children(self) if isinstance(c, Evidence))

    def set_prior(self, value) -> None:
        """P(this).  Only for an uncaused variable -- see `CausalGraph.set_prior`."""
        self.graph.set_prior(self, value)

    def set_cpd(self, spec) -> None:
        """P(this | its causes).  See `CausalGraph.set_cpd` for what `spec` may be."""
        self.graph.set_cpd(self, spec)

    @property
    def parents(self) -> "tuple[Variable, ...]":
        return self.graph.parents(self)

    @property
    def children(self) -> "tuple[Variable, ...]":
        return self.graph.children(self)

    @property
    def cpd(self):
        return self.graph.cpd(self)

    def posterior(self, evidence=None):
        """P(this | evidence) -- the graph-level `posterior(graph, this, ...)`."""
        from .inference import posterior
        return posterior(self.graph, self, evidence)

    def __repr__(self) -> str:
        if self.is_binary:
            return f"Variable({self.name!r})"
        return f"Variable({self.name!r}, states={self.states!r})"
