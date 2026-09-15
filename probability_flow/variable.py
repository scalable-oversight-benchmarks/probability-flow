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


class Variable:
    """A discrete random variable.

    Identity is by object, not by name: two variables with the same name are two
    variables.  The graph rejects duplicate names, so rendering and serialization
    have something stable to key on.
    """

    __slots__ = ("name", "states", "_graph")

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
        self.name = name
        self.states = states
        self._graph = None

    # -- states ------------------------------------------------------------

    @property
    def is_binary(self) -> bool:
        return self.states == BINARY

    def index(self, state) -> int:
        """The position of `state`, accepting the state itself or its index."""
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
                    f"{self.name!r}: state index {state} out of range for {self.states}"
                )
            return state
        try:
            return self.states.index(state)
        except ValueError:
            raise KeyError(
                f"{self.name!r} has no state {state!r}; states are {self.states}"
            ) from None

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
