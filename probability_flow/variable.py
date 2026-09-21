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

    def observe(self, state) -> "Variable":
        """Record that **this** variable was observed to be `state`.  Returns self.

            ill.observe(True)                    # ill itself is known
            ill.observe(None)                    # forget it again
            ill.evidence.assay.observe("negative")   # the assay read negative

        `observe` always observes its receiver, so which object you call it on is
        what says *what* was observed.  That is deliberate: observing `ill` and
        observing an instrument that reports on `ill` give different posteriors,
        and nothing here has to infer which was meant.
        """
        self._observed = None if state is None else self.index(state)
        return self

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
        from .edges import Causal

        if p_if is not None or p_if_not is not None:
            if p_if is None or p_if_not is None:
                raise ValueError(
                    f"{self.name!r}.causes({effect.name!r}, ...): give both p_if and "
                    "p_if_not, or neither"
                )
            # checked BEFORE the edge is added, so this is the error you actually
            # meet rather than a later guard firing on the same mistake
            existing = [p for p in self.graph.parents(effect) if p is not self]
            if existing:
                others = ", ".join(p.name for p in existing)
                raise ValueError(
                    f"cannot set {effect.name!r} from the {self.name!r} edge alone: "
                    f"it is also caused by {others}. Two causes need a rule for how "
                    f"they combine, which two numbers cannot express -- set "
                    f"{effect.name!r}'s CPD over all its causes instead."
                )
            self.graph.add_edge(self, effect, Causal)
        else:
            self.graph.add_edge(self, effect, Causal)
            return effect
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

        A variable carries **at most one**, reachable ever after as
        `this.evidence`, which is what makes that a stable handle rather than
        something whose meaning depends on the model.  Other effects of this
        variable can serve as evidence too -- several independent witnesses, say;
        those are ordinary children, observed directly.

        `label` only names the node, for display and for addressing it as
        `graph[f"{this.name}:{label}"]` after a round-trip.  It is not part of how
        you reach it.
        """
        from .evidence import Evidence

        graph = self.graph
        name = f"{self.name}:{label}"
        if self.has_evidence:
            raise ValueError(
                f"{self.name!r} already has virtual evidence ({self.evidence.name!r}). "
                "A variable carries at most one, so that `.evidence` always means the "
                "same thing. For a second source of evidence, add an ordinary effect "
                "with causes() and observe that."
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
    def evidence(self):
        """**The** virtual-evidence node of this variable.

            ill.evidence.observe("negative")

        A variable has at most one, so this is a stable handle that means the
        same thing in every model -- which is the whole point of reserving the
        word. Many other things a variable causes could serve as evidence too;
        those are ordinary children and you observe them directly. This one has
        the short name.
        """
        from .evidence import Evidence
        for c in self.graph.children(self):
            if isinstance(c, Evidence):
                return c
        raise ValueError(
            f"{self.name!r} has no virtual evidence; declare it first with "
            f"{self.name}.add_evidence(p_if=..., p_if_not=...)"
        )

    @property
    def has_evidence(self) -> bool:
        """Whether virtual evidence has been declared -- checks without raising."""
        from .evidence import Evidence
        return any(isinstance(c, Evidence) for c in self.graph.children(self))

    def constitutes(self, node: "Variable") -> "Variable":
        """Declare that this variable is part of what `node` *means*.

        Returns `node`.  The target must be a `Definitional` variable, and all of
        its incoming edges must be constitutive -- so a node is either defined by
        its inputs or caused by them, never both.
        """
        from .edges import Constitutive
        self.graph.add_edge(self, node, Constitutive)
        return node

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


class Definitional(Variable):
    """A variable that *is* its constituents rather than being caused by them.

    "Someone took the key" is definitional over "A took it", "B took it", "C took
    it": it does not happen *because of* them, it is another way of saying them.
    Its incoming edges must all be constitutive, and a constitutive edge may
    point nowhere else.

    It carries no prior, because a thing defined by nothing is not defined.
    """

    __slots__ = ()
