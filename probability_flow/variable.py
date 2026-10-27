"""Variables: the nodes of a causal graph.

A `Variable` is a name plus the discrete states it can take.  It carries no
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

import builtins

#: The states of a binary variable are Python's own booleans.  There is no
#: reason to spell them "true"/"false" when `True`/`False` exist and are what
#: every caller would reach for first.
BINARY: "tuple[bool, bool]" = (False, True)


def short(name, limit: int = 30) -> str:
    """A node name clipped for an error message.

    Names here are whole sentences, and quoting one unclipped in the middle of a
    message makes the message unreadable. 30 characters keeps enough to
    recognise which node is meant.
    """
    name = str(name)
    return name if len(name) <= limit else name[:limit] + "..."

#: `None` is reserved. A variable's states may be anything else: booleans,
#: strings, numbers, whatever reads best for the model: and the library is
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

    __slots__ = ("_name", "states", "_id", "description", "_graph", "_observed",
                 "metadata")

    def __init__(self, name: str, states=BINARY, *, id=None, description=None):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("a variable needs a non-empty name")
        if isinstance(states, (str, bytes)):
            raise TypeError(
                f"{name!r}: states must be a sequence of values, not a string. "
                f"{states!r} would become {tuple(states)!r}, one state per character."
            )
        states = tuple(states)
        if len(states) < 2:
            raise ValueError(
                f"{name!r}: a variable needs at least two states, got {states!r}"
            )
        if len(set(states)) != len(states):
            dupes = [st for i, st in enumerate(states) if st in states[:i]]
            note = ""
            if any(isinstance(d, bool) for d in dupes) or any(
                isinstance(st, bool) for st in states
            ):
                note = (
                    " Note that True == 1 and False == 0 in Python, so they collide "
                    "as states even though lookups treat bools and numbers as "
                    "distinct."
                )
            raise ValueError(f"{name!r}: duplicate states in {states!r}.{note}")
        if any(st is None for st in states):
            raise ValueError(
                f"{name!r}: None is reserved and cannot be a state. It is what an "
                "unobserved observation reads as, so a state named None would be "
                "indistinguishable from nobody having looked. Every other value is "
                "fine: use a string, a number, or anything else that reads well."
            )
        # The private slots directly: `name` and `id` are properties whose
        # setters talk to the graph, and there is no graph yet.
        self._graph = None
        self._name = name
        self.states = states
        #: Stable opaque identity. Assigned by the graph if not given, and never
        #: rewritten. `name` and `description` are decorator-written content, so
        #: keeping identity separate is what makes decoration NON-DESTRUCTIVE by
        #: construction rather than loudly-failing.
        self._id = id
        #: Free text about this variable. Like `name`, this is content a
        #: decorator writes; nothing in the library interprets it.
        self.description = description
        #: The one explicit extension point on a variable. Round-trips VERBATIM
        #: and the library ascribes no meaning to anything inside it: it does
        #: not validate the keys, the values, or the shape. Everything else
        #: about a variable is strict, so a consumer that needs to annotate one
        #: has exactly one place to do it and a typo anywhere else is rejected
        #: rather than dropped.
        #:
        #: `implicit_prior` lives here. That is a reveal-game convention the
        #: harness enforces, not a field this library knows about, and the
        #: distinction is the point: the format carries it without acquiring an
        #: opinion about it.
        self.metadata: dict = {}
        self._observed = None

    #: identity ----------------------------------------------------------

    @property
    def name(self) -> str:
        """Display name: decorator-written content, and safe to reassign.

            v.name = "Alice took the key"

        Assigning goes through the graph, which moves the name index with it. It
        did not always, and after a rename the subscript failed on the current
        name while the obsolete one still resolved.

        A property rather than a `graph.rename()` method, because `v.name = x` is
        the spelling that already existed and the one a decorator reaches for.
        Putting rename on the graph would have left that spelling in place and
        still broken.

        Names stay unique within a graph, exactly as `add` requires: a rename
        able to do what `add` forbids would leave the index unable to represent
        the result.
        """
        return self._name

    @name.setter
    def name(self, new: str) -> None:
        if self._graph is None:
            self._name = new
        else:
            self._graph._rename(self, new)

    @property
    def id(self) -> str:
        """Stable opaque identity.  Read-only once the variable is in a graph.

        The graph assigns it on insert and the document format references it, so
        rewriting it would strand every reference *and* the graph's own index --
        the same failure `name` used to have, in the one field whose whole purpose
        is not to move. Before a variable joins a graph it can still be set, which
        is how a caller supplies an id of its own.
        """
        return self._id

    @id.setter
    def id(self, new: str) -> None:
        if self._graph is not None:
            raise ValueError(
                f"{self._name!r} already has id {self._id!r} and belongs to a "
                "graph; ids are stable by construction. That stability is what "
                "lets a consumer rename and describe nodes without invalidating "
                "references: set `name` or `description` instead."
            )
        self._id = new

    #: states ------------------------------------------------------------

    @property
    def is_binary(self) -> bool:
        """Whether the states are Python's own `False` and `True`.

        Compared by IDENTITY, not equality: `True == 1` and `False == 0`, so
        `states=(0, 1)` would otherwise report as binary and inherit every
        boolean convenience while holding numbers.
        """
        return len(self.states) == 2 and all(
            s is b for s, b in zip(self.states, BINARY)
        )

    def index(self, state) -> int:
        """The position of `state` among this variable's states.

        States are looked up by VALUE. A position is not an accepted input.
        `states=(10, 20, 30)` means `index(10)` is 0 and `index(1)` is an error
        naming the states: it used to silently mean "the state at position 1",
        i.e. 20. Forbidding it removes that ambiguity for every state type at
        once. To iterate by position, use `Distribution.probabilities`.

        Booleans and non-booleans never match each other, even though Python says
        `True == 1`. Without that, `states=(0, 1, 2)` would let `index(False)`
        return 0, and a binary variable would accept `1` for `True`.
        """
        if state is None:
            raise ValueError(
                f"{short(self.name)!r}: None is not a state: it is reserved for an "
                "unobserved observation"
            )
        wanted_bool = isinstance(state, bool)
        for i, s in enumerate(self.states):
            if isinstance(s, bool) != wanted_bool:
                continue
            if s == state:
                return i
        if wanted_bool:
            raise ValueError(
                f"{short(self.name)!r} has states {self.states}; a bool is only meaningful "
                "for a variable whose states are True and False. (True == 1 in "
                "Python, so this would otherwise have silently matched a numeric "
                "state.)"
            )
        raise KeyError(
            f"{short(self.name)!r} has no state {state!r}; states are {self.states}. "
            "States are given by value, never by position."
        )

    #: observation -------------------------------------------------------

    @property
    def observed(self):
        """What this variable was observed to be, or `None` if it was not.

        A *direct* observation: the variable itself is known.  For an uncertain
        one, declare virtual evidence with `add_evidence` and observe that instead.
        """
        return None if self._observed is None else self.states[self._observed]

    @property
    def is_observed(self) -> bool:
        """Whether this was observed: the safe spelling of the truthiness test.

        `None` and `False` are both falsy, so `if v.observed:` cannot tell "not
        observed" from "observed to be False".
        """
        return self._observed is not None

    def observe(self, state) -> "Variable":
        """Record that this variable was observed to be `state`.  Returns self.

            ill.observe(True)                    # ill itself is known
            ill.observe(None)                    # forget it again
            ill.evidence.observe(False)          # the test came back negative

        `observe` always observes its receiver, so which object you call it on is
        what says *what* was observed.  That is deliberate: observing `ill` and
        observing virtual evidence about `ill` give different posteriors,
        and nothing here has to infer which was meant.
        """
        self._observed = None if state is None else self.index(state)
        return self

    #: graph-bound conveniences -----------------------------------------

    @property
    def graph(self):
        if self._graph is None:
            raise ValueError(
                f"{short(self.name)!r} has not been added to a graph yet; use "
                "graph.add(variable) or graph.add_variable(name)"
            )
        return self._graph

    def causes(self, effect: "Variable", p_if=None, p_if_not=None) -> "Variable":
        """Declare that this variable causes `effect`.  Returns `effect`.

        With `p_if` / `p_if_not` it also sets the effect's CPD outright:
        P(effect | this) and P(effect | not this).  That is only well defined
        while this is the effect's *only* cause: with two causes there is no
        combination rule until you give one: so it raises otherwise rather
        than inventing one.
        """
        from .edges import Causal

        if p_if is not None or p_if_not is not None:
            if p_if is None or p_if_not is None:
                raise ValueError(
                    f"{short(self.name)!r}.causes({short(effect.name)!r}, ...): give both p_if and "
                    "p_if_not, or neither"
                )
            # checked BEFORE the edge is added, so this is the error you actually
            # meet rather than a later guard firing on the same mistake
            existing = [p for p in self.graph._parents(effect) if p is not self]
            if existing:
                others = ", ".join(short(p.name) for p in existing)
                raise ValueError(
                    f"cannot set {short(effect.name)!r} from the {short(self.name)!r} edge alone: "
                    f"it is also caused by {others}. Two causes need a rule for how "
                    f"they combine, which two numbers cannot express: set "
                    f"{short(effect.name)!r}'s CPD over all its causes instead."
                )
            # build and validate before mutating, so a bad pair does not leave a
            # dangling edge behind
            from .cpd import Table
            cpd = Table(effect, (self,), {(True,): p_if, (False,): p_if_not})
            self.graph.add_edge(self, effect, Causal)
        else:
            self.graph.add_edge(self, effect, Causal)
            return effect
        self.graph._cpds[id(effect)] = cpd
        return effect

    def add_evidence(self, label: str = "evidence", *, p_if: float = None,
                     p_if_not: float = None, outcomes=None, table=None,
                     id: str = None):
        """Declare that an observation of this variable is possible.

        This is Pearl's VIRTUAL EVIDENCE. The word is not in the method name,
        which is short on purpose, but it is what to search for.

        Hangs a childless `Evidence` node off this one and returns it. Declaring
        the possibility changes nothing until somebody observes it.

        Binary, the usual case: `p_if = P(observation positive | this is true)`
        and `p_if_not = P(observation positive | this is false)`.

        Categorical: pass `outcomes` and a `table` giving one distribution over
        them per state of this variable, in `self.states` order, for an
        channel that can come back inconclusive. Only the number of outcomes
        differs.

        A variable carries at most one, which is a modelling constraint rather
        than a convenience: virtual evidence models the uncertainty of OBSERVING
        a variable, not additional facts about it. Two eyewitnesses are two
        eyewitness variables, each with its own channel. Wanting a second channel
        is the signal that a second thing needs modelling.

        `label` only names the node, for display and for addressing it as
        `graph.by_name(f"{this.name}:{label}")`. It is not how you reach it.

        `id` sets the node's stable id, for a producer that has an id convention
        of its own. An id is read-only once a variable is in a graph, by
        construction, so it has to be given here or not at all: the alternative
        is rewriting ids in an emitted document, which means mirroring every
        id-valued field of the format, edges and `cpds.variable` and
        `cpd.parents` and the KEYS of `weights` and both ends of a gate. That
        mirror breaks silently the day the format grows another such field, so it
        belongs here rather than in a caller.
        """
        from .evidence import Evidence

        # FIRST, before anything else: an evidence node cannot itself carry one.
        # This check used to live in add_edge, which runs AFTER the node has been
        # inserted, so a failure here left an orphan in the graph forever: and
        # there is no removal API. Everything that can fail must precede
        # everything that mutates, and "before" means before the first mutation,
        # not before the first mutation in this function.
        if isinstance(self, Evidence):
            raise ValueError(
                f"{short(self.name)!r} is an observation, so it cannot carry one of its "
                f"own. What an observation reads is directly observable: "
                f"{self.name}.observe(...) records it. If you want to model "
                f"uncertainty ABOUT the reading, that is a new explicit "
                f"variable (its calibration, say) with {short(self.name)!r} among its "
                "effects."
            )

        graph = self.graph
        name = f"{self.name}:{label}"
        if self.has_evidence:
            raise ValueError(
                f"{short(self.name)!r} already has virtual evidence "
                f"({short(self.evidence.name)!r}). "
                "A variable carries at most one, so that `.evidence` always means the "
                "same thing. For a second source of evidence, add an ordinary effect "
                "with causes() and observe that."
            )
        binary = p_if is not None or p_if_not is not None
        categorical = outcomes is not None or table is not None
        if binary == categorical:
            raise ValueError(
                f"{short(self.name)!r}.add_evidence({label!r}): give either "
                "p_if/p_if_not (a binary observation) or outcomes/table (a "
                "categorical one), not both and not neither"
            )
        if binary:
            if p_if is None or p_if_not is None:
                raise ValueError(
                    f"{short(self.name)!r}.add_evidence({label!r}): give both p_if and "
                    "p_if_not, or neither"
                )
            if not self.is_binary:
                raise ValueError(
                    f"{short(self.name)!r}.add_evidence({label!r}): p_if/p_if_not describe "
                    f"an observation of a TRUE/FALSE variable, but {short(self.name)!r} has "
                    f"states {self.states}. Give outcomes and a table with one "
                    f"distribution per state of {short(self.name)!r}."
                )
            node = Evidence(self, label, name, id=id)
        else:
            if outcomes is None or table is None:
                raise ValueError(
                    f"{short(self.name)!r}.add_evidence({label!r}): a categorical "
                    "observation needs both outcomes and table"
                )
            node = Evidence(self, label, name, states=tuple(outcomes),
                            id=id)

        # Build and validate the CPD BEFORE touching the graph. Everything above
        # is checks; everything below is mutation. A failure between the two used
        # to leave the node and edge behind, with has_evidence already True, and
        # no removal API to undo it.
        from .cpd import CPT, Table
        if binary:
            cpd = Table(node, (self,), {(True,): p_if, (False,): p_if_not})
        else:
            cpd = CPT(causes=[self], table=table).build(node, (self,))

        graph._insert(node)
        graph.add_edge(self, node)
        # `builtins.id`, because the parameter named `id` shadows it here. The
        # parameter keeps that name to match `Variable(name, id=...)` and
        # `Evidence(..., id=...)`, which is the spelling the rest of the public
        # surface uses, so the disambiguation belongs at this one call rather
        # than in the signature.
        graph._cpds[builtins.id(node)] = cpd
        return node

    @property
    def evidence(self):
        """The virtual-evidence node of this variable.

            ill.evidence.observe("negative")

        A variable has at most one. That is a modelling constraint, not a
        namespacing convenience: virtual evidence models the uncertainty of
        *observing* this variable, not additional facts about it. A second
        source of evidence is a second thing to model: an explicit variable
        with its own channel. See `add_evidence`.
        """
        from .evidence import Evidence
        for c in self.graph._children(self):
            if isinstance(c, Evidence):
                return c
        raise ValueError(
            f"{short(self.name)!r} has no virtual evidence; declare it first with "
            f"{self.name}.add_evidence(p_if=..., p_if_not=...)"
        )

    @property
    def has_evidence(self) -> bool:
        """Whether virtual evidence has been declared: checks without raising."""
        from .evidence import Evidence
        return any(isinstance(c, Evidence) for c in self.graph._children(self))

    def constitutes(self, node: "Variable") -> "Variable":
        """Declare that this variable is part of what `node` *means*.

        Returns `node`.  The target must be a `Definition` variable, and all of
        its incoming edges must be constitutive: so a node is either defined by
        its inputs or caused by them, never both.
        """
        from .edges import Constitutive
        self.graph.add_edge(self, node, Constitutive)
        return node

    #: the reachability order ---------------------------------------------

    def is_effect_of(self, other: "Variable") -> bool:
        """Is there a directed path from `other` to this variable?

        The DAG's reachability partial order, and the honest answer has THREE
        outcomes rather than two: this one is downstream, `other` is downstream,
        or neither, which happens for two co-effects of a common cause and for
        any pair with no directed path between them. Both predicates return
        False in that third case, and asking both is how you detect it:

            indeterminate = not a.is_effect_of(b) and not a.is_cause_of(b)

        There is deliberately no method for that. "Unrelated" would be read as
        disconnected, and the real state is an indeterminate CAUSAL relation, so
        a name for it would be either ambiguous or long enough that spelling out
        the two calls is clearer.

        CONSTITUTIVE EDGES COUNT. A definitional node is reachable from its
        constituents, so `d.is_effect_of(c)` is True where `c` constitutes `d`,
        even though a constituent is not a cause and a definition is not later in
        time than what it is made of. This is the one thing the feature request
        did not settle, and the reason to include them is that the order being
        asked for is a DEPENDENCY order: a definition cannot be settled before
        its constituents are, and the directed cycles this is used to prevent are
        cycles through edges of either kind. The predicate names say cause and
        effect because that is what almost every edge in a real graph is; read
        them as "upstream" and "downstream" at a definitional node.

        Not memoised, on purpose. A graph is mutable -- `add_edge` changes
        reachability -- so a cache would need invalidating on every edge, and an
        invalidation bug here returns a confident wrong answer. A walk per query
        is O(V + E); if that ever matters, a transitive closure rebuilt on
        mutation is the fix, not a lazy cache.
        """
        other = self._other(other)
        # STRICT. `_reaches` answers its own start with True, which is right for
        # the cycle check that uses it and wrong here: a variable is not its own
        # effect, and without this guard `a > a` came back True.
        return other is not self and self.graph._reaches(other, self)

    def is_cause_of(self, other: "Variable") -> bool:
        """Is there a directed path from this variable to `other`?

        The inverse of `is_effect_of`. See it for the third outcome and for how
        constitutive edges are treated.
        """
        other = self._other(other)
        return other is not self and self.graph._reaches(self, other)

    def _other(self, other) -> "Variable":
        """`other`, checked. Comparing across graphs is meaningless rather than
        merely unsupported: there is no path between them in either graph, so
        False would be a true-looking answer to a question that does not apply."""
        if not isinstance(other, Variable):
            raise TypeError(
                f"a variable can only be compared with another variable, not "
                f"with {type(other).__name__}"
            )
        if self._graph is None or other._graph is None:
            raise ValueError(
                "the causal order is a property of a graph, and "
                f"{short((self if self._graph is None else other).name)!r} is not "
                "in one yet. Add it with add_variable or add first."
            )
        if other._graph is not self._graph:
            raise ValueError(
                f"{short(self.name)!r} and {short(other.name)!r} are in different "
                "graphs, so neither is upstream of the other and neither is "
                "indeterminate with it: the question does not apply."
            )
        return other

    #: Comparison is TEMPORAL: greater means later, i.e. downstream.
    #:
    #: Not the arrow. `a > b` means b -> ... -> a, which reads backwards against
    #: the symbol, and that cost was taken deliberately. `causes` already spells
    #: the arrow and is the thing that CREATES the edge, so giving `>` the same
    #: meaning would put the arrow in the API twice in a weaker spelling. And
    #: every order a reader has already met -- dates, versions, numbers -- puts
    #: earlier and smaller together, so `sorted()` on a chain comes out in the
    #: direction they expect.
    #:
    #: INDETERMINATE PAIRS RAISE rather than returning False. Returning False
    #: both ways is what `set` does for non-subsets, and it makes `sorted()`
    #: silently produce an arbitrary total order out of a partial one: measured
    #: on a three-node chain plus one unconnected node, 6 of 24 input orderings
    #: came out contradicting an edge the comparison itself knew about. Raising
    #: turns that into a TypeError. Measured across 3974 random 6-node DAGs and
    #: every input permutation of each, every wrong sort had compared an
    #: indeterminate pair, so the raise fires on all of them.

    def __gt__(self, other) -> bool:
        # A strict order is irreflexive, so a variable is simply not after
        # itself. Raising here would be a confusing message about a pair that is
        # one variable.
        if self is self._other(other):
            return False
        if self.is_effect_of(other):
            return True
        if self.is_cause_of(other):
            return False
        raise TypeError(self._indeterminate(other))

    def __lt__(self, other) -> bool:
        if self is self._other(other):
            return False
        if self.is_cause_of(other):
            return True
        if self.is_effect_of(other):
            return False
        raise TypeError(self._indeterminate(other))

    def __ge__(self, other) -> bool:
        return self is self._other(other) or self.__gt__(other)

    def __le__(self, other) -> bool:
        return self is self._other(other) or self.__lt__(other)

    # __eq__ is NOT defined and must not be. Identity is by object throughout --
    # two variables with the same name are two variables -- and an __eq__ built
    # on this order would make a pair of co-effects neither equal nor ordered,
    # which is true of the order and false of the objects.

    def _indeterminate(self, other) -> str:
        return (
            f"{short(self.name)!r} and {short(other.name)!r} are in an "
            "INDETERMINATE causal relation: there is no directed path either "
            "way, so neither is before the other. This is a real answer and not "
            "a missing feature -- two co-effects of a common cause genuinely have "
            "no order. Ask with is_effect_of / is_cause_of, which return False "
            "here instead of raising. If this came from sorted(), it is the "
            "error doing its job: a partial order cannot be sorted, and "
            "graph.topological_order() is the linear extension you want."
        )

    def set_prior(self, value) -> None:
        """P(this).  Only for an uncaused variable: see `CausalGraph.set_prior`."""
        self.graph._set_prior(self, value)

    def set_cpd(self, spec) -> None:
        """P(this | its causes).  See `CausalGraph.set_cpd` for what `spec` may be."""
        self.graph._set_cpd(self, spec)

    def _additive_cpd(self, doing: str):
        """This node's CPD, if it is the family that has a baseline."""
        try:
            cpd = self.cpd
        except KeyError:
            # `graph._cpd` raises rather than returning None, so this is the
            # path a caller takes before writing any numbers at all.
            raise ValueError(
                f"{short(self.name)!r} has no CPD yet, so there is no baseline "
                "to set. Give it one first, with set_cpd() or set_prior()."
            ) from None
        if not hasattr(cpd, "set_baseline"):
            leak = " Its `leak` is the same idea for this family." \
                if hasattr(cpd, "leak") else ""
            raise ValueError(
                f"{short(self.name)!r} has a {type(cpd).__name__}, which has no "
                f"baseline to {doing}. A baseline is P(child) with every parent "
                "absent, which only the additive family states as a single "
                f"number.{leak}"
            )
        return cpd

    def set_baseline(self, probability: float) -> None:
        """Set P(this) with every parent absent, as a PROBABILITY.

        The same unit `set_prior` takes, because it is the same kind of claim:
        what this node is worth before any of its causes do anything.
        """
        self._additive_cpd("set").set_baseline(probability)

    @property
    def parents(self) -> "tuple[Variable, ...]":
        return self.graph._parents(self)

    @property
    def children(self) -> "tuple[Variable, ...]":
        return self.graph._children(self)

    @property
    def cpd(self):
        return self.graph._cpd(self)

    @property
    def gates(self) -> tuple:
        """The gates on this node's CPD, which may be none.

        ALWAYS A TUPLE, whatever family the node has and even before it has a
        CPD at all. `cpd.gates` exists only on the additive family, so reaching
        through the CPD means a try/except or an isinstance check at every call
        site just to ask whether a node has gates. Walking a graph is the normal
        way to ask, and most nodes you walk past are not additive.

        Each gate names the `source` that drives it and the parent whose edge it
        `modulates`:

            [(g.source.id, g.modulates.id) for g in node.gates]
        """
        try:
            cpd = self.cpd
        except KeyError:
            return ()
        return tuple(getattr(cpd, "gates", ()) or ())

    @property
    def gate_sources(self) -> "tuple[Variable, ...]":
        """The parents of this node that gate, rather than carrying evidence.

        `parents` cannot answer this and should not try: a gate source IS a
        parent, because the arithmetic needs it to be, so it belongs in that
        list. What was missing is the other half, which is which of them are
        there to gate. The ordinary causal parents are the difference:

            gating = set(node.gate_sources)
            causal = [p for p in node.parents if p not in gating]

        A source that drives two gates on the same node appears once.
        """
        seen, out = set(), []
        for gate in self.gates:
            if id(gate.source) not in seen:
                seen.add(id(gate.source))
                out.append(gate.source)
        return tuple(out)

    def posterior(self, observations=None, engine=None):
        """P(this | evidence).

        `engine` picks one explicitly: see `engines`. The default comes from the
        graph's `engine_config`, and its default is `auto`, which here means
        variable elimination -- it touches only what the question needs and its
        peak memory is one clique.
        """
        from .query import posterior
        return posterior(self.graph, self, observations, engine=engine)

    def __repr__(self) -> str:
        if self.is_binary:
            return f"Variable({self.name!r})"
        return f"Variable({self.name!r}, states={self.states!r})"


class Definition(Variable):
    """A variable that *is* its constituents rather than being caused by them.

    "Someone took the key" is definitional over "A took it", "B took it", "C took
    it": it does not happen *because of* them, it is another way of saying them.
    Its incoming edges must all be constitutive, and a constitutive edge may
    point nowhere else.

    It carries no prior, and the reason is structural rather than a count of
    free parameters: a prior IS the zero-parent CPD, and a definitional node has
    constituents by construction, so it has parents and cannot have one. That
    reason survives `leak`, which does give a definitional CPD a free parameter
    and would break any argument from parameter counting.
    """

    __slots__ = ()
