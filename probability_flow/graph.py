"""The causal graph.

A `CausalGraph` is a DAG of `Variable`s whose edges mean cause -> effect, plus
one CPD per variable conditioned on that variable's parents.

Two things this deliberately does *not* have:

- No node types.  Nothing marks a variable as the hypothesis, the target, or
  the root.  Which variable you are asking about is an argument to
  `posterior()`, not a property of the graph, so there is no node-type field
  that could drift out of step with the structure.  `roots()` means exactly
  "parentless", and nothing else competes for the word.
- No separate prior field.  A prior is the zero-parent CPD.  See `cpd.py`.

Structure comes before parameters: adding a parent to a variable that already has
a CPD is an error, because that CPD was written against a different set of
parents.  Getting told immediately beats discovering it at query time.
"""

from __future__ import annotations

import warnings

from .cpd import CPD, CPT, Table
from .edges import Causal, Constitutive, Edge
from .logical import _bind as _bind_unbound
from .variable import BINARY, Definition, Variable, short


class CausalGraph:
    def __init__(self, name: "str | None" = None):
        #: What this graph is about, as a title or as the question under debate.
        #: Optional, display only, and never interpreted: it reaches the `repr`,
        #: `to_text`, `render` and the document's `name` field, and nothing
        #: reads it back. Both shipped examples use a question rather than a
        #: title, which is a convention of those documents and not of the format.
        self.name = name
        self._variables: "list[Variable]" = []
        self._by_name: "dict[str, Variable]" = {}
        self._position: "dict[int, int]" = {}
        self._by_id: "dict[str, Variable]" = {}
        #: EVERY ID THIS GRAPH HAS EVER ISSUED, including ones whose variable
        #: has since been removed. `_by_id` is not enough on its own: removing
        #: the LAST variable freed its id, and the next auto-assigned one took
        #: it back, so a decoration or an external reference keyed to the old
        #: `v2` would silently attach to a different proposition. Ids are the
        #: schema every external reference uses, so a removed one is retired.
        self._issued: "set[str]" = set()
        #: Free-form provenance emitted at the top of a document: library
        #: version, generator identity, and a seed where one exists. The seed is
        #: what makes "regenerate the affected twelve" possible instead of
        #: "regenerate everything".
        self.produced_by: dict = {}
        #: The one explicit extension point on the graph. Round-trips VERBATIM
        #: and the library ascribes no meaning to anything inside it. Distinct
        #: from `produced_by`, which answers "what made this file"; this answers
        #: whatever the consumer needs it to, and the library does not ask.
        self.metadata: dict = {}
        #: Settings for the engine that answers queries about this graph. A real
        #: validated field rather than a corner of `metadata`, because the
        #: library READS it, and `metadata` promises the library reads nothing.
        #:
        #: Known keys are validated; unknown ones are preserved and ignored. See
        #: the format document for why that is not an inconsistency with the
        #: strict-key rule: an unknown key elsewhere changes the ANSWER, an
        #: unknown setting here changes the METHOD.
        #:
        #: NOTHING HONOURS THESE YET. The engine they configure is #12. They
        #: round-trip and validate today so that documents can be written
        #: against them before it lands; they do not change any number.
        self.engine_config: dict = {}
        self._hypothesis: "Variable | None" = None
        self._parent_list: "dict[int, list[Variable]]" = {}
        self._child_list: "dict[int, list[Variable]]" = {}
        self._cpds: "dict[int, CPD]" = {}
        self._edges: "dict[tuple[int, int], Edge]" = {}

    #: structure ---------------------------------------------------------

    def add_variable(self, name, states=BINARY) -> Variable:
        """Create a variable and add it.  Returns it, so it can be named inline."""
        return self.add(Variable(name, states))

    def add(self, variable: Variable) -> Variable:
        """Add a variable to this graph.  Returns it.

        An `Evidence` node cannot be added here: see `Variable.add_evidence`.
        """
        from .evidence import Evidence
        if isinstance(variable, Evidence):
            raise ValueError(
                f"{short(variable.name)!r} is an Evidence node: add it with "
                f"{variable.about.name}.add_evidence(...) rather than by hand. "
                "A variable carries at most one, and that is a modelling "
                "constraint rather than a namespacing convenience: virtual "
                "evidence models the uncertainty of OBSERVING a variable, not "
                "additional facts about it. A second source of evidence is a "
                "second thing to model: an explicit variable with its own channel."
            )
        return self._insert(variable)

    def _insert(self, variable: Variable) -> Variable:
        """Insert without the Evidence guard.

        Module-internal, and deliberately not a flag on `add`: a private keyword
        argument in a public signature is positional-or-keyword, so `add(ev, True)`
        defeated the guard, and left an orphan behind, which is the same
        mutation-leak class the guard exists to prevent.
        """
        if variable.name in self._by_name:
            raise ValueError(f"a variable named {short(variable.name)!r} is already here")
        if variable.id is None:
            # The next UNUSED vN, not v{count}. Those differ as soon as any id
            # was set explicitly: a document whose evidence node is not the last
            # variable used to hand the reader an auto id that was already
            # taken, so the graph could not round-trip at all.
            n = len(self._variables)
            while f"v{n}" in self._by_id or f"v{n}" in self._issued:
                n += 1
            variable.id = f"v{n}"
        if variable.id in self._by_id:
            raise ValueError(
                f"a variable with id {variable.id!r} is already here "
                f"({short(self._by_id[variable.id].name)!r})"
            )
        if variable._graph is not None:
            raise ValueError(
                f"{short(variable.name)!r} already belongs to another graph; a variable "
                "belongs to exactly one"
            )
        variable._graph = self
        self._variables.append(variable)
        self._by_name[variable.name] = variable
        self._by_id[variable.id] = variable
        self._issued.add(variable.id)
        self._position[id(variable)] = len(self._variables) - 1
        self._parent_list[id(variable)] = []
        self._child_list[id(variable)] = []
        return variable

    def add_definition(self, name, states=BINARY) -> Definition:
        """Create a `Definition` variable and add it.  See `variable.Definition`."""
        return self.add(Definition(name, states))

    def add_edge(self, cause: Variable, effect: Variable, kind=Causal) -> Edge:
        """Add an edge `cause -> effect`, of `kind` (a subclass of `Edge`).

        Returns the edge.  Defaults to `Causal`, which is what `causes()` uses.
        """
        self._require(cause)
        self._require(effect)
        if cause is effect:
            raise ValueError(f"{short(cause.name)!r} cannot cause itself")
        if cause in self._parent_list[id(effect)]:
            raise ValueError(
                f"{short(cause.name)!r} -> {short(effect.name)!r} is already here. If you meant to "
                f"give it strengths, set {short(effect.name)!r}'s CPD: causes(p_if=...) "
                "only creates the edge and its CPD together, so it cannot add "
                "numbers to an edge that already exists."
            )
        from .evidence import Evidence
        if isinstance(cause, Evidence):
            raise ValueError(
                f"{short(cause.name)!r} is an observation, so it cannot cause anything. "
                "Observations are leaves: that is what makes an unobserved one "
                "cost nothing and change nothing."
            )
        if self._reaches(effect, cause):
            raise ValueError(
                f"{short(cause.name)!r} -> {short(effect.name)!r} would close a cycle "
                f"({short(effect.name)!r} already causes {short(cause.name)!r}); a causal graph "
                "must be acyclic"
            )
        edge = kind(cause, effect)
        self._check_kind(edge, effect)
        # Both lists are kept in VARIABLE-POSITION order, not edge-insertion
        # order. Parent order is semantically load-bearing: it is the nesting
        # order of a table's rows and the key order of a positional dict: so
        # leaving it dependent on the sequence the edges happened to be added in
        # made the same graph serialise two ways. Position order is a function of
        # the graph. Both variables are already in the graph here, so their
        # positions are fixed and this sort is stable for the life of the edge.
        parents = sorted([*self._parent_list[id(effect)], cause], key=self._position_of)
        children = sorted([*self._child_list[id(cause)], effect], key=self._position_of)
        # An extension can reject the new parent. Keep the edge out of all
        # three indexes until the CPD accepts the proposed parent order.
        self._reconcile_cpd(effect, cause, tuple(parents))
        self._parent_list[id(effect)] = parents
        self._child_list[id(cause)] = children
        self._edges[(id(cause), id(effect))] = edge
        return edge

    def _reconcile_cpd(self, effect: Variable, added: Variable,
                       parents: tuple[Variable, ...]) -> None:
        """Extend or clear the effect's CPD before installing a new edge.

        Extend where the extension is the identity, clear where it is not.
        An additive form takes a new term at weight 0.0 and every answer it gave
        before is unchanged; a table would gain rows nobody wrote, and a
        logical CPD would gain an input that changes the proposition. So the
        rule is per-CPD, and it follows from the arithmetic rather than being a
        list of class names.

        Clearing is safe because the downstream guard already exists: a variable
        with no CPD fails `check()` and every query, loudly. A warning that goes
        unread cannot turn into a quietly wrong answer: only into an error at
        the next question.
        """
        cpd = self._cpds.get(id(effect))
        if cpd is None:
            return
        # A warning can itself be raised as an exception. Issue it before
        # replacing or clearing the original CPD.
        if cpd.extensible:
            extended = cpd.extended_to(parents)
            note = cpd.extension_note(added)
            if note:
                warnings.warn(
                    f"{short(effect.name)!r} gained the parent "
                    f"{short(added.name)!r}, and its {type(cpd).__name__} "
                    f"{note}",
                    stacklevel=4,
                )
            self._cpds[id(effect)] = extended
            return
        warnings.warn(
            f"{short(effect.name)!r} gained the parent {short(added.name)!r}, "
            f"and its {type(cpd).__name__} was CLEARED: "
            f"{cpd.clearing_reason()}. Set a new CPD for {short(effect.name)!r} "
            f"over ({', '.join(short(p.name) for p in parents)}); until you do, "
            "every query on this graph will fail.",
            stacklevel=4,
        )
        del self._cpds[id(effect)]

    def remove_edge(self, cause: Variable, effect: Variable) -> None:
        """Remove the edge `cause -> effect`, and the effect CPD's term for it.

        THE CPD IS ASKED TO DROP THE PARENT, not rewritten from outside. Only
        the family knows its own shape: an additive CPD loses a term and any
        gate that touched either end, a conjunction loses a constituent, a noisy
        family loses a factor, and a table cannot lose anything without somebody
        choosing which slice survives, so it is cleared with a warning.

        That division is the whole point. A caller editing the SERIALISED form
        has to know that `weights` is a dict and `gates` is a list and that a
        logical CPD keeps its inputs under `constituents` with no `parents` key
        at all. Getting one of those wrong writes a document that still loads,
        because the orphaned gate re-creates the edge it names, and the removal
        then silently did not happen.
        """
        self._require(cause)
        self._require(effect)
        from .evidence import Evidence
        if isinstance(effect, Evidence):
            raise ValueError(
                f"{short(effect.name)!r} is a virtual-evidence node and "
                f"{short(cause.name)!r} is what it is evidence ABOUT, so this "
                "edge is what makes it evidence at all. Remove the evidence "
                f"node itself with remove_variable({short(effect.name)!r}), or "
                f"remove {short(cause.name)!r} and it goes too."
            )
        if self._edges.get((id(cause), id(effect))) is None:
            raise ValueError(
                f"there is no edge {short(cause.name)!r} -> {short(effect.name)!r} "
                "to remove. Edges are directed, so check the direction: "
                f"{short(effect.name)!r} -> {short(cause.name)!r} "
                + ("DOES exist." if self._edges.get((id(effect), id(cause)))
                   else "does not either.")
            )
        self._drop_edge(cause, effect)

    def _drop_edge(self, cause: Variable, effect: Variable) -> None:
        """Remove an edge without the Evidence guard.

        Module-internal, and split out for the same reason `_insert` is split
        from `add`: `remove_variable` has to take an evidence node's own edge
        with it, and the public guard exists to stop a CALLER doing that on its
        own and leaving evidence about nothing behind.
        """
        del self._edges[(id(cause), id(effect))]
        self._parent_list[id(effect)] = [
            p for p in self._parent_list[id(effect)] if p is not cause]
        self._child_list[id(cause)] = [
            c for c in self._child_list[id(cause)] if c is not effect]
        self._reconcile_cpd_dropped(effect, cause)

    def remove_variable(self, variable: Variable) -> None:
        """Remove a variable, its virtual evidence, and every edge touching either.

        IDS ARE NEVER REUSED OR RENUMBERED. The ids in a document are the keys
        every external reference uses, so a removal that renumbered would be
        schema-breaking rather than merely surprising. Removing `n3` leaves
        `n4` as `n4`, and a later `add_variable` takes the next id that has
        never been used rather than the hole.

        Virtual evidence goes with the variable it is about. It models the
        uncertainty of OBSERVING that variable, so keeping it afterwards would
        leave a node that is evidence about nothing.
        """
        self._require(variable)
        if variable is self._hypothesis:
            raise ValueError(
                f"{short(variable.name)!r} is this graph's hypothesis, so "
                "removing it would leave the graph with nothing to be about. "
                "Set `graph.hypothesis` to another variable first if that is "
                "what you mean."
            )
        from .evidence import Evidence
        doomed = [variable]
        if not isinstance(variable, Evidence) and variable.has_evidence:
            doomed.append(variable.evidence)
        for victim in doomed:
            # Copy both lists first: removing an edge mutates them.
            for parent in list(self._parent_list[id(victim)]):
                self._drop_edge(parent, victim)
            for child in list(self._child_list[id(victim)]):
                self._drop_edge(victim, child)
        for victim in doomed:
            self._variables.remove(victim)
            del self._by_name[victim.name]
            del self._by_id[victim.id]
            self._cpds.pop(id(victim), None)
            self._parent_list.pop(id(victim), None)
            self._child_list.pop(id(victim), None)
            self._position.pop(id(victim), None)
            victim._graph = None
        # POSITIONS ARE AN INTERNAL ORDERING, NOT THE SCHEMA IDS. Parent lists
        # are sorted by position so that the same graph always serialises one
        # way, so the index has to stay dense after a removal. `variable.id` is
        # untouched by this.
        for i, remaining in enumerate(self._variables):
            self._position[id(remaining)] = i

    def _reconcile_cpd_dropped(self, effect: Variable, dropped: Variable) -> None:
        """The effect just lost a parent. Reduce its CPD, or clear it.

        The mirror of `_reconcile_cpd`, and deliberately the same shape: reduce
        where the reduction is the only thing the author could have meant, clear
        where it is not. Clearing is safe for the same reason it is on the way
        in, which is that a variable with no CPD fails `check()` and every query
        rather than answering with something nobody wrote.
        """
        cpd = self._cpds.get(id(effect))
        if cpd is None:
            return
        parents = tuple(self._parent_list[id(effect)])
        if cpd.reducible:
            self._cpds[id(effect)] = cpd.reduced_to(parents)
            note = cpd.reduction_note(dropped)
            if note:
                warnings.warn(
                    f"{short(effect.name)!r} lost the parent "
                    f"{short(dropped.name)!r}, and its {type(cpd).__name__} "
                    f"{note}",
                    stacklevel=4,
                )
            return
        del self._cpds[id(effect)]
        warnings.warn(
            f"{short(effect.name)!r} lost the parent {short(dropped.name)!r}, "
            f"and its {type(cpd).__name__} was CLEARED: "
            f"{cpd.reduction_reason()}. Set a new CPD for {short(effect.name)!r} "
            f"over ({', '.join(short(p.name) for p in parents) or 'nothing'}); "
            "until you do, every query on this graph will fail.",
            stacklevel=4,
        )

    @staticmethod
    def _check_kind(edge: Edge, effect: Variable) -> None:
        """The constitutive invariant, enforced as each edge arrives.

        Two rules that amount to one: a constitutive edge must point into a
        definitional node, and a definitional node's incoming edges must all be
        constitutive.  So a node's incoming edges are either all constitutive or
        none are.
        """
        target_is_definitional = isinstance(effect, Definition)
        edge_is_constitutive = isinstance(edge, Constitutive)
        if edge_is_constitutive and not target_is_definitional:
            raise ValueError(
                f"constitutive edge {short(edge.source.name)!r} -> {short(effect.name)!r}: "
                f"{short(effect.name)!r} is not definitional. A constitutive edge says the "
                "source is part of what the target MEANS, which only makes sense for "
                "a definitional node. Create it with add_definition(), or use "
                "causes() if this is an ordinary cause."
            )
        if target_is_definitional and not edge_is_constitutive:
            raise ValueError(
                f"{edge.kind} edge {short(edge.source.name)!r} -> {short(effect.name)!r}: "
                f"{short(effect.name)!r} is definitional, so everything pointing into it "
                "must be constitutive. A definitional node is what its constituents "
                "mean, so it cannot also be caused. Use constitutes()."
            )

    def _reaches(self, start: Variable, goal: Variable) -> bool:
        """Is `goal` downstream of `start`?"""
        seen, stack = set(), [start]
        while stack:
            v = stack.pop()
            if v is goal:
                return True
            if id(v) in seen:
                continue
            seen.add(id(v))
            stack.extend(self._child_list[id(v)])
        return False

    #: parameters --------------------------------------------------------

    def _set_prior(self, variable: Variable, value) -> None:
        """P(variable), for a variable with no causes.

        Raises if it has any, since a caused variable's probability depends on its
        causes, so a bare prior for it would be meaningless.  Use `set_cpd`.
        """
        self._require(variable)
        if isinstance(variable, Definition):
            raise ValueError(
                f"{short(variable.name)!r} is definitional, so it has no prior of its own: "
                "it is whatever its constituents are. Give it a CPD over them."
            )
        parents = self._parent_list[id(variable)]
        if parents:
            raise ValueError(
                f"{short(variable.name)!r} is caused by "
                f"{', '.join(short(p.name) for p in parents)}, so it has no prior of its "
                "own: give it a CPD conditioned on its causes via set_cpd()"
            )
        if not variable.is_binary and isinstance(value, (int, float)) \
                and not isinstance(value, bool):
            raise ValueError(
                f"{short(variable.name)!r} has states {variable.states}, so its prior is "
                f"one probability per state, not a single number. Pass a sequence "
                f"of {len(variable.states)} probabilities summing to 1, in the "
                f"order the states are declared."
            )
        self._cpds[id(variable)] = Table.prior(variable, value)

    def _set_cpd(self, variable: Variable, cpd_or_rows) -> None:
        """P(variable | its causes).

        Accepts any of:

        - a `CPT` builder: rows named by condition, order-independent;
        - a mapping keyed by tuples of parent STATES, in the order the causes
          were added (states by value; a position is never an input);
        - a list of `(conditions, value)` pairs, the same thing `CPT.when` takes;
        - a ready-made `CPD` (a compact parameterised form, say).
        """
        self._require(variable)

        # A GATE NAMES ITS SOURCE, so the edge it implies is drawn here rather
        # than left to the author.
        #
        # THIS IS NOT A PARAMETERS CALL INVENTING STRUCTURE, which is the
        # objection it looks like. `Gate(u, modulates=a)` states that u bears on
        # this node; the edge is that statement's mechanical consequence, not a
        # relationship nobody mentioned. Structure before parameters still holds
        # for everything a CPD does NOT name.
        #
        # Declaring a gate and stopping used to raise, and the refusal told the
        # author to draw an edge the renderer then HIDES: a gate that carries no
        # weight of its own gets no arrow to the child, it gets a switch wired
        # into the edge it modulates. So the author was being asked to write a
        # line whose only visible effect was to stop an error.
        for gate in getattr(cpd_or_rows, "gates", ()) or ():
            if not any(p is gate.source
                       for p in self._parent_list[id(variable)]):
                self.add_edge(gate.source, variable)

        parents = tuple(self._parent_list[id(variable)])
        if isinstance(cpd_or_rows, CPT):
            cpd = cpd_or_rows.build(variable, parents)
        elif isinstance(cpd_or_rows, list):
            builder = CPT()
            for entry in cpd_or_rows:
                try:
                    conditions, value = entry
                except (TypeError, ValueError):
                    raise TypeError(
                        f"CPD for {short(variable.name)!r}: expected (conditions, value) "
                        f"pairs, got {entry!r}"
                    ) from None
                builder.when(conditions, value)
            cpd = builder.build(variable, parents)
        elif isinstance(cpd_or_rows, CPD):
            cpd = cpd_or_rows
            if cpd.child is None:
                # An UNBOUND form: logical.*, noisy.*. These are
                # written before the node is known, because the node is the thing
                # they define, so binding is part of set_cpd rather than of
                # construction.
                cpd = _bind_unbound(cpd, variable, parents)
            elif cpd.child is not variable:
                raise ValueError(
                    f"that CPD is for {short(cpd.child.name)!r}, not {short(variable.name)!r}"
                )
            if tuple(cpd.parents) != parents:
                # Same set, different order: permute it, exactly as
                # CPT(causes=[...], table=...) is permuted. Every CPD class here
                # names its own parents, so the order it was authored in is not
                # an input. Parent order is the graph's (variable position), and
                # asking an author to match it would be a puzzle with no answer
                # in the model. See CPD.reorder.
                cpd = cpd.reorder(parents)
            cpd.validate()
        else:
            cpd = Table(variable, parents, cpd_or_rows)
        self._cpds[id(variable)] = cpd

    def _cpd(self, variable: Variable) -> CPD:
        self._require(variable)
        try:
            return self._cpds[id(variable)]
        except KeyError:
            raise KeyError(f"{short(variable.name)!r} has no CPD yet") from None

    #: interchange -------------------------------------------------------

    def to_json(self, *, indent: int = 2) -> str:
        """Serialise to a JSON document.  See `probability_flow.serialize`."""
        from .serialize import to_json
        return to_json(self, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> "CausalGraph":
        """Build a graph from a JSON document."""
        from .serialize import from_json
        return from_json(text)

    #: asking -----------------------------------------------------------

    def _posterior(self, query: Variable, observations=None, engine=None):
        """P(query | evidence).  The same call as `inference.posterior`."""
        from .query import posterior
        return posterior(self, query, observations, engine=engine)

    def marginals(self, observations=None, engine=None):
        """P(v | evidence) for every variable.

        `engine` picks one explicitly: see `engines`. The default comes from
        `engine_config`, and its default is `auto`, which here means a junction
        tree -- every marginal from two message passes rather than one sweep each.
        """
        from .query import marginals
        return marginals(self, observations, engine=engine)

    def render(self, observations=None, **kwargs):
        """Draw the graph.  Returns the matplotlib axes.  See `viz.render`.

            graph.render(probabilities="bar", instruments="ring")
            graph.render(styles={"v0": {"presence": "hidden"}})
            graph.render(dpi=300, legend=True)

        The legend is off by default: most of these go into something that
        explains itself, and a caller who wants one asks.

        A method rather than a function because the graph is the subject, not an
        argument. `viz.render` stays importable: the optional-matplotlib guard
        lives there, in one place, and this only forwards.
        """
        from .viz import render
        return render(self, observations, **kwargs)

    #: queries about shape ----------------------------------------------

    @property
    def hypothesis(self) -> "Variable | None":
        """Which question this document was built to ask, or None.

        A pointer at the DOCUMENT'S PURPOSE, and deliberately not a property of
        the node it names. `there are no node types` still holds exactly as it
        did: the named variable behaves like any other, carries no marking, and
        `posterior` still takes its query as an argument. Nothing here is read
        by inference.

        The distinction is the one that got `type: "root"` rejected: that claimed
        something about a NODE, where this claims something about the file. A
        graph with no hypothesis is a perfectly good graph, which is why it is
        optional: a skeleton awaiting decoration has no question yet.
        """
        return self._hypothesis

    @hypothesis.setter
    def hypothesis(self, variable) -> None:
        if variable is not None:
            self._require(variable)
        self._hypothesis = variable

    @property
    def variables(self) -> "tuple[Variable, ...]":
        return tuple(self._variables)

    def __len__(self) -> int:
        return len(self._variables)

    def __iter__(self):
        return iter(self._variables)

    def __contains__(self, variable) -> bool:
        return isinstance(variable, Variable) and id(variable) in self._parent_list

    def by_id(self, id: str) -> Variable:
        """Look a variable up by its stable id.  `g[id]` is the same call."""
        try:
            return self._by_id[id]
        except KeyError:
            raise KeyError(
                f"no variable with id {id!r}; this graph has "
                f"{sorted(self._by_id) or 'none'}"
            ) from None

    @staticmethod
    def _listing(items) -> str:
        """One quoted item per line. These lists are node names, which are whole
        sentences, so a comma-joined run of them is unreadable in a traceback."""
        items = sorted(items)
        if not items:
            return "This graph has none."
        return "This graph has:\n" + "\n".join(f"  - {i!r}" for i in items)

    def by_name(self, name: str) -> Variable:
        """Look a variable up by its display name.

        Names are decorator-written content and they move; `by_name` is therefore
        the lookup that can go stale *for the caller* even though the index behind
        it is correct. Reach for `g[id]` when you have somewhere to keep an id.
        """
        try:
            return self._by_name[name]
        except KeyError:
            pass
        if name in self._by_id:
            raise KeyError(
                f"{name!r} is an ID, not a name. Use g[{name!r}] or "
                f"by_id({name!r}): it is {short(self._by_id[name].name)!r}."
            ) from None
        raise KeyError(
            f"no variable named {name!r}. {self._listing(self._by_name)}"
        ) from None

    def __getitem__(self, ident: str) -> Variable:
        """`g["v0"]`: look a variable up by its stable id.

        The subscript takes ids, not names. The canonical accessor uses the
        canonical key: an id is the only thing that survives what a consumer does
        to a document, while a name is content a decorator rewrites. Name lookup
        is still here, spelled `by_name`.

        A key that means either would have to resolve a collision silently, and
        one key with two meanings and no error raised is the `type: "root"`
        mistake and the `lr`-meaning-an-odds-ratio mistake. Two of those is
        enough.
        """
        try:
            return self._by_id[ident]
        except KeyError:
            pass
        if ident in self._by_name:
            raise KeyError(
                f"{ident!r} is a NAME, not an id: the subscript takes ids. "
                f"Use by_name({ident!r}), or g[{self._by_name[ident].id!r}]."
            ) from None
        raise KeyError(
            f"no variable with id {ident!r}. {self._listing(self._by_id)}"
        ) from None

    def _reassign_id(self, variable: Variable, new: str) -> None:
        """Move a variable's id, and its key in the index, together.

        Module-internal and used by exactly one caller: the reader, restoring an
        evidence node's id from the document. `add_evidence` builds and inserts in
        one call, so the node is already in the graph with an auto-assigned id by
        the time the document's id is known.

        The reader used to write `node.id = vid` and then `g._by_id[vid] = node`
        by hand, which left the auto-assigned key behind pointing at the same
        node: an id index with a phantom entry, the same shape as the stale name
        key. It went unnoticed because the auto id usually happens to equal the
        document's.
        """
        if new != variable._id:
            clash = self._by_id.get(new)
            if clash is not None and clash is not variable:
                raise ValueError(
                    f"cannot give {short(variable.name)!r} the id {new!r}: it belongs to "
                    f"{short(clash.name)!r}"
                )
            self._by_id.pop(variable._id, None)
            variable._id = new
        self._by_id[new] = variable

    def _rename(self, variable: Variable, new: str) -> None:
        """Move a variable's name, and its key in the index, together.

        Called by `Variable.name`'s setter, which is the only supported way to
        rename. Keeping the index write here rather than in `Variable` is
        deliberate: the graph owns the index, so there is one place that can
        leave it inconsistent.
        """
        if new == variable._name:
            return
        clash = self._by_name.get(new)
        if clash is not None and clash is not variable:
            raise ValueError(
                f"cannot rename {variable._name!r} to {new!r}: a variable with "
                f"that name is already here (id {clash.id!r}). Names are unique "
                "within a graph: `add` refuses a duplicate, and a rename that "
                "could do what `add` forbids would leave the name index unable to "
                "represent the result."
            )
        self._by_name.pop(variable._name, None)
        self._by_name[new] = variable
        variable._name = new

    def _position_of(self, variable: Variable) -> int:
        """Where a variable sits in insertion order: the graph's own ordering."""
        return self._position[id(variable)]

    def _parents(self, variable: Variable) -> "tuple[Variable, ...]":
        self._require(variable)
        return tuple(self._parent_list[id(variable)])

    def _children(self, variable: Variable) -> "tuple[Variable, ...]":
        self._require(variable)
        return tuple(self._child_list[id(variable)])

    def roots(self) -> "tuple[Variable, ...]":
        """The uncaused variables: exactly the ones that carry a prior."""
        return tuple(v for v in self._variables if not self._parent_list[id(v)])

    def edges(self) -> "tuple[Edge, ...]":
        """Every edge, as `Edge` objects, in the order they were added."""
        return tuple(self._edges.values())

    def edge(self, cause: Variable, effect: Variable) -> Edge:
        """The edge from `cause` to `effect`."""
        try:
            return self._edges[(id(cause), id(effect))]
        except KeyError:
            raise KeyError(
                f"no edge {short(cause.name)!r} -> {short(effect.name)!r}"
            ) from None

    def topological_order(self) -> "tuple[Variable, ...]":
        """Causes before effects.  Ties broken by insertion order, so it is stable."""
        remaining = {id(v): len(self._parent_list[id(v)]) for v in self._variables}
        order, ready = [], [v for v in self._variables if remaining[id(v)] == 0]
        while ready:
            v = ready.pop(0)
            order.append(v)
            for c in self._child_list[id(v)]:
                remaining[id(c)] -= 1
                if remaining[id(c)] == 0:
                    ready.append(c)
        if len(order) != len(self._variables):   # unreachable: add_edge blocks cycles
            raise AssertionError("graph contains a cycle")
        return tuple(order)

    #: completeness ------------------------------------------------------

    @property
    def is_complete(self) -> bool:
        return not self.missing_cpds()

    def missing_cpds(self) -> "tuple[Variable, ...]":
        return tuple(v for v in self._variables if id(v) not in self._cpds)

    def check(self) -> None:
        """Raise unless the graph is ready to be queried."""
        if not self._variables:
            raise ValueError("this graph has no variables")
        for v in self._variables:
            if isinstance(v, Definition) and not self._parent_list[id(v)]:
                raise ValueError(
                    f"{short(v.name)!r} is definitional but nothing constitutes it. A thing "
                    "defined by nothing is not defined."
                )
        from .logical import Logical
        for v in self._variables:
            cpd = self._cpds.get(id(v))
            if isinstance(cpd, Logical) and not cpd.parents:
                raise ValueError(
                    f"{short(v.name)!r} has a {type(cpd).__name__} over no "
                    "inputs. Declaring the operator before the constituents is "
                    "fine, but something has to constitute the node before it "
                    "can be asked anything."
                )
        missing = self.missing_cpds()
        if missing:
            names = ", ".join(repr(short(v.name)) for v in missing)
            raise ValueError(
                f"{len(missing)} variable(s) still need a CPD: {names}. "
                "Uncaused variables take set_prior(); caused ones take set_cpd()."
            )
        for v in self._variables:
            cpd = self._cpds[id(v)]
            if tuple(cpd.parents) != v.parents:
                raise ValueError(
                    f"CPD for {short(v.name)!r} has parents "
                    f"{[short(p.name) for p in cpd.parents]}, but the graph has "
                    f"{[short(p.name) for p in v.parents]} in variable order."
                )
            cpd.validate()

    def _require(self, variable) -> None:
        if not isinstance(variable, Variable):
            raise TypeError(f"expected a Variable, got {type(variable).__name__}")
        if id(variable) not in self._parent_list:
            raise ValueError(
                f"{short(variable.name)!r} is not in this graph (a Variable belongs to the "
                "graph it was added to; two variables with the same name are two "
                "variables)"
            )

    def __repr__(self) -> str:
        label = f" {self.name!r}" if self.name else ""
        return (
            f"<CausalGraph{label}: {len(self._variables)} variables, "
            f"{len(self.edges())} edges"
            f"{'' if self.is_complete else ', incomplete'}>"
        )
