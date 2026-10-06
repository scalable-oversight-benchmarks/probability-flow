"""Logical CPDs: a deterministic function of how many parents are satisfied.

    theft = g.add_definition("someone_took_it")
    for s in (alice, bob, carol):
        s.constitutes(theft)
    theft.set_cpd(logical.Exactly(1, over=[alice, bob, carol]))

    logical.And        every constituent      logical.AtLeast(k)   at least k
    logical.Or         at least one           logical.Exactly(k)   exactly k
                                              logical.AtMost(k)    at most k

`noisy.And` and `noisy.Or` are the probabilistic counterparts: same shapes, with
each input allowed to misfire.

LOGICAL IS NOT THE SAME CLAIM AS DEFINITIONAL, and the two used to share a name.
Definition is a property of a NODE: its parents constitute it rather than cause
it, which the constitutive edge kinds and the `definitional` label encode. Logical
is a property of a CPD: the numbers are a deterministic function of a count. They
travel together often and are independent in both directions. A definitional node
may carry a hand-written table, and a node with purely causal parents may carry a
logical CPD, which is just a noiseless mechanism.

There is no Xor. It is Exactly(1) at two constituents; past two it is parity,
which would call "all three suspects did it" true.

Why a class rather than a hand-written table: a table lets you write 1e-6 into a
cell the operator makes impossible, and that near-zero is a different object from
a zero. Here you do not author cells, so the zeros are exact by construction. It
also names the operator, which a table cannot, so a consumer can word the node
without reconstructing its kind from the rows.

`leak` is P(node | the operator does NOT hold): a background route to the
conclusion that does not pass through it. What makes a leak safe is not that it
is small but that it is small relative to the operator firing. For C = A AND B at
prior p the behaviour depends on leak / p**2, so the same 1e-6 is harmless at
p = 0.5 and fatal at p = 0.001. Default 0.0, and exactly representable: the
strength of a completed deduction caps at log2(prior / leak).

Exceptions, where the operator holds but the conclusion fails, are deliberately
not a parameter. Model them as a node: D' = D AND NOT X. An anonymous exception
probability is a claim nobody can contest; an exception node is a claim a debater
can attack.
"""

from __future__ import annotations

from .cpd import CPD
from .variable import short

_REQUIRED = object()


class Logical(CPD):
    """P(node | inputs) = 1 where the operator holds, else `leak`.

    A constituent is a variable together with the states that satisfy it. For a
    binary variable that defaults to True; for anything else it is required,
    since no state of a three-way variable is obviously the satisfying one. The
    same field covers negation and membership:

        And(over=[alice, (bob, False), (temp, {"hot", "very_hot"})])

    Only symmetric structure lives here. The operator sees a count, so
    A and (B or C) is not expressible and is not meant to be: interpose a node.

    Subclasses supply `holds`, the serialised `operator` name, and whether they
    survive partial reveal.
    """

    __slots__ = ("child", "parents", "leak", "_satisfying")

    #: The `operator` value in the JSON. Set by each subclass.
    operator = None

    #: Whether `restricted_to` works. See its docstring for why only And and
    #: Or qualify.
    restrictable = False

    def __init__(self, over=(), leak: float = 0.0):
        over = list(over)
        parents, satisfying = [], []
        for entry in over:
            variable, when = entry if isinstance(entry, tuple) else (entry, _REQUIRED)
            parents.append(variable)
            satisfying.append(_satisfying_indices(variable, when))
        if len({id(p) for p in parents}) != len(parents):
            raise ValueError(
                "a constituent appears twice; a node has one edge per parent, so "
                "a repeat would count it twice"
            )

        n = len(parents)
        verdicts = {self.holds(c, n) for c in range(n + 1)} if n else {None}
        if n and len(verdicts) == 1:
            raise ValueError(
                f"{self!s} over {n} constituent(s) is always "
                f"{verdicts.pop()}, so the node does not depend on them. That is "
                "a constant, not a definition."
            )
        if not 0.0 <= leak < 1.0:
            raise ValueError(
                f"leak must be in [0, 1) (got {leak}); it is P(node | the "
                "definition is not satisfied), and 1 would make the definition "
                "irrelevant"
            )

        self.child = None                 # bound by set_cpd
        self.parents = tuple(parents)
        self.leak = float(leak)
        self._satisfying = tuple(satisfying)

    # -- the predicate -----------------------------------------------------

    def holds(self, count: int, n: int) -> bool:
        """Whether `count` of `n` satisfied constituents satisfies this operator."""
        raise NotImplementedError

    def distribution(self, assignment):
        count = 0
        for i, a in enumerate(assignment):
            if a in self._satisfying[i]:
                count += 1
        if self.holds(count, len(self.parents)):
            return (0.0, 1.0)
        # Exactly 0.0 when leak is 0.0, structurally rather than by validation.
        return (1.0 - self.leak, self.leak)

    #: binding, ordering, reveal -----------------------------------------

    def for_child(self, child):
        """Bind to `child`. A definition is written before the node exists."""
        if not child.is_binary:
            raise ValueError(
                f"{short(child.name)!r} has states {child.states}; a definition is a "
                "predicate, so it is true or false. Give a multi-state node a "
                "Table, or model the predicate as a binary node of its own."
            )
        self.child = child
        return self

    @property
    def extensible(self):
        """Whether a new input can be added without inventing anything.

        The same property as `restrictable`, and for the same reason. And is
        `count == n` and Or is `count >= 1`, so both mean the same thing over
        any set: adding an input needs no new number, only the input. Every k
        counts against a particular n, so extending one silently re-reads k
        against a new denominator, exactly as restricting one does.

        Note this is a weaker test than the one IndependentEvidence passes.
        There, extending is the IDENTITY: LR 1.0 changes no answer. Here it
        changes answers, and should: you added a constituent to a conjunction.
        What matters is that there is nothing to invent, so the result is the
        only thing the author could have meant.
        """
        return self.restrictable

    def extended_to(self, parents):
        """This CPD over `parents`, which adds inputs to its current set."""
        known = {self._key(p): i for i, p in enumerate(self.parents)}
        satisfying = []
        for p in parents:
            k = self._key(p)
            if k in known:
                satisfying.append(self._satisfying[known[k]])
                continue
            if not p.is_binary:
                raise ValueError(
                    f"{short(p.name)!r} has states {p.states}, so which of them "
                    f"satisfies {short(self.child.name)!r} is not obvious. Set a "
                    "new CPD naming them, e.g. "
                    f"{type(self).__name__}(over=[..., ({p.name}, {p.states[-1]!r})])."
                )
            satisfying.append(_satisfying_indices(p, _REQUIRED))
        out = type(self).__new__(type(self))
        out.child = self.child
        out.leak = self.leak
        out.parents = tuple(parents)
        out._satisfying = tuple(satisfying)
        if hasattr(self, "k"):
            out.k = self.k
        return out

    def reorder(self, parents):
        return self._respun(parents, self._permutation(parents))

    def validate(self) -> None:
        """O(parents), not O(2**parents).

        The base implementation walks every row, which is the right check for a
        `Table`, whose rows are whatever somebody typed. Here every row is `(1 - leak,
        leak)` or its complement, with `leak`
        already required to be in `[0, 1)`.

        This is not a relaxation. A predicate on a count cannot produce an invalid row. The
        parameters are checked in
        `__init__` and the child is checked in `for_child`, and those are the only
        inputs a row is built from. There is a test that materialises small
        instances and runs the full walk against them, so the claim is measured
        rather than asserted.

        It matters because `set_cpd` calls this. Without it, attaching
        a logical CPD to a node costs 2**parents: measured at 2.0 seconds for
        eighteen parents, and hours at thirty.
        """
        pass

    def restricted_to(self, constituents):
        """This definition as a judge sees it when only `constituents` are shown.

        The operator over what is revealed, and nothing else: A and B and C with
        only A and B revealed becomes A and B. Not interpolated, not bounded.

        Note the asymmetry with an unrevealed CAUSE, which keeps its term folded
        into an additive node's baseline. An unrevealed constituent loses its
        term entirely. Two different rules.

        And and Or only. Restricting a count predicate is not ill-scoped
        but ill-defined: Or is count >= 1 and never mentions n, and And
        restricts to "all of the ones shown". Every k ties its meaning to a
        particular n, so Exactly(2) over three and over two are different
        claims, and the smaller one asserts the hidden constituent is
        unsatisfied.

        Constituents are matched by stable id, because the revealed subgraph is
        a different graph holding different Variable objects.
        """
        if not self.restrictable:
            raise ValueError(
                f"{self!s} cannot be restricted to a revealed subset: k counts "
                f"against a particular number of constituents, so {self!s} over "
                f"{len(self.parents)} and over {len(list(constituents))} are "
                "different claims. Only And and Or restrict."
            )
        wanted = list(constituents)
        mine = {self._key(p): i for i, p in enumerate(self.parents)}
        keys = [self._key(p) for p in wanted]
        stray = [p.name for p, k in zip(wanted, keys) if k not in mine]
        if stray:
            raise ValueError(
                f"{stray} are not constituents of this definition; a revealed "
                "subset can only be a subset. Matching is by stable id, so a "
                "variable from another graph works only if it carries the same "
                "one."
            )
        if not wanted:
            raise ValueError(
                "a definition over no revealed constituents is a constant, not "
                "a definition; a node with nothing revealed is not shown at all"
            )
        out = self._respun(wanted, [mine[k] for k in keys])
        out.child = None                  # it belongs to the revealed graph's node
        return out

    @staticmethod
    def _key(variable):
        return variable.id if variable.id is not None else id(variable)

    def _respun(self, parents, order):
        """A copy over `parents`, with the satisfying states carried across."""
        out = type(self).__new__(type(self))
        out.child = self.child
        out.leak = self.leak
        out.parents = tuple(parents)
        out._satisfying = tuple(self._satisfying[i] for i in order)
        if hasattr(self, "k"):
            out.k = self.k
        return out

    #: inspection --------------------------------------------------------

    def satisfying_states(self, parent):
        """The states of `parent` that satisfy it, as values rather than indices."""
        i = self.parents.index(parent)
        return tuple(parent.states[j] for j in self._satisfying[i])

    def __str__(self) -> str:
        return type(self).__name__

    def __repr__(self) -> str:
        who = ", ".join(
            f"{p.name}={'/'.join(repr(s) for s in self.satisfying_states(p))}"
            for p in self.parents
        )
        leak = f", leak={self.leak}" if self.leak else ""
        name = self.child.name if self.child is not None else "?"
        return f"{self!s}({name!r} = [{who}]{leak})"


class And(Logical):
    """Every constituent is satisfied."""

    __slots__ = ()
    operator = "and"
    restrictable = True

    def holds(self, count, n):
        return count == n

    def distribution(self, assignment):
        # Short-circuits: the first unsatisfied constituent settles it, so this
        # never counts the rest. Only And and Or can do that; a k
        # predicate needs the whole tally before it can answer.
        for i, a in enumerate(assignment):
            if a not in self._satisfying[i]:
                return (1.0 - self.leak, self.leak)
        return (0.0, 1.0)


class Or(Logical):
    """At least one constituent is satisfied."""

    __slots__ = ()
    operator = "or"
    restrictable = True

    def holds(self, count, n):
        return count >= 1

    def distribution(self, assignment):
        for i, a in enumerate(assignment):
            if a in self._satisfying[i]:
                return (0.0, 1.0)
        return (1.0 - self.leak, self.leak)


class _Counted(Logical):
    """A predicate on the count against a threshold `k`."""

    __slots__ = ("k",)

    def __init__(self, k, over, leak: float = 0.0):
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError(f"{type(self).__name__}(k) needs an integer k, got {k!r}")
        if k < 0:
            raise ValueError(f"{type(self).__name__}(k) needs k >= 0, got {k}")
        self.k = k
        super().__init__(over, leak)

    def clearing_reason(self) -> str:
        return (f"k counts against a particular number of inputs, so {self!s} "
                f"over {len(self.parents)} and over {len(self.parents) + 1} are "
                "different claims")

    def __str__(self) -> str:
        return f"{type(self).__name__}({self.k})"


class AtLeast(_Counted):
    """At least `k` constituents are satisfied."""

    __slots__ = ()
    operator = "at_least"

    def holds(self, count, n):
        return count >= self.k


class Exactly(_Counted):
    """Exactly `k` constituents are satisfied."""

    __slots__ = ()
    operator = "exactly"

    def holds(self, count, n):
        return count == self.k


class AtMost(_Counted):
    """At most `k` constituents are satisfied."""

    __slots__ = ()
    operator = "at_most"

    def holds(self, count, n):
        return count <= self.k


#: Serialised `operator` name to class. The reader's only lookup.
OPERATORS = {cls.operator: cls
             for cls in (And, Or, AtLeast, Exactly, AtMost)}


def _satisfying_indices(variable, when):
    """Which of `variable`'s states satisfy a constituent, as indices."""
    if when is _REQUIRED:
        if not variable.is_binary:
            raise ValueError(
                f"{short(variable.name)!r} has states {variable.states}, so 'satisfied' "
                f"is not obvious: say which states count, e.g. "
                f"({variable.name}, {variable.states[-1]!r}). Only a binary "
                "variable defaults to True."
            )
        when = (True,)
    elif isinstance(when, (list, tuple, set, frozenset)):
        when = tuple(when)
    else:
        when = (when,)                    # a single state, strings included

    if not when:
        raise ValueError(
            f"no state of {short(variable.name)!r} satisfies the constituent, so it can "
            "never contribute; drop it rather than writing it in as dead weight"
        )
    indices = []
    for state in when:
        i = variable.index(state)         # by value, and it raises on a stranger
        if i in indices:
            raise ValueError(
                f"state {state!r} of {short(variable.name)!r} is listed twice")
        indices.append(i)
    if len(indices) == len(variable.states):
        raise ValueError(
            f"every state of {short(variable.name)!r} satisfies the constituent, so the "
            "operator cannot see it. Drop it, or name the states that count."
        )
    return tuple(sorted(indices))


def _bind(cpd, child, parents):
    """Bind an unbound CPD to `child`, its inputs permuted into `parents` order.

    Shared by every form written before the node exists, because the node is the
    thing it describes: logical.*, noisy.* and IndependentEvidence. Each names
    its own inputs, so the order it was authored in is not an input.
    """
    if not cpd.parents and parents:
        # An input-less declaration: `logical.Or()` says "an OR of whatever
        # constitutes this node", so it adopts whatever is already there. The
        # constituents may also arrive afterwards, one at a time, and extend it.
        cpd = cpd.extended_to(parents)
    declared = {id(p) for p in cpd.parents}
    actual = {id(p) for p in parents}
    if declared != actual:
        missing = [short(p.name) for p in parents if id(p) not in declared]
        extra = [short(p.name) for p in cpd.parents if id(p) not in actual]
        raise ValueError(
            f"the {type(cpd).__name__} for {short(child.name)!r} is over "
            f"[{', '.join(short(p.name) for p in cpd.parents)}] but its inputs "
            f"are [{', '.join(short(p.name) for p in parents)}]"
            + (f"; missing {missing}" if missing else "")
            + (f"; not an input: {extra}" if extra else "")
            + ". Every input edge must appear, and only those."
        )
    return cpd.reorder(parents).for_child(child)
