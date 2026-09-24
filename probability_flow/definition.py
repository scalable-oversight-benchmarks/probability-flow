"""Definitional CPDs: a node that *is* a predicate over its constituents.

    theft = g.add_definitional('someone_took_it')
    for s in (alice, bob, carol):
        s.constitutes(theft)
    theft.set_cpd(Definition(exactly(1), over=[alice, bob, carol]))

**Every operator here is a predicate on the COUNT of satisfied constituents.**
That is one observation rather than five, and it is what makes the set
extensible, the complexity polynomial, and the vacuity check a single line
instead of a table of special cases.

    all_of       count == n          any_of       count >= 1
    at_least(k)  count >= k          at_most(k)   count <= k
    exactly(k)   count == k

**There is no `xor`, and `exactly(1)` is what you want instead.** `xor` is only
`exactly(1)` at n = 2; generalised to n > 2 it is *parity*, so on three suspects
it calls "all three did it" true. It is a special case of an operator that is
here, not an operator that is missing.

**Why a class and not a table.** A table lets you write `1e-6` into a cell the
definition makes impossible, and that near-zero is a different object from a
zero: it collapses the deduction when it is comparable to the probability of the
definition firing at all. Here you do not author cells, so the zeros are exact
by construction rather than by validation -- the same move that let the gate
avoid needing a zero. It also *names the operator*, which a table cannot: a
reader of a raw table has to infer AND from exactly-one in order to put the node
into words, and a negated constituent is invisible entirely.

**`leak` is the one number that needs checking.** It is P(node | the definition
is NOT satisfied) -- the noisy-OR sense of the word, a background route to the
conclusion that does not go through the definition. What makes a leak safe is
not that it is small but that it is small *relative to the probability of the
definition firing*: with `C = A AND B` at prior `p`, the behaviour depends on
`leak / p^2` and nothing else. At `p = 0.5` a leak of `0.01` gives `0.98`, a
correct slightly-leaky answer; at `p = 0.001` the same *ratio* means a leak of
`1e-6`, and `1e-6` there would instead destroy the deduction. A declared leak is
fine because someone picked it and can check it against that ratio. An inherited
`1e-12` is not, and cannot be authored here at all.

`leak = 0.0` is the default and stays exactly representable. It has to: the
strength of a completed deduction caps at `log2(prior / leak)` bits, so every
leak anyone would plausibly write puts a ceiling on it.

**Exceptions -- the definition holding but the conclusion failing -- are not a
parameter here, deliberately.** Model the exception as a node: a pure
conjunction `D` feeding `D' = D AND NOT X`. See "interposing a node" in the
format document; this is the third place that idiom appears. The reason is about
what the benchmark is for rather than about parsimony: **an anonymous exception
probability is a claim nobody can contest, whereas an exception node is a claim a
debater can attack.** "The exception applies here" is exactly the move the
protocol exists to elicit, and burying it in a CPD parameter takes it out of the
game.

Complexity: `all_of` and `any_of` are O(D). A general count predicate is O(D^2)
by forward-backward over the count distribution, O(D log D) by FFT. Against the
2^D of an explicit table that is the win either way -- but it is not O(D), and
the difference is worth stating rather than discovering.

**This class emits probabilities and never takes a logarithm.** That is a
constraint, not an accident. The tempting later move -- "unify AND with noisy-OR,
they are both just weights" -- would put it into the additive log-odds form,
where a weight of zero is `log 0` and a `-inf` can meet a `+inf` from another
edge. That path stays closed by construction.
"""

from __future__ import annotations

from .cpd import CPD

_REQUIRED = object()


class Operator:
    """A predicate on the number of satisfied constituents.

    Constructed through `all_of`, `any_of`, `at_least`, `exactly`, `at_most`
    rather than directly -- the name is what gets serialised, so it is not a
    free-text field.
    """

    __slots__ = ("name", "k")

    def __init__(self, name: str, k=None):
        self.name = name
        self.k = k

    def satisfied(self, count: int, n: int) -> bool:
        if self.name == "all":
            return count == n
        if self.name == "any":
            return count >= 1
        if self.name == "at_least":
            return count >= self.k
        if self.name == "exactly":
            return count == self.k
        if self.name == "at_most":
            return count <= self.k
        raise ValueError(f"unknown operator {self.name!r}")

    def __eq__(self, other):
        return (isinstance(other, Operator)
                and (self.name, self.k) == (other.name, other.k))

    def __hash__(self):
        return hash((self.name, self.k))

    def __repr__(self) -> str:
        return self.name if self.k is None else f"{self.name}({self.k})"


all_of = Operator("all")
any_of = Operator("any")


def _counted(name):
    def make(k):
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError(f"{name}(k) needs an integer k, got {k!r}")
        if k < 0:
            raise ValueError(f"{name}(k) needs k >= 0, got {k}")
        return Operator(name, k)
    make.__name__ = name
    return make


at_least = _counted("at_least")
exactly = _counted("exactly")
at_most = _counted("at_most")

OPERATORS = {
    "all": lambda k: all_of,
    "any": lambda k: any_of,
    "at_least": at_least,
    "exactly": exactly,
    "at_most": at_most,
}


class Definition(CPD):
    """P(node | constituents) = the operator holds, else `leak`.

        Definition(all_of, over=[a, b])
        Definition(exactly(1), over=[alice, bob, carol])
        Definition(all_of, over=[(alice, True), (bob, False)], leak=1e-4)
        Definition(any_of, over=[(temp, {'hot', 'very_hot'}), (wind, True)])

    A constituent is a variable together with the states that *satisfy* it. For
    a binary variable that defaults to `True`; for anything else it is required,
    because there is no state a three-way variable obviously means. The same
    field covers negation (`(bob, False)`) and multi-state membership, which is
    one mechanism where it could easily have been two.

    Only *symmetric* structure lives here: the operator sees a count, so
    `A and (B or C)` is not expressible and is not meant to be. Interpose a node.
    """

    __slots__ = ("child", "parents", "operator", "leak", "_satisfying")

    def __init__(self, operator: Operator, over, leak: float = 0.0):
        if not isinstance(operator, Operator):
            raise TypeError(
                f"operator must be one of all_of, any_of, at_least(k), "
                f"exactly(k), at_most(k); got {operator!r}"
            )
        over = list(over)
        if not over:
            raise ValueError(
                "a definition needs at least one constituent: a node defined "
                "over nothing is a constant, not a definition"
            )

        parents, satisfying = [], []
        for entry in over:
            variable, when = entry if isinstance(entry, tuple) else (entry, _REQUIRED)
            parents.append(variable)
            satisfying.append(_satisfying_indices(variable, when))
        if len({id(p) for p in parents}) != len(parents):
            raise ValueError(
                "a constituent appears twice; a node has one edge per parent, so "
                "a repeat would double-count it in the operator's tally"
            )

        n = len(parents)
        verdicts = {operator.satisfied(c, n) for c in range(n + 1)}
        if len(verdicts) == 1:
            always = verdicts.pop()
            raise ValueError(
                f"{operator!r} over {n} constituent(s) is "
                f"{'always' if always else 'never'} satisfied, so the node does not "
                "depend on them at all. That is a constant, not a definition -- "
                "check k."
            )

        if not 0.0 <= leak < 1.0:
            raise ValueError(
                f"leak must be in [0, 1) (got {leak}); it is P(node | the "
                "definition is NOT satisfied), and a leak of 1 would make the "
                "definition irrelevant."
            )

        self.child = None                 # set by set_cpd, via `for_child`
        self.parents = tuple(parents)
        self.operator = operator
        self.leak = float(leak)
        self._satisfying = tuple(satisfying)

    # -- the graph binds a child to it -------------------------------------

    def for_child(self, child):
        """Bind to `child`.  A `Definition` is written before the node is known."""
        if not child.is_binary:
            raise ValueError(
                f"{child.name!r} has states {child.states}; a definition is a "
                "predicate, which is true or false. A multi-state node is not "
                "defined by one -- give it a Table, or model the predicate as a "
                "binary node of its own."
            )
        self.child = child
        return self

    def distribution(self, assignment):
        count = sum(
            1 for i, a in enumerate(assignment) if a in self._satisfying[i]
        )
        if self.operator.satisfied(count, len(self.parents)):
            return (0.0, 1.0)
        # Exactly 0.0 when leak is 0.0 -- structurally, not by validation.
        return (1.0 - self.leak, self.leak)

    def restricted_to(self, constituents):
        """This definition as a judge sees it when only `constituents` are shown.

        **The operator over what is revealed, and nothing else.** Not
        interpolated, not bounded: "A and B and C, with only A and B revealed,
        becomes A and B." The result is an ordinary unbound `Definition` over
        the smaller set, so the revealed subgraph is an ordinary graph.

        **Note the asymmetry with an unrevealed CAUSE, because a reader will
        assume one rule generalises to the other.** An unrevealed cause of an
        additive node **keeps its term**, interpolated into the baseline. An
        unrevealed constituent of a definitional node **loses its term**
        entirely. Two different rules, both deliberate.

        **`all` and `any` only.** A count predicate is refused rather than
        computed, and that is not a scope decision -- it is that restricting one
        is not well defined. `any` is `count >= 1`, which does not mention `n` at
        all; `all` is `count == n`, which restricts to "all of the ones shown",
        the honest weakening. Every `k`-predicate ties its meaning to a
        particular `n`: `exactly(2)` over three constituents and `exactly(2)`
        over two are different claims -- the second says the hidden constituent
        is false, which nobody asserted. Silently re-reading `k` against a new
        denominator would produce a plausible number that means something else.
        """
        if self.operator.k is not None:
            raise ValueError(
                f"{self.operator!r} cannot be restricted to a revealed subset. "
                f"`k` is counted against a particular number of constituents, so "
                f"{self.operator!r} over {len(self.parents)} and over "
                f"{len(list(constituents))} are different claims -- the smaller "
                "one asserts the hidden constituents are unsatisfied, which "
                "nobody said. Only all_of and any_of restrict: any_of is "
                "count >= 1, which never mentions n, and all_of restricts to "
                "'all of the ones shown'."
            )
        # Matched by STABLE ID, not by object identity, because the revealed
        # subgraph is a different graph with different Variable objects -- and an
        # id surviving that is exactly what the id scheme is for. Falls back to
        # object identity for variables that have not been added to a graph yet.
        wanted = list(constituents)
        mine = {(p.id if p.id is not None else id(p)): i
                for i, p in enumerate(self.parents)}
        keys = [(p.id if p.id is not None else id(p)) for p in wanted]
        stray = [p.name for p, k in zip(wanted, keys) if k not in mine]
        if stray:
            raise ValueError(
                f"{stray} are not constituents of this definition; a revealed "
                "subset can only be a subset. Matching is by stable id, so a "
                "variable from another graph works only if it carries the same "
                "id -- which it does when both graphs come from one document."
            )
        if not wanted:
            raise ValueError(
                "a definition over no revealed constituents is a constant, not a "
                "definition; a node with nothing revealed is not shown at all"
            )
        out = Definition.__new__(Definition)
        out.child = None                        # rebound by set_cpd
        out.operator = self.operator
        out.leak = self.leak
        out.parents = tuple(wanted)
        out._satisfying = tuple(self._satisfying[mine[k]] for k in keys)
        return out

    def reorder(self, parents):
        order = self._permutation(parents)
        out = Definition.__new__(Definition)
        out.child = self.child
        out.operator = self.operator
        out.leak = self.leak
        out.parents = tuple(parents)
        out._satisfying = tuple(self._satisfying[i] for i in order)
        return out

    def satisfying_states(self, parent):
        """The states of `parent` that satisfy it, as values rather than indices."""
        i = self.parents.index(parent)
        return tuple(parent.states[j] for j in self._satisfying[i])

    def __repr__(self) -> str:
        who = ", ".join(
            f"{p.name}={'/'.join(repr(s) for s in self.satisfying_states(p))}"
            for p in self.parents
        )
        leak = f", leak={self.leak}" if self.leak else ""
        name = self.child.name if self.child is not None else "?"
        return f"Definition({name!r} = {self.operator!r} of [{who}]{leak})"


def _satisfying_indices(variable, when):
    """Which of `variable`'s states satisfy this constituent, as indices."""
    if when is _REQUIRED:
        if not variable.is_binary:
            raise ValueError(
                f"{variable.name!r} has states {variable.states}, so 'satisfied' "
                "is not obvious -- say which states count, e.g. "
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
            f"no state of {variable.name!r} satisfies the constituent, so it can "
            "never contribute; drop it rather than writing it in as dead weight"
        )
    indices = []
    for state in when:
        i = variable.index(state)         # by value, and it raises on a stranger
        if i in indices:
            raise ValueError(
                f"state {state!r} of {variable.name!r} is listed twice")
        indices.append(i)
    if len(indices) == len(variable.states):
        raise ValueError(
            f"every state of {variable.name!r} satisfies the constituent, so it is "
            "always counted and the operator cannot see it. Drop it, or name the "
            "states that actually count."
        )
    return tuple(sorted(indices))


def _bind(cpd, child, parents):
    """Bind an unbound CPD to `child`, constituents permuted into `parents` order.

    Shared by `Definition`, `NoisyAnd` and `NoisyOr` -- every form written before
    the node exists, because the node is the thing it defines.

    Each of them **names its own order**: every constituent is written with the
    variable it is about. So the order it was authored in is not an input, exactly
    as it is not for `CPT(causes=[...], table=...)`. Requiring the author to match
    the graph's own parent order would be a puzzle with no answer in the model.
    """
    declared = {id(p) for p in cpd.parents}
    actual = {id(p) for p in parents}
    if declared != actual:
        missing = [p.name for p in parents if id(p) not in declared]
        extra = [p.name for p in cpd.parents if id(p) not in actual]
        raise ValueError(
            f"the {type(cpd).__name__} for {child.name!r} is over "
            f"[{', '.join(p.name for p in cpd.parents)}] but its "
            f"constituents are [{', '.join(p.name for p in parents)}]"
            + (f"; missing {missing}" if missing else "")
            + (f"; not a constituent: {extra}" if extra else "")
            + ". Every constituent edge must appear, and only those."
        )
    order = [cpd.parents.index(p) for p in parents]
    cpd.parents = tuple(parents)
    cpd._satisfying = tuple(cpd._satisfying[i] for i in order)
    return cpd.for_child(child)
