"""Wide structured CPDs, as chains of small factors instead of one huge one.

D6. A `noisy.Or` over thirty causes is one line to write and 2**30 rows to
materialise, and the structured forms exist precisely so that node is writable.
An engine that flattens them is giving back the thing they were for.

WHAT IS DECOMPOSED, AND WHAT CANNOT BE
======================================
The families here are the ones whose RUNNING STATE IS ONE BIT. A noisy
disjunction only ever needs to know whether anything has fired yet, so the
parents can be chained: each link looks at the link before it and one parent, and
the whole node costs `k` factors of eight entries rather than one of `2**(k+1)`.
A noisy conjunction is the mirror, tracking whether everything so far has held.

**An additive CPD cannot be decomposed at all, and this is not a gap to fill
later.** Its running state is the partial sum of the weights, and with weights in
general position all `2**k` subset sums are distinct -- measured: 65,536 distinct
sums for sixteen parents. An auxiliary node carrying that sum needs one state per
value, so the "decomposition" is the table it was meant to avoid. Noisy-OR
decomposes because it is a causal-independence model; a logistic form is not one.

That bounds what D6 buys, and the bound is worth knowing: wide ADDITIVE nodes are
still exponential and no amount of engine work changes that. Making one cheap is a
modelling decision -- say it with a noisy family -- rather than an implementation
one.

WHERE THE COPY LIVES
====================
The rulings say decomposition happens on a working copy at solve time, never on
the authored graph, and that auxiliary nodes must be structurally incapable of
appearing as revealable. Both fall out of doing this in FACTOR space rather than
graph space: there is no copy of the graph at all, the auxiliaries exist only
inside a list of factors that the engine discards when it is done, and nothing
can reveal a thing that is not in any graph. It also avoids the deep copy per
query that the ruling flagged as a starting point rather than an answer.
"""

from __future__ import annotations

import math

from .factors import _NEG_INF, Factor

#: Below this many parents a chain costs more than the table it replaces: the
#: table is 2**(k+1) entries and the chain is about 8k, which cross over at four.
#: Measured rather than guessed, and the test pins the crossover.
MIN_PARENTS_TO_DECOMPOSE = 4


class Auxiliary:
    """A variable that exists only inside one engine run.

    Binary, unobservable, never in a graph, never serialised, and so never
    revealable -- which is the constraint the decomposition had to satisfy, met
    by construction rather than by a check somebody has to remember.
    """

    __slots__ = ("name", "states")

    def __init__(self, name):
        self.name = name
        self.states = (False, True)

    def __repr__(self) -> str:
        return f"Auxiliary({self.name!r})"


def _log(p: float) -> float:
    return math.log(p) if p > 0.0 else _NEG_INF


def _link(previous, parent, satisfied, child, rule) -> Factor:
    """One chain link, as a factor over (previous, parent, child).

    `rule(before, is_satisfied)` gives P(child is true), and it takes BOTH
    arguments on purpose. An earlier version took a "fire" value for the
    not-yet-settled case and a "carry" value for the settled one, which encodes
    the DISJUNCTION'S shape: a disjunction fires out of the not-yet-fired state
    and carries once fired. A conjunction is the other way round -- it continues
    out of the still-holding state and is dead once broken -- so that signature
    silently inverted both conjunctive families. Measured as 0.55 and 0.48 off
    the table they replace. The rule now sees the whole two-by-two.
    """
    logs = []
    for before in (0, 1):
        for state in range(len(parent.states)):
            p = rule(before, state in satisfied)
            logs.append(_log(1.0 - p))
            logs.append(_log(p))
    return Factor((previous, parent, child), logs)


def _output(previous, child, when_set, when_not) -> Factor:
    """The last link: the chain's boolean into the node itself.

    Always present, even where it is the identity, so every family has the same
    shape and only two numbers differ. It is what lets a leaky conjunction land on
    its leak rather than on zero, without the intermediate links having to know
    about the leak at all.
    """
    logs = []
    for held in (0, 1):
        p = when_set if held else when_not
        logs.append(_log(1.0 - p))
        logs.append(_log(p))
    return Factor((previous, child), logs)


def _chain(variable, cpd, satisfying, start, rule, when_set, when_not):
    """A chain over `cpd.parents`, ending at `variable`.

    `start` is the probability the chain's state begins true: the leak for a
    disjunction, certainty for a conjunction.
    """
    factors = []
    previous = Auxiliary(f"{variable.name}:0")
    factors.append(Factor((previous,), [_log(1.0 - start), _log(start)]))

    for i, parent in enumerate(tuple(cpd.parents)):
        nxt = Auxiliary(f"{variable.name}:{i + 1}")
        factors.append(_link(previous, parent, satisfying(i), nxt, rule(i)))
        previous = nxt

    factors.append(_output(previous, variable, when_set, when_not))
    return factors


def scopes_for(variable, cpd) -> "list[tuple]":
    """The SCOPES the chain would have, without building any of it.

    The twin of `factors_for`, and it has to exist rather than being derived from
    it: `Factor.from_cpd` materialises `2**k` entries, so asking `factors_for`
    merely for its variable sets is exponential in a node's parent count. That is
    the defect #28 and then `cost()` both were, and wiring the decomposition in
    reintroduced it for about ten minutes.

    Must agree with `factors_for` on the shapes. The test that compares the two
    is the only thing keeping them honest, which is the same relationship the
    three min-fill copies had before `ordering` existed.
    """
    parents = tuple(cpd.parents)
    if not _decomposable(cpd):
        return [parents + (variable,)]

    out = []
    previous = Auxiliary(f"{variable.name}:0")
    out.append((previous,))
    for i, parent in enumerate(parents):
        nxt = Auxiliary(f"{variable.name}:{i + 1}")
        out.append((previous, parent, nxt))
        previous = nxt
    out.append((previous, variable))
    return out


def _decomposable(cpd) -> bool:
    """Whether `factors_for` will chain this CPD. One predicate, so the factor
    builder and the scope builder cannot disagree about which nodes chain."""
    from . import noisy
    from .logical import And as LogicalAnd
    from .logical import Or as LogicalOr

    if len(cpd.parents) < MIN_PARENTS_TO_DECOMPOSE:
        return False
    return isinstance(cpd, (noisy.Or, noisy.And, LogicalOr, LogicalAnd))


def factors_for(variable, cpd) -> "list[Factor]":
    """The factors for one node: a chain where that is cheaper, else one factor.

    Returns a LIST always, so the caller never has to know which happened.
    """
    from . import noisy
    from .logical import And as LogicalAnd
    from .logical import Logical
    from .logical import Or as LogicalOr

    parents = tuple(cpd.parents)
    if not _decomposable(cpd):
        return [Factor.from_cpd(variable, cpd)]

    def satisfying(i):
        return cpd._satisfying[i]

    def fired(activation):
        """A DISJUNCTION: once something has fired it stays fired, and otherwise
        this parent fires with its activation when it is satisfied."""
        return lambda before, sat: 1.0 if before else (activation if sat else 0.0)

    def held(activation):
        """A CONJUNCTION: once broken it is dead, and otherwise it survives this
        parent with the parent's activation when the parent is satisfied."""
        return lambda before, sat: (activation if sat else 0.0) if before else 0.0

    if isinstance(cpd, noisy.Or):
        return _chain(variable, cpd, satisfying, cpd.leak,
                      lambda i: fired(cpd.activation(parents[i])), 1.0, 0.0)
    if isinstance(cpd, noisy.And):
        return _chain(variable, cpd, satisfying, 1.0,
                      lambda i: held(cpd.activation(parents[i])), 1.0, 0.0)
    if isinstance(cpd, LogicalOr):
        return _chain(variable, cpd, satisfying, cpd.leak,
                      lambda i: fired(1.0), 1.0, 0.0)
    if isinstance(cpd, LogicalAnd):
        # The leak is P(node | the definition is NOT satisfied), so a broken
        # conjunction lands on it. The chain stays a plain boolean and the OUTPUT
        # link carries the leak, which is why that link exists for every family.
        return _chain(variable, cpd, satisfying, 1.0,
                      lambda i: held(1.0), 1.0, cpd.leak)
    if isinstance(cpd, Logical):
        # A counted predicate needs the running COUNT, not one bit, so its chain
        # carries k+1 states per link. Polynomial rather than exponential and
        # genuinely worth having; not built, so it falls back to the table.
        return [Factor.from_cpd(variable, cpd)]
    return [Factor.from_cpd(variable, cpd)]
