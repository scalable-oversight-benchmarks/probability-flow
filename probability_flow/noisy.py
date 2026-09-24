"""Noisy conjunction and noisy disjunction: forms allowed to misfire.

    plan_works.set_cpd(NoisyAnd(plan_works, [permit, inspection, bond],
                                activations={permit: 0.95, inspection: 0.9,
                                             bond: 0.99}))

    alarm.set_cpd(NoisyOr(alarm, [burglary, quake],
                          activations={burglary: 0.9, quake: 0.3}, leak=0.001))

An activation is P(this input does its job | this input is satisfied).

Neither class is a Definition with a leak. A Definition is deterministic over a
predicate on a count; these are probabilistic over per-input activations. They
agree only where every activation is 1.0 and there is no leak, which reproduces
AllOf and AnyOf exactly. A Definition cannot say "A and B, but B delivers only
90% of the time"; a NoisyAnd cannot say Exactly(1).

Necessity in NoisyAnd is hard at every activation: any unsatisfied input gives
exactly 0.0. So a revealed unsatisfied conjunct refutes exactly, whatever the
activations are and whatever else is hidden. NoisyOr does not mirror that; see
its docstring.

NoisyAnd has no leak. The only leak a conjunction can carry without losing
necessity is a downward one, where every input holds and the conclusion fails
anyway, and that is the anonymous exception parameter kept out of Definition for
the same reason: nobody can contest it. An activation is attached to a named
input, so it is a claim a debater can attack. NoisyOr's leak is the opposite
object, an upward background cause, and names a real unmodelled route.

Both take a binary child: each is a true/false mechanism, and a multi-state
child has no "did its job".
"""

from __future__ import annotations

from .cpd import CPD
from .definition import _REQUIRED, _satisfying_indices


class _NoisyCPD(CPD):
    """Shared machinery: named inputs, satisfying states, and one activation each.

    Not called a gate, deliberately. The literature says "noisy-OR gate" in the
    logic-circuit sense, and this class was briefly _NoisyGate for that reason.
    But Gate already means something else here and the two are unrelated: a Gate
    is an annotation on an edge, selecting which likelihood ratio another edge
    uses, and it produces no probability of its own. This is a CPD; it gates
    nothing.

    The sharp test: remove a `Gate` and the node still has a working CPD, minus
    one modulation. Remove one of these and the node has no CPD at all.

    `NoisyAnd` and `NoisyOr` keep their literature names, which are unambiguous.
    """

    __slots__ = ("child", "parents", "activations", "_satisfying")

    def __init__(self, child, over, activations=None):
        over = list(over)
        if not over:
            raise ValueError(
                f"{type(self).__name__} needs at least one input; one over nothing is "
                "a constant"
            )
        parents, satisfying = [], []
        for entry in over:
            variable, when = entry if isinstance(entry, tuple) else (entry, _REQUIRED)
            parents.append(variable)
            satisfying.append(_satisfying_indices(variable, when))
        if len({id(p) for p in parents}) != len(parents):
            raise ValueError(
                "an input appears twice; a node has one edge per parent, so a "
                "repeat would apply its activation twice"
            )

        self.child = None
        self.parents = tuple(parents)
        self._satisfying = tuple(satisfying)

        given = dict(activations or {})
        for p in given:
            if p not in self.parents:
                raise ValueError(
                    f"an activation was given for {p.name!r}, which is not an "
                    f"input to this {type(self).__name__}"
                )
        self.activations = {
            id(p): float(given.get(p, self.DEFAULT_ACTIVATION)) for p in self.parents
        }
        for p in self.parents:
            a = self.activations[id(p)]
            if not 0.0 <= a <= 1.0:
                raise ValueError(
                    f"the activation for {p.name!r} must be a probability in "
                    f"[0, 1] (got {a}); it is P(this input does its job | it is "
                    "satisfied)"
                )

    def for_child(self, child):
        if not child.is_binary:
            raise ValueError(
                f"{child.name!r} has states {child.states}; {type(self).__name__} is a "
                "true/false mechanism, so a multi-state child has no 'did its "
                "job'. Use a Table."
            )
        self.child = child
        return self

    def _satisfied(self, assignment):
        return [a in self._satisfying[i] for i, a in enumerate(assignment)]

    def activation(self, parent) -> float:
        """P(`parent` does its job | `parent` is satisfied)."""
        return self.activations[id(parent)]

    def satisfying_states(self, parent):
        i = self.parents.index(parent)
        return tuple(parent.states[j] for j in self._satisfying[i])

    def _clone(self, parents, order=None):
        out = type(self).__new__(type(self))
        out.child = self.child
        out.parents = tuple(parents)
        out.activations = dict(self.activations)
        if order is None:
            out._satisfying = self._satisfying
        else:
            out._satisfying = tuple(self._satisfying[i] for i in order)
        return out

    def reorder(self, parents):
        return self._clone(parents, self._permutation(parents))

    def __repr__(self) -> str:
        who = ", ".join(f"{p.name}={self.activation(p)}" for p in self.parents)
        name = self.child.name if self.child is not None else "?"
        return f"{type(self).__name__}({name!r} <- {who}{self._extra_repr()})"

    def _extra_repr(self) -> str:
        return ""


class NoisyAnd(_NoisyCPD):
    """Every input must be satisfied, and each must then do its job.

        P(child | inputs) = 0                      if any input is unsatisfied
                          = prod_i activation_i    otherwise

    Necessity is hard at every activation, which is the refutation half of the
    count rule kept intact by a probabilistic form.

    Adding a parent CLEARS this CPD rather than extending it, by the same
    identity rule as everywhere else: a new input at activation 1.0 is not the
    identity, because necessity still bites when that input is unsatisfied. With
    three inputs and a fourth added at 1.0, the all-satisfied row is unchanged at
    0.855 but the row where the newcomer is unsatisfied drops to 0.0. Hard
    necessity is what destroys the neutral element, so accumulative forms extend
    and conjunctive forms clear.
    """

    __slots__ = ()
    DEFAULT_ACTIVATION = 1.0

    def distribution(self, assignment):
        p = 1.0
        for satisfied, parent in zip(self._satisfied(assignment), self.parents):
            if not satisfied:
                return (1.0, 0.0)          # exactly zero, structurally
            p *= self.activations[id(parent)]
        return (1.0 - p, p)


class NoisyOr(_NoisyCPD):
    """Any satisfied input may bring the child about, independently.

        P(child is false | inputs) = (1 - leak) * prod over satisfied i of
                                     (1 - activation_i)

    `leak` is the standard noisy-OR background cause: P(child) with no input
    satisfied. An upward route that is genuinely unmodelled, and a different
    object from the downward exception NoisyAnd refuses.

    It does not mirror NoisyAnd's exactness, and that asymmetry is the
    interesting part. A deterministic AnyOf is settled by one satisfied
    constituent. Here a satisfied input with activation a gives only
    P(child) >= a, since unseen inputs could also be firing, and an unsatisfied
    input contributes a factor of exactly 1, so it gives no bound either. A noisy
    disjunction is exact on neither side. Noise costs the disjunction its half of
    the count rule and costs the conjunction nothing.

    Adding a parent EXTENDS this CPD: an activation of 0.0 contributes a factor
    of 1, the identity in every row.
    """

    __slots__ = ("leak",)
    DEFAULT_ACTIVATION = 0.0

    def __init__(self, child, over, activations=None, leak: float = 0.0):
        super().__init__(child, over, activations)
        if not 0.0 <= leak < 1.0:
            raise ValueError(
                f"leak must be in [0, 1) (got {leak}); it is P(child) with no "
                "input satisfied, and a leak of 1 would make the inputs irrelevant."
            )
        self.leak = float(leak)

    extensible = True

    def extended_to(self, parents):
        """A new input joins with activation `0.0`, contributing a factor of 1."""
        new = [p for p in parents if id(p) not in self.activations]
        out = self._clone(parents)
        out._satisfying = tuple(
            self._satisfying[self.parents.index(p)] if id(p) in self.activations
            else _satisfying_indices(p, _REQUIRED)
            for p in parents
        )
        for p in new:
            out.activations[id(p)] = 0.0
        out.leak = self.leak
        return out

    def _clone(self, parents, order=None):
        out = super()._clone(parents, order)
        out.leak = self.leak
        return out

    def distribution(self, assignment):
        q = 1.0 - self.leak
        for satisfied, parent in zip(self._satisfied(assignment), self.parents):
            if satisfied:
                q *= 1.0 - self.activations[id(parent)]
        return (q, 1.0 - q)

    def _extra_repr(self) -> str:
        return f", leak={self.leak}" if self.leak else ""
