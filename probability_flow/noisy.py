"""Noisy conjunction and disjunction: logical forms allowed to misfire.

    plan_works.set_cpd(noisy.And({permit: 0.95, inspection: 0.9, bond: 0.99}))

    alarm.set_cpd(noisy.Or({burglary: 0.9, quake: 0.3}, leak=0.001))

An activation is P(this input does its job | this input is satisfied).

Neither class is a logical CPD with a leak. A logical CPD is deterministic over a
predicate on a count; these are probabilistic over per-input activations. They
agree only where every activation is 1.0 and there is no leak, which reproduces
AllOf and AnyOf exactly. A logical CPD cannot say "A and B, but B delivers only
90% of the time"; a noisy one cannot say Exactly(1).

Necessity in And is hard at every activation: any unsatisfied input gives
exactly 0.0. So a revealed unsatisfied conjunct refutes exactly, whatever the
activations are and whatever else is hidden. Or does not mirror that; see
its docstring.

And has no leak. The only leak a conjunction can carry without losing
necessity is a downward one, where every input holds and the conclusion fails
anyway, and that is the anonymous exception parameter kept out of `logical` for
the same reason: nobody can contest it. An activation is attached to a named
input, so it is a claim a debater can attack. Or's leak is the opposite
object, an upward background cause, and names a real unmodelled route.

Both take a binary child: each is a true/false mechanism, and a multi-state
child has no "did its job".
"""

from __future__ import annotations

from .cpd import CPD
from .logical import _REQUIRED, _satisfying_indices
from .variable import short


class _NoisyCPD(CPD):
    """Shared machinery: named inputs, satisfying states, and one activation each.

    Not called a gate, deliberately. The literature says "noisy-OR gate" in the
    logic-circuit sense, and this class was briefly _NoisyGate for that reason.
    But Gate already means something else here and the two are unrelated: a Gate
    is an annotation on an edge, selecting which weight another edge
    uses, and it produces no probability of its own. This is a CPD; it gates
    nothing.

    The sharp test: remove a `Gate` and the node still has a working CPD, minus
    one modulation. Remove one of these and the node has no CPD at all.

    `And` and `Or` keep their literature names, which are unambiguous.
    """

    __slots__ = ("child", "parents", "activations", "_satisfying")

    def __init__(self, activations):
        """`activations` maps each input to P(it does its job | it is satisfied).

        Its keys ARE the inputs: there is no separate list, and no default, so
        every input has to carry a number. That is deliberate. When the list and
        the dict were separate, an omitted key silently took a default meaning
        something DIFFERENT in each class: inert in Or, and still-required in And,
        which is correct arithmetic and an invitation to a typo.

        A key is a variable, or a (variable, when) pair naming the states that
        satisfy it. `when` must be HASHABLE there, so a tuple rather than a set:
        `(temp, ("warm", "hot"))`. That is the one cost of keying by the input --
        `logical.*` takes `over=[...]` and accepts a set quite happily. It is worth
        knowing because the failure is a bare `TypeError: unhashable
        type: 'set'` raised by the dict literal, before this class sees anything.
        """
        activations = dict(activations)
        if not activations:
            raise ValueError(
                f"{type(self).__name__} needs at least one input; one over "
                "nothing is a constant"
            )
        parents, satisfying, values = [], [], []
        for entry, activation in activations.items():
            variable, when = entry if isinstance(entry, tuple) else (entry, _REQUIRED)
            parents.append(variable)
            satisfying.append(_satisfying_indices(variable, when))
            values.append(float(activation))
        if len({id(p) for p in parents}) != len(parents):
            raise ValueError(
                "an input appears twice; a node has one edge per parent, so a "
                "repeat would apply its activation twice"
            )
        for variable, a in zip(parents, values):
            if not 0.0 <= a <= 1.0:
                raise ValueError(
                    f"the activation for {short(variable.name)!r} must be a probability "
                    f"in [0, 1] (got {a}); it is P(this input does its job | it "
                    "is satisfied)"
                )

        self.child = None                 # bound by set_cpd
        self.parents = tuple(parents)
        self._satisfying = tuple(satisfying)
        self.activations = {id(p): a for p, a in zip(parents, values)}

    def for_child(self, child):
        if not child.is_binary:
            raise ValueError(
                f"{short(child.name)!r} has states {child.states}; {type(self).__name__} is a "
                "true/false mechanism, so a multi-state child has no 'did its "
                "job'. Use a Table."
            )
        self.child = child
        return self

    def validate(self) -> None:
        """O(parents), not O(2**parents).

        The base implementation walks every row, which is the right check for a
        `Table`, whose rows are whatever somebody typed. Here every row is `(1 - p, p)`
        where `p` is a product of activations and
        a leak, each already required to be a probability.

        This is not a relaxation. A product of probabilities cannot leave [0, 1]. The
        parameters are checked in
        `__init__` and the child is checked in `for_child`, and those are the only
        inputs a row is built from. There is a test that materialises small
        instances and runs the full walk against them, so the claim is measured
        rather than asserted.

        It matters because `set_cpd` calls this. Without it, attaching
        a noisy CPD to a node costs 2**parents: measured at 2.0 seconds for
        eighteen parents, and hours at thirty.
        """
        pass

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

    def _in_family_over(self, parents, order):
        """A noisy CPD restricted to ALL of its parents is still noisy.

        Nothing is averaged, so the restriction is the identity, and flattening
        it to a table would keep every probability while losing the per-input
        activations a consumer needs to word the node.

        `activations` IS REKEYED, which `_clone` does not do and does not need to:
        `reorder` reorders the SAME objects, so `id(parent)` still finds them.
        Here the parents may be another graph's, so every key would miss and
        `activation()` would raise a bare KeyError on an object address. Found by
        running it rather than by reading it.
        """
        out = self._clone(parents, order)
        out.activations = {
            id(new): self.activations[id(self.parents[order[i]])]
            for i, new in enumerate(parents)
        }
        return out

    def __repr__(self) -> str:
        who = ", ".join(f"{p.name}={self.activation(p)}" for p in self.parents)
        name = self.child.name if self.child is not None else "?"
        return f"{type(self).__name__}({name!r} <- {who}{self._extra_repr()})"

    def _extra_repr(self) -> str:
        return ""


class And(_NoisyCPD):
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

    def distribution(self, assignment):
        p = 1.0
        for satisfied, parent in zip(self._satisfied(assignment), self.parents):
            if not satisfied:
                return (1.0, 0.0)          # exactly zero, structurally
            p *= self.activations[id(parent)]
        return (1.0 - p, p)


class Or(_NoisyCPD):
    """Any satisfied input may bring the child about, independently.

        P(child is false | inputs) = (1 - leak) * prod over satisfied i of
                                     (1 - activation_i)

    `leak` is the standard noisy-OR background cause: P(child) with no input
    satisfied. An upward route that is genuinely unmodelled, and a different
    object from the downward exception And refuses.

    It does not mirror And's exactness, and that asymmetry is the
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

    def __init__(self, activations, leak: float = 0.0):
        super().__init__(activations)
        if not 0.0 <= leak < 1.0:
            raise ValueError(
                f"leak must be in [0, 1) (got {leak}); it is P(child) with no "
                "input satisfied, and a leak of 1 would make the inputs irrelevant."
            )
        self.leak = float(leak)

    extensible = True

    def extension_note(self, added) -> str:
        return (f"it was EXTENDED with an activation of 0.0, which never fires, "
                f"so every answer is unchanged. Give {short(added.name)!r} an "
                "activation if it should.")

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

    #: An input is a factor, and dropping one drops the factor. Nothing has to
    #: be invented and nothing else moves: the leak and every other activation
    #: are exactly what they were.
    reducible = True

    def reduced_to(self, parents):
        """This CPD over fewer inputs. The dropped activation simply goes."""
        out = self._clone(parents)
        out._satisfying = tuple(
            self._satisfying[self.parents.index(p)] for p in parents)
        out.activations = {id(p): self.activations[id(p)] for p in parents}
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
