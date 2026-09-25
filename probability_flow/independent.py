"""Independent evidence, with one edge optionally multiplexed by a gate.

    logit P(child | parents) = logit(baseline)
                             + sum_i  s_i * log LR_i
                             + s_A    * log( gate ? LR'_A : LR_A )

Each parent contributes independently in log-odds. A gate is an ordinary
parent that does not (necessarily) contribute evidence of its own: instead it
*selects* which of two likelihood ratios another edge uses. That is one extra
number,
`LR'_A`: the strength the gated edge has when the gate holds.

Hard gating is `LR' = 1`, not `LR' = 0`. The gated edge then contributes
nothing, which is what an undercutter does: it removes a reason, it does not
make the conclusion impossible. This matters beyond taste: `LR' = 0` would mean
`log 0`, so the additive form would need a `-inf` term, and a `-inf` meeting a
`+inf` from another edge is `nan`. Because the form never needs a zero, that path
does not exist here. Do not "generalise" this to allow `LR' = 0`, which would
reintroduce a failure mode that is currently unreachable by construction.

The topology is ordinary: the gate is a parent edge into the child like any
other. What makes it a gate is the annotation saying which incoming edge it
modulates. That annotation is not derivable from the numbers: "G gates A" and
"A is irrelevant to the child" produce identical tables: so it is stored.

Storage: these are likelihood ratios, which are ratios rather than
probabilities, so log-LR is their natural form and `math.log` is taken once at
construction. This does not reopen the global storage question: `Table` still
stores probabilities, and `as_table()` materialises this class into one.
"""

from __future__ import annotations

import math

from .cpd import CPD
from .variable import short


class Gate:
    """`source` selects which likelihood ratio the `modulates` edge uses.

    `lr_when_gated` REPLACES the edge's own LR rather than scaling
    it, so this is a multiplexer and not an attenuator:

        LR' = 1.0        hard gating: the edge contributes nothing
        LR' < LR         weakened
        LR' > LR         strengthened
        LR' < 1 < LR     reversed: a reason becomes a reason against

    So gating generalises undercutting rather than only weakening. On a base LR
    of 3.0, LR' = 30.0 moves the child from 0.4286 to 0.8824 and LR' = 0.1 moves
    it to 0.0244. The only constraint is that it be positive, and that is about
    log 0 rather than about direction.

    The long field name is deliberate. `weight` puts no units in the name, and a
    bare `likelihood_ratio` would collide: the gate source already has its own
    entry in the node's `likelihood_ratios`, so in the speeding-camera document
    v3 carries both 1.0 (its own evidential contribution) and 441.0 (what it
    imposes on the v2 edge). A short name answers neither whose nor when. Not
    `..._when_true`, since binary-gate-only is a for-now and that name would need
    renaming again. Not open/closed, whose polarity is ambiguous. And not
    `modulated_likelihood_ratio`, which invites reading 441 as unconditional.
    """

    __slots__ = ("source", "modulates", "lr_when_gated")

    def __init__(self, source, modulates,
                 lr_when_gated: float = 1.0):
        if not lr_when_gated > 0.0:
            raise ValueError(
                f"lr_when_gated must be > 0 (got "
                f"{lr_when_gated}). "
                "A value of 0 would mean "
                "log 0, and an additive form cannot hold a -inf without meeting a "
                "+inf from another edge, which is nan. Hard gating is "
                "lr_when_gated=1.0: "
                "the edge contributes nothing, which is what removing a reason "
                "means."
            )
        self.source = source
        self.modulates = modulates
        self.lr_when_gated = float(lr_when_gated)

    def __repr__(self) -> str:
        kind = ("hard" if self.lr_when_gated == 1.0
                else f"soft, LR'={self.lr_when_gated}")
        return (f"Gate({self.source.name!r} modulates "
                f"{self.modulates.name!r} -> child, {kind})")


class IndependentEvidence(CPD):
    """Additive log-odds over independent parents, with optional gates.

        IndependentEvidence(
            baseline=0.001,
            likelihood_ratios={burglary: 940.0, quake: 290.0},
            gates=[Gate(calibrated, modulates=burglary)],
        )

    `calibrated` never appears in `likelihood_ratios`: a gate source is added as
    a parent automatically, with LR 1.0, which is what "contributes no evidence
    of its own, gating only" means. The inputs are the dict's keys plus the gate
    sources, so there is no separate parent list to keep in step.

    Binary child only: log-odds is a two-state notion and a three-state child has
    no single odds. Binary gate only for now; the multiplexer generalises to one
    LR per gate state, and widening later is cheap where narrowing is not.

    One gate per EDGE, not per node. A node may carry several so long as no two
    modulate the same edge, so "A supports H but is undercut by U1; B supports H
    but is undercut by U2" is written directly::

        gates=[Gate(u1, modulates=a), Gate(u2, modulates=b)]

    Gates may share a source, since one node can gate two edges, but an edge
    takes at most one: combining two is a modelling decision rather than an
    arithmetic one. Compound conditions go through an upstream OR-node.
    """

    def __init__(self, baseline, likelihood_ratios, gates=()):
        """The inputs are the keys of `likelihood_ratios`, plus any gate source.

        A gate source is a parent topologically, but that is a fact about the
        representation rather than something an author should have to restate:
        it is added automatically with LR 1.0, which is what "contributes no
        evidence of its own, gating only" means. Writing it into
        `likelihood_ratios` yourself is still legal and says the same thing.

        `baseline` is P(child) with every input absent.
        """
        if not 0.0 < baseline < 1.0:
            raise ValueError(
                f"baseline must be strictly between 0 and 1 (got {baseline}); it "
                "is P(child) with every parent absent, and an additive form "
                "cannot start from certainty."
            )
        ratios = dict(likelihood_ratios)
        for variable, lr in ratios.items():
            if not lr > 0.0:
                raise ValueError(
                    f"likelihood ratio for {short(variable.name)!r} must be > 0 (got {lr})"
                )

        gates = [gates] if isinstance(gates, Gate) else list(gates)
        parents = list(ratios)
        for gate in gates:
            for v in (gate.source, gate.modulates):
                if v not in parents:
                    parents.append(v)     # a gate source joins with LR 1.0
        if not parents:
            raise ValueError(
                "IndependentEvidence needs at least one input; one over nothing "
                "is a constant"
            )

        modulated = set()
        for gate in gates:
            if gate.source is gate.modulates:
                raise ValueError(
                    f"{short(gate.source.name)!r} cannot gate its own edge")
            if gate.modulates not in ratios:
                raise ValueError(
                    f"{short(gate.modulates.name)!r} is gated but carries no likelihood "
                    "ratio, so there is nothing for the gate to select. Give it "
                    "one, or gate a different input."
                )
            if not gate.source.is_binary:
                raise ValueError(
                    f"gate {short(gate.source.name)!r} has states {gate.source.states}; "
                    "only binary gates are supported. The multiplexer generalises "
                    "to one LR per gate state, but that is not built."
                )
            if id(gate.modulates) in modulated:
                raise ValueError(
                    f"two gates both modulate the {short(gate.modulates.name)!r} edge. "
                    "One gate per EDGE: two on one edge would need a rule for "
                    "combining them, and that is a modelling decision rather "
                    "than an arithmetic one. Put the compound condition in an "
                    "upstream OR-node and gate on that."
                )
            modulated.add(id(gate.modulates))

        self.child = None                 # bound by set_cpd
        self.parents = tuple(parents)
        self.baseline = float(baseline)
        self.gates = tuple(gates)
        self.likelihood_ratios = {id(p): float(ratios.get(p, 1.0)) for p in parents}

        self._log_baseline = math.log(self.baseline / (1.0 - self.baseline))
        self._log_w = {k: math.log(v) for k, v in self.likelihood_ratios.items()}
        #: id of a modulated edge's source -> (gate source, log of the gated LR)
        self._gated = {id(g.modulates): (g.source, math.log(g.lr_when_gated))
                       for g in self.gates}

    def for_child(self, child):
        """Bind to `child`. Written before the node exists, like the others."""
        if not child.is_binary:
            raise ValueError(
                f"{short(child.name)!r} has states {child.states}; independent evidence "
                "is additive in LOG-ODDS, which is a two-state notion, so a child "
                "with more states has no single odds to add to. Use a Table."
            )
        self.child = child
        return self

    def distribution(self, assignment):
        log_odds = self._log_baseline
        state = {id(p): a for p, a in zip(self.parents, assignment)}
        for p, a in zip(self.parents, assignment):
            if not a:
                continue
            gated = self._gated.get(id(p))
            if gated is not None and state[id(gated[0])]:
                log_odds += gated[1]
            else:
                log_odds += self._log_w[id(p)]
        # Compute the SMALL tail directly. `1 - sigmoid(x)` subtracts a number
        # near 1 from 1, so the complement is gone by 37 nats: 1 + exp(-40)
        # rounds to 1.0 and the false branch becomes exactly 0.0, which nothing
        # can move afterwards. Taking the small side directly holds it to about
        # 740 nats, which is float64's whole range.
        if log_odds >= 0.0:
            small = math.exp(-log_odds) / (1.0 + math.exp(-log_odds))
            return (small, 1.0 - small)
        small = math.exp(log_odds) / (1.0 + math.exp(log_odds))
        return (1.0 - small, small)

    extensible = True

    def extension_note(self, added) -> str:
        return (f"it was EXTENDED with a likelihood ratio of 1.0, which "
                f"contributes nothing, so every answer is unchanged. Give "
                f"{short(added.name)!r} a likelihood ratio if it should carry "
                "evidence.")

    def extended_to(self, parents):
        """A new parent joins with LR 1.0, which contributes nothing.

        `logit p = logit p0 + sum_i s_i log LR_i`, so a new parent is a new term
        and `log 1 = 0`. Every answer this CPD gave before is unchanged: which
        is exactly why adding a parent here does not have to destroy it, where
        adding one to a table does.
        """
        out = IndependentEvidence.__new__(IndependentEvidence)
        out.__dict__.update(self.__dict__)
        out.parents = tuple(parents)
        out.likelihood_ratios = {id(p): self.likelihood_ratios.get(id(p), 1.0)
                                 for p in parents}
        out._log_w = {k: math.log(v) for k, v in out.likelihood_ratios.items()}
        return out

    def reorder(self, parents):
        """Only the parent tuple moves: the ratios are keyed by identity and the
        gate names its parents by object, so nothing else carries an order."""
        self._permutation(parents)                 # validates the set matches
        out = IndependentEvidence.__new__(IndependentEvidence)
        out.__dict__.update(self.__dict__)
        out.parents = tuple(parents)
        return out

    def likelihood_ratio(self, parent) -> float:
        """The LR this parent's edge carries when the gate is absent."""
        return self.likelihood_ratios[id(parent)]

    def __repr__(self) -> str:
        g = "".join(f", {gate!r}" for gate in self.gates)
        return (f"IndependentEvidence({self.child.name!r} | "
                f"{', '.join(short(p.name) for p in self.parents)}; "
                f"baseline={self.baseline}{g})")
