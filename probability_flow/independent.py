"""Independent evidence, with one edge optionally multiplexed by a gate.

    logit P(child | parents) = logit(baseline)
                             + sum_i  s_i * log LR_i
                             + s_A    * log( gate ? LR'_A : LR_A )

Each parent contributes independently in log-odds. A **gate** is an ordinary
parent that does not (necessarily) contribute evidence of its own -- instead it
*selects* which of two weights another edge uses. That is one extra number,
`LR'_A`: the strength the gated edge has when the gate holds.

**Hard gating is `LR' = 1`, not `LR' = 0`.** The gated edge then contributes
nothing, which is what an undercutter does -- it removes a reason, it does not
make the conclusion impossible. This matters beyond taste: `LR' = 0` would mean
`log 0`, so the additive form would need a `-inf` term, and a `-inf` meeting a
`+inf` from another edge is `nan`. Because the form never needs a zero, that path
does not exist here. **Do not "generalise" this to allow `LR' = 0`** -- it would
reintroduce a failure mode that is currently unreachable by construction.

The topology is ordinary: the gate is a parent edge into the child like any
other. What makes it a gate is the annotation saying which incoming edge it
modulates. That annotation is not derivable from the numbers -- "G gates A" and
"A is irrelevant to the child" produce identical tables -- so it is stored.

Storage: weights are **likelihood ratios**, which are ratios rather than
probabilities, so log-LR is their natural form and `math.log` is taken once at
construction. This does not reopen the global storage question: `Table` still
stores probabilities, and `as_table()` materialises this class into one.
"""

from __future__ import annotations

import math

from .cpd import CPD


class Gate:
    """`source` selects which weight the `modulates` edge uses.

    `weight` is the likelihood ratio the modulated edge carries **when the gate
    holds**. It **replaces** the edge's weight rather than scaling it, so this is
    a multiplexer and not an attenuator:

        LR' = 1.0        hard gating -- the edge contributes nothing
        LR' < LR         the edge is weakened
        LR' > LR         the edge is STRENGTHENED
        LR' < 1 < LR     the edge REVERSES -- a reason becomes a reason against

    **So gating generalises undercutting rather than only weakening.** Measured
    on a base `LR` of `3.0`: `LR' = 30.0` moves the child from `0.4286` to
    `0.8824`; `LR' = 0.1` moves it to `0.0244`. The only constraint is
    `weight > 0`, and that is about `log 0`, not about direction. "Hard gating is
    `1.0`" below describes *the undercut case*, not a limit on the mechanism.
    """

    __slots__ = ("source", "modulates", "weight")

    def __init__(self, source, modulates, weight: float = 1.0):
        if not weight > 0.0:
            raise ValueError(
                f"gate weight must be > 0 (got {weight}). A weight of 0 would mean "
                "log 0, and an additive form cannot hold a -inf without meeting a "
                "+inf from another edge, which is nan. Hard gating is weight=1.0: "
                "the edge contributes nothing, which is what removing a reason "
                "means."
            )
        self.source = source
        self.modulates = modulates
        self.weight = float(weight)

    def __repr__(self) -> str:
        kind = "hard" if self.weight == 1.0 else f"soft, LR'={self.weight}"
        return (f"Gate({self.source.name!r} modulates "
                f"{self.modulates.name!r} -> child, {kind})")


class IndependentEvidence(CPD):
    """Additive log-odds over independent parents, with an optional gate.

        IndependentEvidence(
            alarm, [burglary, quake, calibrated],
            baseline=0.001,
            weights={burglary: 940.0, quake: 290.0},
            gate=Gate(calibrated, modulates=burglary, weight=1.0),
        )

    `baseline` is P(child) with every parent absent. `weights` maps a parent to
    its likelihood ratio; a parent absent from `weights` has LR 1 and contributes
    nothing on its own, which is the usual case for a pure gate.

    Binary child only -- log-odds is a two-state notion and a three-state child
    has no single "the" odds. Binary gate only, for now: the multiplexer
    generalises to one weight per gate state, but "one additional LR" is exactly
    the binary case and widening later is cheap where narrowing is not.

    **One gate per EDGE, not per node.** A node may carry several gates so long
    as no two modulate the same edge, so "A supports H but is undercut by U1; B
    supports H but is undercut by U2" is written directly::

        gates=[Gate(u1, modulates=a), Gate(u2, modulates=b)]

    This **relaxes** an earlier rule. The class used to take a single `gate`, and
    that shape had to be encoded by interposing a node (`A -> A' -> H`, with the
    gate on `A -> A'`). It no longer does, and the format document no longer
    lists it as an idiom.

    Several gates may share a *source* -- one node can gate two different edges --
    but an edge takes at most one, because two gates on one edge would need a rule
    for combining them and that is a modelling decision rather than an arithmetic
    one. **Compound conditions go through an upstream OR-node**, which is the one
    interposition here that remains.
    """

    def __init__(self, child, parents, baseline, weights=None, gates=()):
        if not child.is_binary:
            raise ValueError(
                f"{child.name!r} has states {child.states}; independent evidence is "
                "additive in LOG-ODDS, which is a two-state notion -- a child with "
                "more states has no single odds to add to. Use a Table."
            )
        if not 0.0 < baseline < 1.0:
            raise ValueError(
                f"baseline must be strictly between 0 and 1 (got {baseline}); it is "
                "P(child) with every parent absent, and an additive form cannot "
                "start from certainty."
            )
        self.child = child
        self.parents = tuple(parents)
        self.baseline = float(baseline)

        weights = dict(weights or {})
        for p in weights:
            if p not in self.parents:
                raise ValueError(
                    f"weight given for {p.name!r}, which is not a parent of "
                    f"{child.name!r}"
                )
        for p, lr in weights.items():
            if not lr > 0.0:
                raise ValueError(
                    f"likelihood ratio for {p.name!r} must be > 0 (got {lr})"
                )
        self.weights = {id(p): float(weights.get(p, 1.0)) for p in self.parents}

        gates = [gates] if isinstance(gates, Gate) else list(gates)
        modulated = set()
        for gate in gates:
            for role, v in (("gate source", gate.source),
                            ("gated edge source", gate.modulates)):
                if v not in self.parents:
                    raise ValueError(
                        f"{role} {v.name!r} is not a parent of {child.name!r}. A "
                        "gate is an ordinary parent edge into the child; what makes "
                        "it a gate is which edge it modulates."
                    )
            if gate.source is gate.modulates:
                raise ValueError(
                    f"{gate.source.name!r} cannot gate its own edge")
            if not gate.source.is_binary:
                raise ValueError(
                    f"gate {gate.source.name!r} has states {gate.source.states}; "
                    "only binary gates are supported. The multiplexer generalises "
                    "to one weight per gate state, but that is not built."
                )
            if id(gate.modulates) in modulated:
                raise ValueError(
                    f"two gates both modulate the {gate.modulates.name!r} -> "
                    f"{child.name!r} edge. One gate per EDGE: two on one edge would "
                    "need a rule for combining them, and that is a modelling "
                    "decision rather than an arithmetic one. Put the compound "
                    "condition in an upstream OR-node and gate on that."
                )
            modulated.add(id(gate.modulates))
        self.gates = tuple(gates)

        # log-LR is the natural form for a ratio; taken once, here.
        self._log_baseline = math.log(self.baseline / (1.0 - self.baseline))
        self._log_w = {k: math.log(v) for k, v in self.weights.items()}
        #: id of a modulated edge's source -> (gate source, log gated weight)
        self._gated = {id(g.modulates): (g.source, math.log(g.weight))
                       for g in self.gates}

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
        p_true = 1.0 / (1.0 + math.exp(-log_odds))
        return (1.0 - p_true, p_true)

    extensible = True

    def extended_to(self, parents):
        """A new parent joins with **LR 1.0**, which contributes nothing.

        `logit p = logit p0 + sum_i s_i log LR_i`, so a new parent is a new term
        and `log 1 = 0`. Every answer this CPD gave before is unchanged -- which
        is exactly why adding a parent here does not have to destroy it, where
        adding one to a table does.
        """
        out = IndependentEvidence.__new__(IndependentEvidence)
        out.__dict__.update(self.__dict__)
        out.parents = tuple(parents)
        out.weights = {id(p): self.weights.get(id(p), 1.0) for p in parents}
        out._log_w = {k: math.log(v) for k, v in out.weights.items()}
        return out

    def reorder(self, parents):
        """Only the parent tuple moves: weights are keyed by identity and the
        gate names its parents by object, so nothing else carries an order."""
        self._permutation(parents)                 # validates the set matches
        out = IndependentEvidence.__new__(IndependentEvidence)
        out.__dict__.update(self.__dict__)
        out.parents = tuple(parents)
        return out

    def likelihood_ratio(self, parent) -> float:
        """The LR this parent's edge carries when the gate is absent."""
        return self.weights[id(parent)]

    def __repr__(self) -> str:
        g = "".join(f", {gate!r}" for gate in self.gates)
        return (f"IndependentEvidence({self.child.name!r} | "
                f"{', '.join(p.name for p in self.parents)}; "
                f"baseline={self.baseline}{g})")
