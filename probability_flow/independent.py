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
    holds**. `1.0` is hard gating: the edge contributes nothing.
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

    **At most one gate per node.** This class takes a single `gate`, and a node
    has a single CPD, so the limit follows. It is a limitation of this specific
    CPD rather than a claim about the ontology -- which is why it is enforced
    here and documented in the causal-graph format as a property of the
    `independent_evidence` tag, not as a rule of the format. A richer class can arrive
    later as another union member without a breaking version bump.

    **Two undercutters on one conclusion: interpose a node.** The restriction
    excludes an ordinary argumentation shape -- "A supports H but is undercut by
    U1; B supports H but is undercut by U2". THE EXPECTED ENCODING is to give one
    of them its own node::

        A -> H gated by U1, and B -> H gated by U2        (not expressible)
        A -> A' -> H, with the gate on A -> A'            (expressible)
        leaving H free to carry U2 on the B edge

    It costs one node per extra undercutter and does not change the semantics.
    This is the idiom, not a workaround, and it is one of three places it is
    needed -- see "interposing a node" in the format document.
    """

    def __init__(self, child, parents, baseline, weights=None, gate=None):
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

        if gate is not None:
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
        self.gate = gate

        # log-LR is the natural form for a ratio; taken once, here.
        self._log_baseline = math.log(self.baseline / (1.0 - self.baseline))
        self._log_w = {k: math.log(v) for k, v in self.weights.items()}
        self._log_gated = math.log(gate.weight) if gate is not None else None

    def distribution(self, assignment):
        log_odds = self._log_baseline
        gate_on = False
        if self.gate is not None:
            i = self.parents.index(self.gate.source)
            gate_on = bool(assignment[i])
        for p, a in zip(self.parents, assignment):
            if not a:
                continue
            if self.gate is not None and p is self.gate.modulates and gate_on:
                log_odds += self._log_gated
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
        g = f", {self.gate!r}" if self.gate else ""
        return (f"IndependentEvidence({self.child.name!r} | "
                f"{', '.join(p.name for p in self.parents)}; "
                f"baseline={self.baseline}{g})")
