"""Independent evidence, with one edge optionally multiplexed by a gate.

    logit P(child | parents) = logit(baseline)
                             + sum_i  s_i * w_i
                             + s_A    * ( gate ? w'_A : w_A )

Each parent contributes independently in log-odds, by a WEIGHT: how far the
child's log-odds move when that parent goes false to true, holding the others
fixed. A gate is an ordinary parent that does not (necessarily) contribute
evidence of its own: instead it *selects* which of two weights another edge
uses, `w'_A` being the one that applies when the gate holds.

Hard gating is `w' = 0`: the gated edge contributes nothing, which is what an
undercutter does. It removes a reason; it does not make the conclusion
impossible.

WEIGHTS ARE IN BITS at the API and in the document, and in NATS internally,
converted once. Bits because the reveal game and decoration consume this number
and think in bits; nats inside because `math.log` is nats and converting at
every comparison is how a factor of 1.4427 goes missing.

The quantity is a conditional log-odds ratio and NOT a likelihood ratio, which
is what it used to be called. The old name misled because `baseline + sum(s*w)`
has the same shape as the identity where log likelihood ratios sum to a
posterior -- but that identity is about a credence computed from a node's
independent CHILDREN, which is a different quantity at a different node.

The topology is ordinary: the gate is a parent edge into the child like any
other. What makes it a gate is the annotation saying which incoming edge it
modulates. That annotation is not derivable from the numbers: "G gates A" and
"A is irrelevant to the child" produce identical tables: so it is stored.

Storage: the AUTHORED BITS are kept verbatim and the nats are derived, not the
other way round. A document must hold the number its author wrote, and bits ->
nats -> bits does not return it. This does not reopen the global storage
question: `Table` still stores probabilities, and `as_table()` materialises this
class into one.
"""

from __future__ import annotations

import math

from .cpd import CPD
from .variable import short

#: One conversion, defined once. Weights are authored and stored in BITS and the
#: arithmetic below is in NATS, because `math.log` is; multiplying by this at the
#: boundary is the whole of the conversion, and doing it at every comparison
#: instead is how a factor of 1.4427 goes missing.
_LN2 = math.log(2.0)


class Gate:
    """`source` selects which weight the `modulates` edge uses.

    `weight_when_gated` REPLACES the edge's own weight rather than scaling it, so
    this is a multiplexer and not an attenuator. In BITS:

        w' = 0.0         hard gating: the edge contributes nothing
        |w'| < |w|       weakened
        |w'| > |w|       strengthened
        w' and w differ in sign: reversed, a reason becomes a reason against

    So gating generalises undercutting rather than only weakening.

    THE OLD GUARD IS GONE AND THE REASON IS WORTH KEEPING. When this held a
    ratio, 0 was forbidden, because log 0 is -inf and an additive form cannot
    hold a -inf without meeting a +inf from another edge, which is nan. The
    parameter is now already in log space, so hard gating IS 0.0 and the
    pathological value does not exist. There is no forbidden value except an
    infinite one. A whole failure mode left when the unit changed.

    The long field name is deliberate: the gate source already has its own entry
    in the node's `weights`, so in the speeding-camera document v3 carries both
    its own evidential contribution and what it imposes on the v2 edge. A short
    name answers neither whose nor when. Not `..._when_true`, since binary-gate-
    only is a for-now and that name would need renaming again. Not open/closed,
    whose polarity is ambiguous.
    """

    __slots__ = ("source", "modulates", "weight_when_gated")

    def __init__(self, source, modulates,
                 weight_when_gated: float = 0.0):
        if not (isinstance(weight_when_gated, (int, float))
                and not isinstance(weight_when_gated, bool)
                and weight_when_gated == weight_when_gated
                and abs(weight_when_gated) != float("inf")):
            raise ValueError(
                f"weight_when_gated must be a finite number of bits (got "
                f"{weight_when_gated!r}). Hard gating is 0.0: the edge then "
                "contributes nothing, which is what removing a reason means."
            )
        self.source = source
        self.modulates = modulates
        self.weight_when_gated = float(weight_when_gated)

    def __repr__(self) -> str:
        kind = ("hard" if self.weight_when_gated == 0.0
                else f"soft, w'={self.weight_when_gated} bits")
        return (f"Gate({self.source.name!r} modulates "
                f"{self.modulates.name!r} -> child, {kind})")


class IndependentEvidence(CPD):
    """Additive log-odds over independent parents, with optional gates.

        IndependentEvidence(
            baseline=0.001,
            weights={burglary: 9.88, quake: 8.18},        # bits
            gates=[Gate(calibrated, modulates=burglary)],
        )

    `calibrated` never appears in `weights`: a gate source is added as a parent
    automatically, at weight 0.0, which is what "contributes no evidence of its
    own, gating only" means. The inputs are the dict's keys plus the gate
    sources, so there is no separate parent list to keep in step.

    Binary child only: log-odds is a two-state notion and a three-state child has
    no single odds. Binary gate only for now; the multiplexer generalises to one
    weight per gate state, and widening later is cheap where narrowing is not.

    One gate per EDGE, not per node. A node may carry several so long as no two
    modulate the same edge, so "A supports H but is undercut by U1; B supports H
    but is undercut by U2" is written directly::

        gates=[Gate(u1, modulates=a), Gate(u2, modulates=b)]

    Gates may share a source, since one node can gate two edges, but an edge
    takes at most one: combining two is a modelling decision rather than an
    arithmetic one. Compound conditions go through an upstream OR-node.
    """

    def __init__(self, baseline, weights, gates=()):
        """The inputs are the keys of `weights`, plus any gate source.

        A gate source is a parent topologically, but that is a fact about the
        representation rather than something an author should have to restate:
        it is added automatically at weight 0.0, which is what "contributes no
        evidence of its own, gating only" means. Writing it into
        `weights` yourself is still legal and says the same thing.

        `baseline` is P(child) with every input absent.
        """
        if not 0.0 < baseline < 1.0:
            raise ValueError(
                f"baseline must be strictly between 0 and 1 (got {baseline}); it "
                "is P(child) with every parent absent, and an additive form "
                "cannot start from certainty."
            )
        ratios = dict(weights)
        for variable, w in ratios.items():
            if not (isinstance(w, (int, float)) and not isinstance(w, bool)
                    and w == w and abs(w) != float("inf")):
                raise ValueError(
                    f"the weight for {short(variable.name)!r} must be a finite "
                    f"number of bits (got {w!r}). Zero means the edge carries "
                    "nothing; a negative weight is evidence AGAINST. There is no "
                    "forbidden value other than an infinite one, which is the "
                    "point of working in bits rather than in a ratio."
                )

        gates = [gates] if isinstance(gates, Gate) else list(gates)
        parents = list(ratios)
        for gate in gates:
            for v in (gate.source, gate.modulates):
                if v not in parents:
                    parents.append(v)     # a gate source joins at weight 0.0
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
                    f"{short(gate.modulates.name)!r} is gated but carries no weight, "
                    "so there is nothing for the gate to select. Give it one, or "
                    "gate a different input."
                )
            if not gate.source.is_binary:
                raise ValueError(
                    f"gate {short(gate.source.name)!r} has states {gate.source.states}; "
                    "only binary gates are supported. The multiplexer generalises "
                    "to one weight per gate state, but that is not built."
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
        #: AUTHORED BITS, stored verbatim. Not re-derived from the nats below,
        #: because bits -> nats -> bits does not return the number that was
        #: written: speeding-camera carries 1.5154639175257731 and a document
        #: must hold what its author wrote.
        self.weights = {id(p): float(ratios.get(p, 0.0)) for p in parents}

        self._log_baseline = math.log(self.baseline / (1.0 - self.baseline))
        #: nats, derived once. Everything below this line is nats, because
        #: math.log is, and converting at every comparison is how a 1.4427
        #: factor goes missing.
        self._log_w = {k: v * _LN2 for k, v in self.weights.items()}
        #: id of a modulated edge's source -> (gate source, gated weight in nats)
        self._gated = {id(g.modulates): (g.source, g.weight_when_gated * _LN2)
                       for g in self.gates}

    def validate(self) -> None:
        """O(parents), not O(2**parents).

        The base implementation walks every row, which is the right check for a
        `Table`, whose rows are whatever somebody typed. Here every row is computed from a
        sigmoid of a finite sum, so there is
        no row that could be out of range or fail to sum to 1.

        This is not a relaxation. An additive form cannot produce an invalid row. The
        parameters are checked in
        `__init__` and the child is checked in `for_child`, and those are the only
        inputs a row is built from. `test_structured_cpds_really_are_valid_in_every_row`
        materialises small instances of each form and runs the full walk against
        them, so the claim is measured rather than asserted.

        It matters because `set_cpd` calls this. Without it, attaching a
        an additive CPD to a node costs 2**parents: measured at 2.0 seconds for
        eighteen parents, and hours at thirty. A form whose entire purpose is to
        describe a wide node without a table was building one on the way in.
        """
        pass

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
        return (f"it was EXTENDED with a weight of 0.0 bits, which "
                f"contributes nothing, so every answer is unchanged. Give "
                f"{short(added.name)!r} a weight if it should carry "
                "evidence.")

    def extended_to(self, parents):
        """A new parent joins at weight 0.0, which contributes nothing.

        `logit p = logit p0 + sum_i s_i log LR_i`, so a new parent is a new term
        and `log 1 = 0`. Every answer this CPD gave before is unchanged: which
        is exactly why adding a parent here does not have to destroy it, where
        adding one to a table does.
        """
        out = IndependentEvidence.__new__(IndependentEvidence)
        out.__dict__.update(self.__dict__)
        out.parents = tuple(parents)
        out.weights = {id(p): self.weights.get(id(p), 0.0)
                                 for p in parents}
        out._log_w = {k: v * _LN2 for k, v in out.weights.items()}
        return out

    def reorder(self, parents):
        """Only the parent tuple moves: the ratios are keyed by identity and the
        gate names its parents by object, so nothing else carries an order."""
        self._permutation(parents)                 # validates the set matches
        out = IndependentEvidence.__new__(IndependentEvidence)
        out.__dict__.update(self.__dict__)
        out.parents = tuple(parents)
        return out

    def weight(self, parent) -> float:
        """The weight in BITS this parent's edge carries when no gate applies."""
        return self.weights[id(parent)]

    def __repr__(self) -> str:
        g = "".join(f", {gate!r}" for gate in self.gates)
        return (f"IndependentEvidence({self.child.name!r} | "
                f"{', '.join(short(p.name) for p in self.parents)}; "
                f"baseline={self.baseline}{g})")
