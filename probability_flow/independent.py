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

from .cpd import CPD, as_implicit_distribution
from .variable import short

#: One conversion, defined once. Weights are authored and stored in BITS and the
#: arithmetic below is in NATS, because `math.log` is; multiplying by this at the
#: boundary is the whole of the conversion, and doing it at every comparison
#: instead is how a factor of 1.4427 goes missing.
_LN2 = math.log(2.0)

#: A gate source's implicit prior. Duplicated from `reveal` deliberately: this
#: module is core and may not import from `reveal`, and the value is part of what
#: a restriction MEANS rather than a reveal-game convention -- at 0.5 an unrevealed
#: gate would modulate its edge halfway, which is not a state anyone claimed.
GATE_SOURCE_IMPLICIT_PRIOR = 0.0


def _stable_key(variable):
    return variable.id if getattr(variable, "id", None) is not None else id(variable)


def _logit_bits(p: float) -> float:
    return math.log(p / (1.0 - p)) / _LN2


def _sigmoid_bits(bits: float) -> float:
    nats = bits * _LN2
    if nats >= 0.0:
        small = math.exp(-nats) / (1.0 + math.exp(-nats))
        return 1.0 - small
    return math.exp(nats) / (1.0 + math.exp(nats))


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

    __slots__ = ("source", "modulates", "_weight_when_gated")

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
        self._weight_when_gated = float(weight_when_gated)

    @property
    def weight_when_gated(self) -> float:
        """What the modulated edge carries while this gate holds, in bits. READ-ONLY.

        The CPD converts it to nats once, at construction, so assigning here
        changed nothing and reported nothing. A gate's weight is part of what
        the gate IS, so changing it means declaring the gate again and setting
        the CPD, which is the same amount of typing and cannot half-apply.
        """
        return self._weight_when_gated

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
        self._baseline = float(baseline)
        self._gates = tuple(gates)
        #: AUTHORED BITS, stored verbatim. Not re-derived from the nats below,
        #: because bits -> nats -> bits does not return the number that was
        #: written: speeding-camera carries 1.5154639175257731 and a document
        #: must hold what its author wrote.
        self._weights = {id(p): float(ratios.get(p, 0.0)) for p in parents}

        self._log_baseline = math.log(self._baseline / (1.0 - self._baseline))
        #: nats, derived once. Everything below this line is nats, because
        #: math.log is, and converting at every comparison is how a 1.4427
        #: factor goes missing.
        self._log_w = {k: v * _LN2 for k, v in self.weights.items()}
        #: id of a modulated edge's source -> (gate source, gated weight in nats)
        self._gated = {id(g.modulates): (g.source, g.weight_when_gated * _LN2)
                       for g in self.gates}

    @property
    def weights(self):
        """Parent id -> weight in bits. READ-ONLY, and that is the point.

        `_log_w` holds the same numbers in nats and is what every query reads,
        so a plain `cpd.weights[id(p)] = 3.0` used to be accepted, change
        nothing, and report nothing: the obvious thing a caller reaches for was
        a silent no-op. A mapping proxy makes it a TypeError instead. Use
        `set_weight`.
        """
        from types import MappingProxyType
        return MappingProxyType(self._weights)

    @property
    def gates(self):
        """The gates on this CPD. READ-ONLY.

        `_gated` is built from these once, at construction, so replacing the
        tuple changed nothing. Gates are declared when the CPD is written.
        """
        return self._gates

    @property
    def baseline(self) -> float:
        """P(child) with every parent absent, as a PROBABILITY. Read-only.

        `_log_baseline` holds the same number in nats and is what every query
        reads, so `cpd.baseline = 0.2` used to change nothing, report nothing,
        and then read back as 0.2: the object lied about itself. Use
        `set_baseline` or `shift_baseline`.
        """
        return self._baseline

    def set_baseline(self, probability: float) -> None:
        """Set the baseline, as a PROBABILITY.

        ABSOLUTE, SO IT IS A PROBABILITY, which is the same unit `set_prior`
        takes and the same unit the file format stores. The baseline is a claim
        about the world -- what the child is worth when none of its parents
        hold -- so it is the kind of thing you can write a sentence about, and
        sentences about it are in probabilities.

        `shift_baseline` is the relative form, and that one is in bits.
        """
        if not (isinstance(probability, (int, float))
                and not isinstance(probability, bool)
                and 0.0 < probability < 1.0):
            raise ValueError(
                f"a baseline is a probability strictly between 0 and 1 (got "
                f"{probability!r}). It is P(child) with every parent absent, so "
                "0 and 1 are both excluded: a baseline of 0 is a child no "
                "evidence can ever raise, and the log-odds of either is "
                "infinite."
            )
        self._baseline = float(probability)
        self._log_baseline = math.log(self._baseline / (1.0 - self._baseline))

    def shift_baseline(self, bits: float) -> float:
        """Move the baseline by `bits` of log-odds, and return the new probability.

        RELATIVE, SO IT IS IN BITS, and that is not a convention: a shift has no
        single meaning in probability space. Adding 0.1 to a baseline of 0.9 and
        to one of 0.5 are different operations, and one of them can leave the
        interval. Adding 1.5 bits is the same operation wherever you start, and
        cannot leave it.

        This is the primitive behind holding a node's starting credence fixed
        while its weights change: a weight moved by `d` bits moves the composite
        baseline by `q * d`, so shifting by `-q * d` puts it back.
        """
        if not (isinstance(bits, (int, float)) and not isinstance(bits, bool)
                and bits == bits and abs(bits) != float("inf")):
            raise ValueError(
                f"a shift is a finite number of bits (got {bits!r})"
            )
        self._log_baseline += float(bits) * _LN2
        # `_log_baseline` IS THE STATE and stays exact, so shifts compose however
        # far out they go. Only the REPORTED probability saturates: past about
        # 37 nats `odds / (1 + odds)` is exactly 1.0 in float64, and a baseline
        # of exactly 0 or 1 is one `set_baseline` refuses, because its log-odds
        # is infinite and no evidence could move the child afterwards. So the
        # probability is clamped to the nearest value strictly inside (0, 1)
        # while the log-odds behind it is not, which keeps "a shift never leaves
        # the interval" true rather than nearly true.
        if self._log_baseline >= 0.0:
            small = math.exp(-self._log_baseline)
            probability = 1.0 / (1.0 + small)
        else:
            odds = math.exp(self._log_baseline)
            probability = odds / (1.0 + odds)
        if probability >= 1.0:
            probability = math.nextafter(1.0, 0.0)
        elif probability <= 0.0:
            probability = math.nextafter(0.0, 1.0)
        self._baseline = probability
        return self._baseline

    def set_weight(self, parent, bits: float) -> None:
        """Set what one parent's edge carries, in BITS, keeping the derived form.

        This is how an edge is edited. The weight is the full swing in the
        child's log-odds between that parent holding and not holding, signed, so
        a negative weight argues AGAINST the child. The baseline does not move:
        it is P(child) with every parent absent, which is a claim about the
        world and not a function of any edge.
        """
        if parent not in self.parents:
            raise ValueError(
                f"{short(parent.name)!r} is not a parent of "
                f"{short(self.child.name) if self.child else 'this node'!r}, so "
                "it has no weight here. Add the edge first, which gives it a "
                "weight of 0.0, and then set it."
            )
        if not (isinstance(bits, (int, float)) and not isinstance(bits, bool)
                and bits == bits and abs(bits) != float("inf")):
            raise ValueError(
                f"a weight is a finite number of bits (got {bits!r})"
            )
        self._weights[id(parent)] = float(bits)
        self._log_w[id(parent)] = float(bits) * _LN2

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

    def partially_revealed(self, revealed, *, unrevealed_q, child=None):
        """This CPD with the unrevealed parents FOLDED into the baseline.

        The additive family interpolates where every other family marginalises,
        and the reason is in main.tex: the exponent is linear in the parents'
        states, so `E[f] = f(q)` holds exactly by linearity of expectation and
        restricting to the hyperplane IS averaging over the corners it stands in
        for. That identity holds in log-odds and fails in probability, which is
        why this is not the generic `CPD.partially_revealed` with different arithmetic
        -- it is a different operation, and which one applies is fixed by the
        shape of the CPD rather than chosen.

        STAYS IN FAMILY, which matters because a consumer rendering this to a
        judge wants a baseline and weights rather than a table of rows. Every gate
        case folds without leaving the family, and the third one is the only one
        that is not obvious:

          both source and modulated edge revealed   the gate survives intact
          source unrevealed                         `q` is 0 for a gate source,
                                                    so there is no gating and the
                                                    modulated edge keeps its own
                                                    weight
          source revealed, modulated edge NOT       the hidden edge's folded
                                                    contribution depends on the
                                                    source's state, so it is a
                                                    term LINEAR in that state and
                                                    absorbs into the source's own
                                                    weight

        That last case would break the additive form if the dependence were
        anything but linear. It is linear, so the fold is total.

        `unrevealed_q` is keyed by stable id and supplied by the caller; see
        `CPD.partially_revealed` for why the core does not look it up.
        """
        target = self.child if child is None else child
        if target is None:
            raise ValueError(
                "IndependentEvidence.partially_revealed needs a child to build a CPD "
                "for; pass child= when this CPD is not bound to a node"
            )

        shown = list(revealed)
        mine = {_stable_key(p): i for i, p in enumerate(self.parents)}
        stray = [p.name for p in shown if _stable_key(p) not in mine]
        if stray:
            raise ValueError(
                f"{stray} are not parents of {short(target.name)!r}; a revealed "
                "subset can only be a subset."
            )
        here = {_stable_key(p) for p in shown}
        sources = {_stable_key(g.source) for g in self.gates}

        def q_of(parent):
            key = _stable_key(parent)
            if key in sources:
                return GATE_SOURCE_IMPLICIT_PRIOR
            if key not in unrevealed_q:
                raise ValueError(
                    f"no implicit prior given for the unrevealed parent "
                    f"{parent.name!r}; every unrevealed parent needs one."
                )
            stated = unrevealed_q[key]
            if isinstance(stated, (int, float)) and not isinstance(stated, bool):
                # A stated number goes straight through rather than round-tripping
                # through a distribution, because `1 - (1 - 0.3)` is not 0.3.
                as_implicit_distribution(stated, parent)
                return float(stated)
            # THE MASS NOT ON THE FIRST STATE, which is what this family's
            # indicator means: a parent's weight is added whenever the parent is
            # in any state but its first. A multi-state parent arrives as a
            # distribution and this is the projection the fold needs, because a
            # weight is added or not and there is no third option.
            return 1.0 - as_implicit_distribution(stated, parent)[0]

        # Which gate applies to which edge, by stable key.
        gate_for = {_stable_key(g.modulates): g for g in self.gates}

        # PARENT ORDER FOLLOWS `shown`, which is the caller's order, because the
        # generic CPD.partially_revealed does the same and the two are one method.
        # Deriving it from the weights dict instead put the parents in whatever
        # order they were folded in, so a caller indexing rows by its own revealed
        # list read the states transposed. Measured as 0.332 off on exactly one
        # subset -- a revealed gate source with its modulated edge hidden -- which
        # is the only case where the fold writes a weight out of order.
        weights = {mirror: 0.0 for mirror in shown}
        mirror_of = {_stable_key(p): p for p in shown}

        shift = 0.0                       # what the hidden parents add, in bits
        for parent in self.parents:
            key = _stable_key(parent)
            own = self.weight(parent)
            gate = gate_for.get(key)
            if key in here:
                weights[mirror_of[key]] += own
                continue
            # hidden: fold it in at q, with its OWN weight -- an unrevealed gate
            # source sits at q = 0, so nothing is gated in the baseline
            q = q_of(parent)
            shift += q * own
            if gate is not None and _stable_key(gate.source) in here:
                # the hidden edge's weight depends on the revealed gate's state,
                # linearly, so it rides on the gate source's weight
                weights[mirror_of[_stable_key(gate.source)]] += q * (
                    gate.weight_when_gated - own)

        kept = []
        for gate in self.gates:
            if (_stable_key(gate.source) in here
                    and _stable_key(gate.modulates) in here):
                kept.append(Gate(
                    next(p for p in shown
                         if _stable_key(p) == _stable_key(gate.source)),
                    next(p for p in shown
                         if _stable_key(p) == _stable_key(gate.modulates)),
                    gate.weight_when_gated))

        folded = _sigmoid_bits(_logit_bits(self.baseline) + shift)
        if not shown:
            from .cpd import Table
            return Table(target, (), {(): folded})
        return IndependentEvidence(folded, weights, gates=kept).for_child(target)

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
        out._weights = {id(p): self.weights.get(id(p), 0.0)
                                 for p in parents}
        out._log_w = {k: v * _LN2 for k, v in out.weights.items()}
        return out

    #: A dropped parent is a dropped TERM. `logit p = logit p0 + sum_i s_i w_i`,
    #: so removing one leaves every other term and the baseline exactly as they
    #: were. That is also the ruling: dropping a parent edge must leave the
    #: ACTUAL baseline untouched, and move only the composite, which is computed
    #: on demand from the weights that remain and is stored nowhere.
    reducible = True

    def reduction_note(self, dropped) -> "str | None":
        """Gates are the part a caller does not expect to lose."""
        lost = [g for g in self.gates
                if g.source is dropped or g.modulates is dropped]
        if not lost:
            return None
        return ("ALSO dropped "
                + " and ".join(
                    f"the gate {short(g.source.name)!r} -> "
                    f"({short(g.modulates.name)!r} -> {short(self.child.name)!r})"
                    for g in lost)
                + ", because a gate cannot modulate an edge that is not there "
                  "and cannot be driven by a parent that is not either")

    def reduced_to(self, parents):
        """This CPD over fewer parents: drop the term, and any gate that touched it.

        A GATE GOES WHEN EITHER END DOES. It names a source and the edge it
        modulates, so losing either leaves it describing something that no
        longer exists. Keeping it is not an option: the serialised form would
        name a node that is not a parent, and reading that document back would
        RE-ADD the parent, because declaring a gate draws the edge it implies.
        The removal would then silently not have happened.
        """
        out = IndependentEvidence.__new__(IndependentEvidence)
        out.__dict__.update(self.__dict__)
        out.parents = tuple(parents)
        kept = {id(p) for p in parents}
        out._weights = {id(p): self.weights.get(id(p), 0.0) for p in parents}
        out._log_w = {k: v * _LN2 for k, v in out.weights.items()}
        out._gates = tuple(g for g in self.gates
                          if id(g.source) in kept and id(g.modulates) in kept)
        out._gated = {id(g.modulates): (g.source, g.weight_when_gated * _LN2)
                      for g in out.gates}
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
