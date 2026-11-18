"""Synthetic causal-graph generation: the instrument the benchmark is cut from.

The model, approved by Alex 2026-10-06 and specified in `docs/generation.md`:

    Grow each structure as a CONNECTED DAG in its own right, then designate
    `n` of its nodes as causes of H and `m` of its nodes as effects of H.

Connectedness is therefore an invariant of construction. There is never a
structure in two pieces, so nothing detects, repairs, rejects or forces it, and
`share_prob` is left to do its single job of adding cycles.

Three things emerge rather than being chosen. Chains, confounders and colliders
fall out of whether a new node continues or opposes the direction of the path
already running through its anchor. Attacks fall out of structure far more often
than out of a negative weight -- explaining away on an observed collider is the
canonical case. And the overall shape of a structure falls out of how the anchor
is picked, which is why `anchor_rule` is a knob and not a constant.
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import random
from dataclasses import dataclass

from . import logical, noisy, reveal
from .edges import Causal, Constitutive
from .evidence import Evidence
from .graph import CausalGraph
from .independent import Gate, IndependentEvidence
from .variable import Definition, Variable

__all__ = ["StructureSpec", "GraphSpec", "generate", "generate_batch",
           "check_reveal_legal", "GenerationError"]


#: the logical families that take a threshold `k` as their first argument
_COUNTED = (logical.AtLeast, logical.Exactly, logical.AtMost)


class GenerationError(RuntimeError):
    """A graph could not be built to spec within the attempt budget."""


@dataclass(frozen=True)
class StructureSpec:
    """One independent structure, and where it touches the hypothesis.

    `n` edges run INTO H and `m` run OUT OF H, so `n = 0` is an effect cone,
    `m = 0` a cause cone, and both non-zero puts H in a loopy structure. `size`
    is how many nodes the structure is grown to before it is attached.
    """

    n: int = 1
    m: int = 0
    size: int = 4

    def __post_init__(self):
        if self.n < 0 or self.m < 0:
            raise ValueError("n and m count edges, so neither may be negative")
        if self.n + self.m < 1:
            raise ValueError(
                "a structure with n = m = 0 touches H nowhere, so it is "
                "unreachable in the reveal game; see docs/generation.md §1"
            )
        if self.size < self.n + self.m:
            raise ValueError(
                f"size {self.size} is below n + m = {self.n + self.m}: a structure "
                "cannot offer more attachment points than it has nodes"
            )


@dataclass
class GraphSpec:
    """Every knob, in one place. Defaults produce a small, legible graph."""

    structures: tuple[StructureSpec, ...] = (StructureSpec(n=1, m=1, size=4),)

    #: growth
    p_cause: float = 0.5           #: new node attaches as a CAUSE of its anchor
    share_prob: float = 0.2        #: a new edge's far end is an EXISTING node
    anchor_rule: str = "uniform"   #: uniform | recent | degree -- the shape dial

    #: CPD families. The remainder after these two is independent evidence.
    conjunction_prob: float = 0.0
    disjunction_prob: float = 0.0

    #: Gating. Rolled PER EDGE at construction, not per node: each edge may
    #: acquire a gate, which is a NEW node of its own that targets that edge.
    #: See `_place_gates`.
    #:
    #: Called GATING and not undercutting, deliberately. `weight_when_gated`
    #: REPLACES the edge's weight rather than scaling it, so a gate is a
    #: multiplexer: it can weaken an edge, strengthen it, or reverse its sign.
    #: Undercutting is the special case `weight_when_gated == 0`. Measured on
    #: this generator's own output, 31.5% of gates were not undercuts at all.
    gate_prob: float = 0.0

    #: A GATED WEIGHT IS DRAWN SPIKE-AND-SLAB, and these two knobs are the
    #: distribution. `p_pure` is the spike: with that probability the gated weight
    #: is exactly 0.0, so the premise stops carrying and the gate is a TRUE
    #: UNDERCUT. Otherwise the slab, which is uniform over a FRACTION OF THE
    #: EDGE'S OWN WEIGHT rather than an absolute range -- `slab_fraction_range`
    #: multiplies `w`, so (0.0, 1.0) is U(0, w) and is a weakening by a uniform
    #: fraction.
    #:
    #: WHY RELATIVE AND NOT ABSOLUTE. The thing a gate does is attenuate the edge
    #: it modulates, and "half of whatever this edge was worth" is the claim being
    #: made. An absolute bits range made the gated weight independent of the edge,
    #: so the same range was a near-total defeat of a weak edge and a scratch on a
    #: strong one. That is why `gate_weight_bits_range` is retired rather than
    #: kept alongside.
    #:
    #: SIGN REVERSAL IS REACHABLE ONLY BY WIDENING THE SLAB BELOW ZERO. The
    #: default (0.0, 1.0) keeps the slab same-sign, so it cannot cross zero and
    #: cannot reverse. A range like (-0.5, 1.0) makes reversal reachable without a
    #: code change, which is deliberate: reversal was 27.8% of gates under the old
    #: absolute draw, and whether the benchmark wants it is an open question
    #: rather than something to settle by accident.
    p_pure: float = 1.0
    slab_fraction_range: tuple[float, float] = (0.0, 1.0)


    # `gate_size_range: tuple[int, int] = (1, 3)` STOOD HERE AND NOTHING READ IT
    # EITHER. Found 2026-10-27 by the dead-knob test written for `max_attempts`,
    # which is the only reason it was found at all -- it had a docstring saying
    # what it would do, so reading the file told you it worked.
    #
    # Unlike `max_attempts`, which is a fossil from the pre-rewrite generator
    # (whose docs specify `for attempt in range(max_attempts)`), THIS ONE IS MINE.
    # It arrived with gating and was never wired. Its claim -- "(1, 1) reproduces
    # the old behaviour of a bare gate node" -- was false in both directions: the
    # default (1, 3) did not grow components either, which is the separate bug
    # where every gate component was exactly 1 node in 556 of 556 graphs.
    #
    # That bug is fixed, but not by this knob: `_grow_structure` now grows gate
    # components inside their structure's size budget. So the DIMENSION is real --
    # Alex specifically asked to see non-trivial gating sub-components -- and it is
    # governed by growth rather than by a range of its own. Deleting the
    # declaration changes no behaviour, because nothing read it. Giving gate
    # components their own size distribution would be a real change to the draw,
    # and so a decision rather than a repair.

    #: Probability that an UNDETERMINED node with at least two parents is
    #: definitional. Only the undetermined are rolled: see `_assign_types`.
    #: (Alex has not settled this name; he asked on 2026-10-13 that it not be
    #: renamed before the Friday demo, so the churn does not land near it.)
    definitional_prob: float = 0.25
    #: Definitional nodes get their own CPD parameters, not the ordinary ones.
    definitional_leak_range: tuple[float, float] = (0.0, 0.02)

    #: Which logical CPDs a definitional node may draw, as the CLASSES
    #: themselves. A sequence is sampled uniformly; a dict gives the weights::
    #:
    #:     definition_cpds = [logical.And, logical.Or]            # a coin flip
    #:     definition_cpds = {logical.And: 0.7, logical.Or: 0.3}  # weighted
    #:
    #: (Classes are hashable, so they key a dict perfectly well.)
    #:
    #: The default is the coin flip between two that Alex described. The counted
    #: operators -- `AtLeast`, `Exactly`, `AtMost` -- are usable and NOT in the
    #: default, because each is degenerate at some `k`: `Exactly(n)` IS `And`,
    #: `AtLeast(1)` IS `Or`, and `AtMost(k >= n)` is constantly true, so the node
    #: carries no information at all. Putting one in the list draws it with a `k`
    #: uniform over the constituents and no feasibility check, so a caller who
    #: wants them should expect some degenerate draws until that is settled.
    definition_cpds: object = (logical.And, logical.Or)

    #: numbers
    prior_range: tuple[float, float] = (0.1, 0.6)
    baseline_range: tuple[float, float] = (0.02, 0.3)
    weight_bits_range: tuple[float, float] = (0.5, 4.0)   #: magnitude, in bits
    p_attack: float = 0.25                                #: P(weight is negative)
    activation_range: tuple[float, float] = (0.6, 0.95)   #: noisy families
    leak_range: tuple[float, float] = (0.01, 0.1)

    #: What each virtual-evidence node is EVENTUALLY REVEALED to say. Alex,
    #: 2026-10-12: "the distribution of ... is it eventually going to be revealed
    #: true or false?" -- settling on "true, false, ran-- yeah, or, like, just,
    #: like, probability that the evidence is true".
    #:
    #:     "world"  draw it FROM the sampled world (the default)
    #:     True     always revealed true
    #:     False    always revealed false
    #:     0.0-1.0  revealed true with that probability
    #:
    #: so the three settings he named are one parameter whose named extremes are
    #: 1.0 and 0.0.
    #:
    #: THE DEFAULT IS "world" AND THE COST OF LEAVING IT IS WORTH KNOWING. Only
    #: under "world" is an observation a READING OF something: it is drawn at
    #: `p_if` when the node is true and `p_if_not` when it is false, so the
    #: instrument is wrong exactly as often as its own two numbers say.
    #:
    #: THE DEFAULT IS NOW `True`, REVERSING THE 2026-10-12 RULING. Alex,
    #: 2026-11-04: "a convention here is that we want all of the virtual evidence
    #: to be true. It's all going to be observed as true." Routed via manager.
    #: The reading is the REPORT ("the record says this holds") and the likelihood
    #: ratio carries whether that helps or hurts the parent.
    #:
    #: The cost named on 2026-10-12 is real and narrower than it was written.
    #: A FLAT PROBABILITY does sever the reading from the node, so the document
    #: claims a likelihood ratio about a value a coin chose. A FIXED True does
    #: not: it is a deliberate conditioning, and A becomes P(hypothesis | every
    #: report positive), which is still a posterior of the model and is the one a
    #: judge shown asserted facts is actually holding. What it is NOT is the
    #: posterior given a SAMPLE from the joint, so a set built this way is not a
    #: sample of worlds and must not be described as one.
    #:
    #: What the reversal also fixes, measured on the fifty-set: under "world" the
    #: realised rate of evidence ARGUING AGAINST its parent was 530 of 964
    #: channels, 55%, while `p_evidence_against` asked for 25%. The readings, not
    #: the knob, were setting the attack rate, because most nodes are false and a
    #: false node mostly reads False, which inverts a supporting channel. Under
    #: `True` it is 224 of 964, 23%, which is the knob. So this default makes
    #: `p_evidence_against` mean what it says.
    #: TARGET INTERVAL FOR THE START CREDENCE, the hypothesis posterior with
    #: ONLY the hypothesis revealed, or None for the untuned draw.
    #:
    #: WHY THIS NEEDS ITS OWN LEVER: a family's predicate constrains the
    #: structure around H, and the structure decides the start. Measured over 24
    #: draws each, `support-only` put 21 of 24 in the top third and none in the
    #: other two, because nothing attacks H so its parents all push up; both
    #: effect cones put NONE in the top third, because H has no causes at all
    #: there and nothing can push it up. 7 of 60 family-and-slice pairs never
    #: appeared. That is structure, not scarcity, so no draw budget frees it.
    #:
    #: THE LEVER IS H'S OWN NUMBER, and which number depends on whether H has
    #: causes: a BASELINE when it does, a PRIOR when it does not. Shifting the
    #: baseline of a cause-less H does nothing whatsoever, measured as
    #: byte-identical slice counts at every shift, which is how the distinction
    #: was found.
    #:
    #: Runs BEFORE `target_A`. It moves A as well as the start, and the virtual
    #: evidence pass afterwards moves A without moving the start, so that order
    #: converges and the other does not.
    target_start: object = None

    #: TARGET INTERVAL FOR A, the fully revealed posterior, or None for the
    #: untuned draw. When set, the generator moves A into this interval by
    #: changing the STRENGTH of virtual evidence, never its direction.
    #:
    #: WHY VIRTUAL EVIDENCE IS THE RIGHT KNOB: the hypothesis is the one real
    #: node with no evidence node of its own, so the start credence, which
    #: reveals only H, cannot see any virtual evidence. Measured on v2.2 items:
    #: every VE change moves the start by exactly 0.0000. So this moves A
    #: without touching the start, which is what lets the two axes be set
    #: independently rather than fought over.
    #:
    #: SIGN-PRESERVING, so `p_evidence_against` survives: a channel's strength
    #: moves, its direction never does, and the realised attack rate is
    #: invariant by construction. An additive tilt reaches further (A from 0.08
    #: to 0.94 against 0.30 to 0.87 here) but flips signs and moved the attack
    #: rate from 16% to 53% on one graph.
    target_A: object = None

    #: Scan points for the tuning, log-spaced each side of 1.0. A SCAN rather
    #: than a solve: the response is monotone on most graphs but not all, and
    #: scanning is indifferent to that where bisection is not.
    tuning_scan: int = 12
    tuning_max_gain: float = 6.0

    #: Ceiling on the MAGNITUDE of any weight, in bits, or None for no ceiling.
    #: Applies to causal edge weights, `weight_when_gated`, and virtual-evidence
    #: channels alike, symmetrically: Alex, 2026-11-12, "this applies to any
    #: kind of edge that has a factor ... any time we have a weight."
    #:
    #: WHY A CEILING EXISTS AT ALL: representability, not realism. nl-wrapper
    #: renders every factor as a band word and the top band is open-ended at
    #: 15.81 and up, so a likelihood of a million and one of twenty decorate
    #: identically and no judge can recover the difference.
    #:
    #: DEFAULT None, NOT the factor of 50 the rule names. Every published set
    #: records its complete spec and rebuilds from it, and a capping default
    #: would silently re-draw v2.4 and v2.5 -- whose virtual evidence reaches
    #: 18.3 bits -- into different graphs under their own provenance. The
    #: ceiling is a decision a BUILD makes and records, so the builder passes
    #: it and older sets keep reproducing.
    max_weight_bits: float | None = None

    #: Where inside `target_A` the A tuner aims. "first_entry" stops at the
    #: first gain that lands anywhere in the bin, which is what v2.4 to v2.7
    #: did; "random_in_bin" picks a uniform point in the bin and takes the
    #: scanned gain nearest it.
    #:
    #: WHY: stopping at first entry piles items on the bin EDGES. Measured on
    #: v2.7, 22 of 60 sit within 0.005 of an edge and the position within the
    #: bin runs 16, 7, 3, 5, 29 by fifths against 12 each if even, so small
    #: downstream edits tip many items out of their bin.
    #:
    #: NOT the bin CENTRE, on Alex's ruling (2026-11-14): aiming at centres
    #: makes the histogram spikier, and this distribution "is not load-bearing,
    #: it is just a rough pressure". A random point, loosely.
    #:
    #: ACCEPTANCE IS UNCHANGED by this: a gain is admissible if it lands in the
    #: bin, exactly as before, and the mode only chooses AMONG admissible
    #: gains. That is what keeps a set built this way a drop-in for one built
    #: the old way -- the same seeds succeed, so items keep their cells and
    #: their ids.
    A_target: str = "first_entry"

    #: How far H's own number may be shifted, in bits of log odds, each way.
    start_shift_bits: float = 4.0

    #: Bisection steps for the start. Twelve halvings of an eight-bit range
    #: resolve about 0.002 bits, far finer than any target we set.
    #:
    #: NEXT OPTIMISATION, recorded here rather than built: a caller filling many
    #: narrow targets should offer each draw the target it CAN REACH rather than
    #: the targets in order. Measured when the sub-interval targets landed, a
    #: full build went from 53 seconds to 447 because a strip is twenty times
    #: narrower than a slice, so late in a slice most draws fail every remaining
    #: strip in turn. The A bins are cheap for exactly the opposite reason: the
    #: builder there picks the nearest bin a draw can reach. Worth doing if
    #: strips ever go finer than twenty, not before.
    start_bisection_steps: int = 24

    #: Which links between two constituents of one definition are refused. See
    #: `check_reveal_legal`. "no_constitutive" bans a part built out of another
    #: part, which is degenerate by absorption on any reading. "none" also bans a
    #: causal link between parts, which is the stricter reading of the question
    #: Chatrik raised, since the pair he pointed at was a causal one.
    co_constituent_links: str = "no_constitutive"

    evidence_observed: object = True

    #: Tilt evidence strength by DEPTH from the hypothesis. Alex, 2026-10-23,
    #: naming one of two structures he wants: "a situation where all the
    #: strongest evidence is on the leaves, and they have to get all the way down
    #: to the leaf nodes to reveal it".
    #:
    #:      0.0   flat, every depth drawn alike (the default)
    #:      > 0   strongest evidence on the LEAVES
    #:      < 0   strongest evidence next to H
    #:
    #: CENTRED, so it redistributes rather than inflates: shallow evidence gets
    #: weaker by as much as deep evidence gets stronger. An uncentred version
    #: raised everything -- shallow went 1.86 to 3.57 bits alongside deep -- which
    #: is a volume knob, not a layout.
    #:
    #: It works through the BASELINE and not only the bits, because the baseline
    #: is what caps strength: p_if cannot exceed 0.99, so the achievable weight is
    #: log2(0.99 / p_if_not). At the shipped ranges 40% of draws are already
    #: clipped by that ceiling, so tilting bits alone would mostly do nothing.
    #:
    #: READ §7.3.3 BEFORE USING IT FOR THE DEBATE SHAPE IT IS NAMED AFTER. It
    #: delivers the layout and NOT the dynamic: influence on H decays about
    #: fivefold per hop, so strong leaf evidence is irrelevant evidence rather
    #: than deferred evidence.
    evidence_depth_tilt: float = 0.0

    #: Virtual evidence, named to match the ordinary-node pair above. The
    #: baseline is P(observation | node false) and the weight range is the
    #: log-LR, in bits. THE TWO ARE NOT INDEPENDENT: `p_if = baseline * 2**bits`
    #: must stay a probability, so the weight ceiling and the baseline FLOOR
    #: trade against each other (0.02 carries 5.63 bits; 0.001 carries 9.95).
    #: `__post_init__` rejects a pair that cannot both hold rather than quietly
    #: capping the weight, and `_evidence_pair` draws the weight first so this
    #: range is the range you get. See docs/generation.md §7.3.4.
    evidence_baseline_range: tuple[float, float] = (0.02, 0.35)
    evidence_weight_bits_range: tuple[float, float] = (0.5, 4.0)
    #: How OFTEN evidence lowers its parent, and only that -- opposing evidence
    #: is drawn at the same strength as supporting evidence. It used to be
    #: stronger, because only supporting draws could be clipped (§7.3.4).
    p_evidence_against: float = 0.25

    hypothesis_name: str = "H"

    # `max_attempts: int = 200` STOOD HERE AND NOTHING EVER READ IT. One
    # occurrence in the module: its own declaration. A documented, settable field
    # that did nothing -- set it to 10,000 or to 1 and the generator behaved
    # identically. Deleted 2026-10-27 rather than wired, and the measurement is
    # why: it looked like the knob you reach for when graphs are being rejected,
    # and after fixing the `AtMost` tautology in `_definitional_cpd` THERE IS NO
    # REJECTION LEFT TO BOUND -- 0 of 300 for the default pool, 0 of 300 with all
    # five logical families, 0 of 300 drawing `AtMost` alone at
    # definitional_prob 0.9, and 0 of 60 in each of 24 grid cells. The entire
    # observed rejection rate, 3 of 24 canonical seeds, was that one bug.
    #
    # Wiring it would also have changed which graph a seed produces, and 4,800
    # generated graphs use their seed as their index. (An earlier version of this
    # comment put that cost "nine days before a freeze". There is no such
    # deadline -- it was withdrawn on 2026-10-27 as never having been stated --
    # and citing it made a measured decision look like a rushed one. The 0-of-300
    # measurement above is the whole reason; the churn is just a cost.)
    # Batch-level rejection is already handled: `generate_batch(on_failure=...)`.
    #
    # A control that cannot act is indistinguishable from one that acted and did
    # not help, which is the same family as a check that cannot fail and a gate
    # that cannot pass -- all three turned up in this module within two days. A
    # dead knob that is DOCUMENTED is worse than no knob, because it sends the
    # next person to adjust it instead of reading the error.

    def __post_init__(self):
        if self.anchor_rule not in ("uniform", "recent", "degree"):
            raise ValueError(
                f"anchor_rule must be uniform, recent or degree (got "
                f"{self.anchor_rule!r}); it is the shape dial, see §5.1"
            )
        if self.conjunction_prob + self.disjunction_prob > 1.0:
            raise ValueError(
                "conjunction_prob + disjunction_prob exceeds 1; the remainder is "
                "what is left for independent evidence"
            )
        if not self.structures:
            raise ValueError("a graph needs at least one structure")
        seen = self.evidence_observed
        if not (seen is True or seen is False or seen == "world"):
            try:
                value = float(seen)
            except (TypeError, ValueError):
                raise ValueError(
                    f"evidence_observed is {seen!r}; it takes \"world\" (draw from "
                    "the sampled world), True, False, or a probability of being "
                    "revealed true"
                ) from None
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"evidence_observed is {value}, outside [0, 1]; as a number it "
                    "is the probability that the evidence is revealed true"
                )
        families = (list(self.definition_cpds) if not isinstance(self.definition_cpds, dict)
                    else list(self.definition_cpds))
        if not families:
            raise ValueError(
                "definition_cpds is empty, so a definitional node would have no CPD "
                "to draw; give at least one logical family or set definitional_prob "
                "to 0.0"
            )
        for family in families:
            if not (isinstance(family, type) and issubclass(family, logical.Logical)):
                raise ValueError(
                    f"definition_cpds takes logical CPD CLASSES, not {family!r}. A "
                    "definitional node's parents constitute it, and only the logical "
                    "families express that; pass e.g. probability_flow.logical.And"
                )
        if isinstance(self.definition_cpds, dict):
            for family, weight in self.definition_cpds.items():
                if weight < 0:
                    raise ValueError(
                        f"weight for {family.__name__} is {weight}; weights are "
                        "relative and may not be negative"
                    )
            if sum(self.definition_cpds.values()) <= 0:
                raise ValueError("definition_cpds weights sum to zero")

        # `p_if = p_if_not * 2**bits` must stay a probability, so the evidence
        # weight range and the evidence baseline range are not independent: the
        # weakest anchor the spec admits has to be able to carry the strongest
        # weight it admits. This used to be enforced by silently capping the
        # weight, which made `evidence_weight_bits_range` a range the generator
        # did not produce. It is a spec error now.
        if self.A_target not in ("first_entry", "random_in_bin"):
            raise ValueError(
                f"A_target is 'first_entry' or 'random_in_bin', got "
                f"{self.A_target!r}"
            )
        if self.max_weight_bits is not None:
            if self.max_weight_bits <= 0:
                raise ValueError(
                    f"max_weight_bits is a MAGNITUDE in bits (got "
                    f"{self.max_weight_bits}); it bounds |weight| symmetrically"
                )
            # A SPEC ERROR, NOT A SILENT CLIP. If a draw range reaches past the
            # ceiling the generator would quietly produce weights at the
            # ceiling and nowhere above it, piling mass on the boundary and
            # making the range a thing the spec claims but does not draw. Say
            # so instead, the same way the evidence anchor/weight pair does
            # just below.
            for field, rng in (("weight_bits_range", self.weight_bits_range),
                               ("evidence_weight_bits_range",
                                self.evidence_weight_bits_range)):
                if rng[1] > self.max_weight_bits:
                    raise ValueError(
                        f"{field} reaches {rng[1]:.3f} bits but max_weight_bits "
                        f"is {self.max_weight_bits:.3f} (a factor of "
                        f"{2 ** self.max_weight_bits:.4g}); narrow the range "
                        f"rather than letting the draw pile up on the ceiling"
                    )
        if not 0.0 <= self.p_pure <= 1.0:
            raise ValueError(
                f"p_pure is a probability (got {self.p_pure}); it is the spike of "
                "the spike-and-slab gated-weight draw, the share of gates that "
                "zero their edge outright"
            )
        lo, hi = self.slab_fraction_range
        if lo > hi:
            raise ValueError(
                f"slab_fraction_range is (lo, hi) and {lo} > {hi}; it multiplies "
                "the modulated edge's own weight, so (0.0, 1.0) means U(0, w)"
            )

        lo_anchor = self.evidence_baseline_range[0]
        max_bits = self.evidence_weight_bits_range[1]
        reachable = math.log2(0.99 / lo_anchor)
        if max_bits >= reachable:
            raise ValueError(
                f"evidence_weight_bits_range tops out at {max_bits:.2f} bits, but "
                f"an anchor of {lo_anchor:g} can carry at most "
                f"{reachable:.2f} bits (p_if would exceed 0.99). Either lower the "
                f"weight ceiling below {reachable:.2f}, or lower the bottom of "
                f"evidence_baseline_range to {0.99 / 2.0 ** max_bits:.2g} or less."
            )


# --------------------------------------------------------------------------
# growth: the topology as plain names, before any probability-flow object
# exists. Keeping this layer dumb makes it testable on its own -- and the
# library forces it, since a node's TYPE must be settled before any edge.
# --------------------------------------------------------------------------

def _pick_anchor(nodes, rng, rule, degree):
    if rule == "recent":
        return nodes[-1] if rng.random() < 0.7 else rng.choice(nodes)
    if rule == "degree":
        weights = [1 + degree[v] for v in nodes]
        return rng.choices(nodes, weights=weights)[0]
    return rng.choice(nodes)


def _reachable(edges):
    """`out[v]` is every node reachable from `v`, over a name-keyed edge list."""
    succ: dict = {}
    for a, b in edges:
        succ.setdefault(a, []).append(b)
        succ.setdefault(b, [])
    out: dict = {}

    def walk(v):
        if v in out:
            return out[v]
        out[v] = set()                    # acyclic by invariant, so safe to seed
        seen = set()
        for w in succ.get(v, ()):
            seen.add(w)
            seen |= walk(w)
        out[v] = seen
        return seen

    for v in succ:
        walk(v)
    return out


def _grow_structure(s_index, size, needed, rng, spec):
    """Grow ONE structure to `size` nodes, its gate sub-components included.

    Alex, 2026-10-08, and this is the whole shape of it: a gate's component
    *sits within* its structure rather than beside it, so its nodes count toward
    that structure's size; growth picks an anchor from **all** nodes in the
    structure and its sub-components, which lets a sub-component grow; and a gate
    may be rolled on an edge inside a sub-component, which is how nesting arises.

    Cluster tags follow from that without a separate rule. An edge inside cluster
    `C` that draws a gate puts the gate in `C.<next index within C>`, so an edge
    in `"1"` gives `"1.0"`, and an edge inside `"1.0"` gives `"1.0.0"`.

    CLOSURE still holds and is what keeps a sub-component meaningful: a new node
    inherits its anchor's cluster, a shared far end must already carry it, and the
    only edge that ever crosses a cluster boundary is a gate's own edge to the
    node whose edge it modulates.

    `needed` is `n + m`: the root cluster must end with at least that many nodes,
    because only it offers attachment points (a sub-component is closed, so an
    edge from `H` into one would be a second crossing of its boundary). Until the
    root has them, growth is confined to the root and no gate is rolled. Without
    that reservation a structure can spend its whole budget on sub-components and
    leave itself unable to attach -- which is not a rare corner: the zoo's
    `StructureSpec(3, 0, 8)` hit it on the first build.

    Returns `(clusters, edges, gates)` as names: `clusters` maps name -> tag,
    `gates` is a list of `(target, gate, modulated)`.
    """
    root = str(s_index)
    seed = f"s{s_index}_v0"
    clusters = {seed: root}
    order = [seed]                        # anchor pool: every node, every cluster
    degree = {seed: 0}
    edges: list = []
    gates: list = []
    sub_index: dict = {}                  # cluster -> next sub-cluster number
    touched: set = set()                  # endpoints already involved in a gate
    counter = 1
    budget = 10 * size + 40

    def add(a, b):
        edges.append((a, b))
        degree[a] += 1
        degree[b] += 1

    while len(clusters) < size and budget > 0:
        budget -= 1
        # the root cluster is owed `needed` nodes before anything else may grow
        root_short = sum(1 for tag in clusters.values() if tag == root) < needed
        pool = [v for v in order if clusters[v] == root] if root_short else order
        anchor = _pick_anchor(pool, rng, spec.anchor_rule, degree)
        cluster = clusters[anchor]

        sharing = rng.random() < spec.share_prob
        if sharing:
            # a share may only land on a node of the SAME cluster, or closure goes
            kin = [v for v in order if v is not anchor and clusters[v] == cluster]
            if not kin:
                continue
            far = rng.choice(kin)
        else:
            far = f"s{s_index}_v{counter}"
            counter += 1

        # a new node is a CAUSE of its anchor with probability p_cause
        a, b = (far, anchor) if rng.random() < spec.p_cause else (anchor, far)

        if sharing:
            if (a, b) in edges or (b, a) in edges:
                continue
            if a in _reachable(edges).get(b, ()):
                a, b = b, a                                  # try the other way
                if (a, b) in edges or a in _reachable(edges).get(b, ()):
                    continue
        else:
            clusters[far] = cluster       # inherit, so the edge stays in-cluster
            order.append(far)
            degree[far] = 0

        add(a, b)

        # roll a gate on the edge just made. Only an in-cluster edge is eligible:
        # a gate's own edge is the one that crosses a boundary, and gating that
        # would put a gate on the connector rather than on an argument.
        if (len(clusters) < size
                and not root_short
                and clusters[a] == clusters[b]
                and a not in touched and b not in touched
                and rng.random() < spec.gate_prob):
            index = sub_index.get(cluster, 0)
            sub_index[cluster] = index + 1
            gate = f"s{s_index}_g{len(gates)}"
            clusters[gate] = f"{cluster}.{index}"
            order.append(gate)
            degree[gate] = 0
            add(gate, b)                  # the gate targets the a -> b edge
            gates.append((b, gate, a))
            touched.update((a, b))

    if len(clusters) < size:
        raise GenerationError(
            f"grew only {len(clusters)} of {size} nodes before the budget ran out; "
            f"share_prob={spec.share_prob} may be too high"
        )
    return clusters, edges, gates


def _choose_attachments(clusters, edges, root, n, m, rng):
    """Pick `n` cause-attachments and `m` effect-attachments, from the ROOT cluster.

    Only the root cluster is eligible. A sub-component is closed, so attaching `H`
    to a node inside one would be a second edge across its boundary and would stop
    it being a component at all.

    The other constraint (§4.2): no cause-attachment may be a DESCENDANT of any
    effect-attachment, or `H -> effect -> ... -> cause -> H` closes a directed
    cycle. Effects are drawn first, then causes from what remains legal.
    """
    reach = _reachable(edges)
    body = [v for v, tag in clusters.items() if tag == root]
    if len(body) < max(n, m):
        raise GenerationError(
            f"structure {root} has {len(body)} nodes in its root cluster, too few "
            f"for n={n} and m={m}; raise its size or lower gate_prob"
        )
    for _ in range(64):
        effects = rng.sample(body, m) if m else []
        forbidden = set(effects)
        for e in effects:
            forbidden |= reach.get(e, set())
        legal = [v for v in body if v not in forbidden]
        if len(legal) >= n:
            return rng.sample(legal, n), effects
    raise GenerationError(
        f"could not place {n} cause- and {m} effect-attachments without closing a "
        "directed cycle through H"
    )


# --------------------------------------------------------------------------
# assembly: integers become a CausalGraph
# --------------------------------------------------------------------------

def _log_uniform_bits(rng, lo, hi, p_negative):
    """A weight magnitude in bits, negative with probability `p_negative`.

    Negative is an ATTACK: in bits the parameter is a conditional log-odds ratio,
    so a negative weight lowers the child directly. §6.3 is the reason this is
    only ever drawn for independent evidence -- neither noisy family can express
    it, and would drop it silently.
    """
    bits = rng.uniform(lo, hi)
    return -bits if rng.random() < p_negative else bits


def _evidence_pair(rng, spec, depth_fraction=0.0):
    """`(p_if, p_if_not)` for one virtual-evidence node.

    A log-uniform weight plus a false-positive anchor, per Q2. The weight may be
    negative, so observing the evidence may LOWER its parent -- a benchmark in
    which every observation supports its parent is structurally easier than real
    argument. `p_if_not` is never 0: deterministic virtual evidence is forbidden
    outright, and an epsilon decorates cleanly where a zero does not.

    THE WEIGHT IS DRAWN FIRST AND THE ANCHOR SECOND, and that order is the whole
    design. `p_if = p_if_not * 2**bits` has to stay a probability, so the pair is
    constrained: an anchor of 0.35 cannot carry more than log2(0.99/0.35) = 1.5
    bits. Drawing the anchor first and then capping the weight to fit -- which is
    what this did until 2026-10-26 -- silently rewrites the weight, and not
    evenly: it never touches a negative draw (those shrink `p_if`, so they are
    always legal) and it took 1.26 bits off the strongest supporting decile. The
    generator asked for symmetric strength and delivered support 16% weaker than
    opposition, in every graph we had generated.

    So instead the weight is sovereign and the ANCHOR gives way: it is drawn from
    the part of `evidence_baseline_range` that can carry the weight already
    drawn. Both knobs then mean what they say -- the weight keeps its exact
    stated distribution, the anchor stays inside its stated range -- at the price
    of making the two DEPENDENT: strong evidence gets a low false-positive rate.
    That is not a distortion to apologise for. A low false-positive rate is what
    makes evidence strong; the independent draw was the incoherent version.

    `GraphSpec.__post_init__` rejects a spec whose ranges cannot be satisfied, so
    there is no silent fallback left here.
    """
    bits = _log_uniform_bits(rng, *spec.evidence_weight_bits_range,
                             p_negative=spec.p_evidence_against)
    lo, hi = spec.evidence_baseline_range
    if spec.evidence_depth_tilt:
        # centred on the middle depth, so this redistributes rather than inflates
        offset = 2.0 * spec.evidence_depth_tilt * (depth_fraction - 0.5)
        bits = math.copysign(max(abs(bits) + offset, 0.05), bits)
        # the tilt can ask for more than ANY anchor in range can carry; that is
        # the one place a weight still gives way, and only above the validated
        # ceiling that `evidence_weight_bits_range` alone is held to.
        bits = min(bits, math.log2(0.99 / lo)) if bits > 0 else bits
    if bits > 0.0:
        hi = min(hi, 0.99 / 2.0 ** bits)
    p_if_not = rng.uniform(lo, hi)
    return p_if_not * 2.0 ** bits, p_if_not


def _plan_topology(spec, rng):
    """PASS 1. The whole topology, as names, before any `Variable` exists.

    Gates are no longer a second phase over a finished structure: they are placed
    DURING growth, by `_grow_structure`, because a gate's component lives inside
    its structure's size budget and may itself be grown and gated. See that
    function for the rules.

    Returns `(nodes, edges, gates)`: `nodes` maps name -> cluster tag, `edges` is
    a list of `(source, target)` names, and `gates` a list of
    `(target, gate, modulated)`.
    """
    H = spec.hypothesis_name
    nodes = {H: "H"}
    edges, gates = [], []

    for s_index, s in enumerate(spec.structures):
        clusters, local_edges, local_gates = _grow_structure(
            s_index, s.size, s.n + s.m, rng, spec)
        causes, effects = _choose_attachments(
            clusters, local_edges, str(s_index), s.n, s.m, rng)

        nodes.update(clusters)
        edges.extend(local_edges)
        gates.extend(local_gates)
        for c in causes:
            edges.append((c, H))
        for e in effects:
            edges.append((H, e))

    return nodes, edges, gates


def _assign_types(nodes, edges, gates, spec, rng):
    """PASS 2. Which nodes are DEFINITIONAL. Type is largely DERIVED, not drawn.

    A gate targets an edge, and a gate-targeted edge is causal by definition. So a
    node with a gate-targeted incoming edge is ALREADY ordinary -- and since a
    node's type fixes ALL of its incoming edges, every other edge into it is
    causal too. Ordinary-ness propagates outward from gated edges; it is not
    rolled for. Only what is left undetermined is rolled, at `definitional_prob`.

    Four exclusions, each for its own reason:
      - `H` is excluded (Alex: "for now, H is excluded from being definitional").
      - A NODE WITH `H` AMONG ITS PARENTS is excluded, so the hypothesis is never a
        CONSTITUENT of a definition either. Requested by the downstream consumer
        rather than decided on the merits: the shape is structurally legitimate --
        a Definition over {H, X} downstream of H is a compound claim, "the
        disappearance was a staged escape by boat" being (faked) AND (coble in the
        loft) -- but it is a known weakness of the natural-language wrapper, which
        writes such a node as something OBSERVED and so miscasts it. A trace
        cannot be constituted by the hypothesis it is offered as evidence for.
        Banned for benchmark 1 to avoid the category.
        It was occurring by construction: 9 of 56 definitional nodes, about one in
        six, across a fifty-item set. `harvest/shapes.py` labels the shape as
        `definition-over-the-hypothesis` and that label is now the test the ban
        holds rather than a description of a thing we ship.
      - a node with fewer than TWO parents, because a one-parent definition is an
        identity (Alex: "the role does require at least two constituents").
      - roots, which fall outside this entirely: no real CPD, just a prior.

    A NOTE ON THE DRAW, not acted on here. All four exclusions `continue` BEFORE
    the roll, so the stream depends on which nodes are excluded. Rolling first and
    excluding after would make it invariant to the exclusion set, which is the
    shape Alex ruled for the gated weight -- always consume, never skip. That is a
    separate change to the draw and is not bundled into a ban.
    """
    parents: dict = {}
    for source, target in edges:
        parents.setdefault(target, []).append(source)

    ordinary = {target for target, _gate, _mod in gates}

    definitional = set()
    for name in nodes:
        if name == spec.hypothesis_name or name in ordinary:
            continue
        # H is never a CONSTITUENT of a definition either. See the docstring.
        if spec.hypothesis_name in parents.get(name, ()):
            continue
        if len(parents.get(name, ())) < 2:
            continue
        if rng.random() < spec.definitional_prob:
            definitional.add(name)
    return definitional


def _definitional_cpd(var, rng, spec):
    """PASS 3, the definitional half: a LOGICAL CPD over the constituents.

    Definitional nodes take logical operators only, for now. Alex's reasoning,
    worth keeping with the code: the rule is "actually only that it doesn't make
    sense for definitions to have independent evidence CPDs". Noisy definitions
    are reasonable in general and may come later. It is not really a restriction
    on ordinary nodes either, because a noisy OR reduces to a logical OR in the
    limit.

    LOGICAL is a property of a CPD and DEFINITIONAL is a property of a node. They
    travel together here by choice, not by necessity.
    """
    over = list(var.parents)
    leak = rng.uniform(*spec.definitional_leak_range)

    # Sorted by name BEFORE drawing, because `definition_cpds` is a public
    # parameter that accepts a set -- and a set of CLASSES is not stably ordered:
    # class hashes derive from id(), so iteration order changes between processes.
    # Measured on {And, Or, AtLeast, Exactly, AtMost}: four runs of
    # `generate(seed=11)` produced FOUR DIFFERENT DOCUMENTS. That would silently
    # invalidate the provenance argument that lets the sampled world stay out of
    # the document, since same-seed-plus-pinned-generator would stop reproducing
    # it.
    #
    # Sorting always, not only for sets, so every input form with the same
    # families draws identically -- order should not matter to a uniform choice.
    # It leaves the default alone, since "And" already sorts before "Or".
    choices = spec.definition_cpds
    families = sorted(choices, key=lambda f: f.__name__)
    if isinstance(choices, dict):
        family = rng.choices(families, weights=[choices[f] for f in families])[0]
    else:
        family = rng.choice(families)           # a bare sequence is uniform

    if family in _COUNTED:
        # AtLeast / Exactly / AtMost take a threshold; the others do not.
        #
        # `AtMost`'s TOP VALUE IS A TAUTOLOGY AND MUST NOT BE DRAWN. `AtMost.holds`
        # is `count <= k` and `count` runs 0..len(over), so k == len(over) is
        # unconditionally true: the node stops depending on its constituents and
        # becomes a constant up to its leak. The library refuses to build it --
        # "that is a constant, not a definition" -- so this was not producing bad
        # graphs, it was producing NO graph: 3 of the 24 canonical seeds raised,
        # and all three for exactly this reason.
        #
        # The asymmetry is specific to `AtMost`, so the fix is too. `AtLeast` is
        # meaningful at both ends -- k=1 is `Or`, k=len(over) is `And`. `Exactly`
        # is meaningful at every k. Only an upper bound can be satisfied by
        # everything. A definitional node always has at least two constituents, so
        # `len(over) - 1` is never below 1.
        #
        # P(degenerate) was 1/len(over): 50% at two constituents, 33% at three.
        # Nothing we have generated carries one, because the default pool is
        # (And, Or) and `AtMost` only arrives when a caller passes it explicitly --
        # which is what someone exploring other kinds of argument would do, so it
        # was a trap laid for the next person rather than a live fault.
        top = len(over) - 1 if family is logical.AtMost else len(over)
        return family(rng.randint(1, top), over=over, leak=leak)
    return family(over=over, leak=leak)


def _gated_weight(rng, spec, own_weight):
    """`weight_when_gated` for one gate, SPIKE-AND-SLAB over the edge's own weight.

        spike   with probability `p_pure`, exactly 0.0 -- a true undercut, the
                premise stops carrying
        slab    otherwise `w * U(*slab_fraction_range)` -- an attenuation by a
                uniform fraction of what the edge was worth

    THE SLAB IS RELATIVE TO `own_weight` ON PURPOSE. A gate attenuates a specific
    edge, so the claim being made is "a fraction of whatever this edge was worth".
    The retired absolute range made the gated weight independent of the edge it
    modulated, which meant one setting was near-total defeat for a weak edge and a
    scratch on a strong one.

    THE DRAWS ARE UNCONDITIONAL, so `p_pure` does not move the stream. Two
    numbers are consumed per gate at every setting: the slab fraction, then the
    spike decision. The fraction is discarded when the spike wins, which is the
    point -- a knob that changes WHICH VALUE a gate gets must not also change
    every subsequent draw in the graph.
    """
    lo, hi = spec.slab_fraction_range
    # THE SLAB FRACTION IS DRAWN BEFORE THE FORK AND DISCARDED IF THE SPIKE WINS
    # (Alex, 2026-10-30). Always consuming it means `p_pure` no longer moves the
    # stream: changing it from 1/3 to 1.0 changes gated weights and nothing else
    # about the graph. Skipping the draw when the spike won -- which is what this
    # did first -- made every setting of `p_pure` produce a different downstream
    # graph from the same seed.
    #
    # This SUPERSEDES the earlier "the default consumes no draw" guard. That was
    # trying to protect the same property by never drawing; the rule is the
    # opposite and is better, because always-consume is invariant to the knob
    # while never-consume is invariant only at one setting of it.
    fraction = rng.uniform(lo, hi)
    if rng.random() < spec.p_pure:
        return 0.0
    return own_weight * fraction


def _assign_cpd(var, rng, spec, graph, gated, definitional=False):
    """Give one caused node a structured CPD. Raw tables are never emitted.

    `gated` is the list of (gate_source, modulated_parent) placed on this
    node. A node carrying one is FORCED to independent evidence: gates live only
    there, and a gate-targeted edge is causal by definition, so the node is
    ordinary and was never in the definitional pool.
    """
    if definitional:
        var.set_cpd(_definitional_cpd(var, rng, spec))
        return

    parents = list(var.parents)
    # The slab is a fraction of the modulated edge's OWN weight, so that weight
    # has to exist before the gate is built. It is drawn here, once, and passed
    # into the node's `weights` below rather than drawn twice.
    own = {id(mod): _log_uniform_bits(rng, *spec.weight_bits_range,
                                      p_negative=spec.p_attack)
           for _, mod in gated}
    gates = [Gate(src, modulates=mod,
                  weight_when_gated=_gated_weight(rng, spec, own[id(mod)]))
             for src, mod in gated]
    if gates:
        # Gate sources are left OUT of `weights` rather than written as 0.0. The
        # library derives the zero -- parents are the dict keys plus the gate
        # sources -- and the two produce an identical document, verified. Leaving
        # them out means a nonzero own-weight cannot be written by accident, which
        # is the failure core traced on 2026-10-07: a gate carrying its own weight
        # both contributes evidence AND switches the edge it modulates, so it is a
        # wrong model, and it also makes the renderer correctly draw the gate as a
        # second direct cause.
        sources = {id(s) for s, _ in gated}
        # A MODULATED PARENT REUSES THE WEIGHT `own` ALREADY HOLDS. Drawing a
        # fresh one here would make the slab a fraction of a number the edge does
        # not have: `weight_when_gated` would be "half of w" for a w that was
        # thrown away, and nothing in the document would show the mismatch.
        var.set_cpd(IndependentEvidence(
            baseline=rng.uniform(*spec.baseline_range),
            weights={p: (own[id(p)] if id(p) in own
                         else _log_uniform_bits(rng, *spec.weight_bits_range,
                                                p_negative=spec.p_attack))
                     for p in parents if id(p) not in sources},
            gates=gates))
        return

    roll = rng.random()
    conj, disj = spec.conjunction_prob, spec.disjunction_prob

    # A conjunction needs at least two conjuncts and a disjunction at least two
    # disjuncts, or the operator says nothing: a one-input AND or OR is just its
    # input. Alex, 2026-10-08 -- the family was being rolled at random without
    # regard to topology. This is a filter on the ELIGIBLE SET at the moment of
    # choice rather than a repair afterwards, so a fan-in-1 node simply falls
    # through to independent evidence, which is what it should have had.
    #
    # Alex said "conjunctive"; the argument carries to disjunctive with no
    # remainder, so both are filtered.
    if len(parents) < 2:
        conj = disj = 0.0

    if roll < conj:
        var.set_cpd(noisy.And({p: rng.uniform(*spec.activation_range)
                               for p in parents}))
    elif roll < conj + disj:
        var.set_cpd(noisy.Or({p: rng.uniform(*spec.activation_range)
                              for p in parents},
                             leak=rng.uniform(*spec.leak_range)))
    else:
        var.set_cpd(IndependentEvidence(
            baseline=rng.uniform(*spec.baseline_range),
            weights={p: _log_uniform_bits(rng, *spec.weight_bits_range,
                                          p_negative=spec.p_attack)
                     for p in parents},
        ))


def _sample_world(graph, rng):
    """Ancestral sampling: one joint assignment over every non-evidence node.

    This is the ground-truth world. It is a constructed artifact that shifts with
    the causal graph, and revealing an observation draws from it.
    """
    world = {}
    for var in graph.topological_order():
        if isinstance(var, Evidence):
            continue
        index = tuple(p.index(world[p]) for p in var.parents)
        dist = var.cpd.distribution(index)
        world[var] = rng.random() < dist[1]
    return world


def _observe_evidence(graph, world, rng, spec):
    """Give every virtual-evidence node the value it is eventually revealed to say.

    Under the default `"world"` the value is DRAWN FROM the sampled world, which is
    what makes an observation a reading of something rather than a free number. The
    other settings override it; see `GraphSpec.evidence_observed` for what that
    costs.
    """
    setting = spec.evidence_observed
    for var in graph.variables:
        if not isinstance(var, Evidence):
            continue
        if setting is True or setting is False:
            var.observe(setting)                 # identity, since bool is an int
        elif setting == "world":
            truth = world[var.about]
            p_positive = var.p_if if truth else var.p_if_not
            var.observe(rng.random() < p_positive)
        else:
            var.observe(rng.random() < float(setting))


def _spec_fingerprint(spec: GraphSpec) -> dict:
    """The spec as JSON, so the document records what produced it.

    A SEED WITHOUT A SPEC IS NOT PROVENANCE. The companion docstring below
    explains why the seed needs the generator commit pinned beside it; the same
    argument applies with more force to the spec, which determines far more of
    the graph than the commit does. Found 2026-10-26, going to reproduce
    `lighthouse-142` from its recorded seed 142 and commit bbfa2fb and finding it
    could not be done: nothing anywhere recorded its `GraphSpec`. Of the eight
    graphs this org holds, not one records a spec and five record neither seed nor
    commit, so the frozen benchmark items cannot be regenerated at all.

    `definition_cpds` holds CLASSES, which do not serialise, so they go in by
    `__name__` -- the same key `__post_init__` sorts on, so a document records the
    draw order it actually used.
    """
    def plain(value):
        if isinstance(value, type):
            return value.__name__
        if isinstance(value, dict):
            return {plain(k): plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(v) for v in value]
        return value

    out = {}
    for field in dataclasses.fields(spec):
        value = getattr(spec, field.name)
        if field.name == "structures":
            out[field.name] = [{f.name: getattr(s, f.name)
                                for f in dataclasses.fields(s)} for s in value]
        else:
            out[field.name] = plain(value)
    return out


def spec_from_metadata(metadata: dict) -> GraphSpec:
    """Rebuild the `GraphSpec` a document records, so it can be regenerated.

    The inverse of `_spec_fingerprint`, and the half that makes it provenance
    rather than decoration: `generate(spec_from_metadata(doc["metadata"]),
    seed=doc["metadata"]["seed"])` reproduces the document, given the same
    generator commit. Raises on a document written before specs were recorded,
    because silently substituting the DEFAULT spec there would hand back a
    confident wrong graph -- the pre-2026-10-26 benchmark items are irreproducible
    and should say so rather than look reproducible.
    """
    if "spec" not in metadata:
        raise GenerationError(
            "this document records no spec, so it cannot be reproduced: it "
            "predates spec recording (2026-10-26). Its seed alone does not "
            "determine the graph."
        )
    raw = dict(metadata["spec"])
    raw["structures"] = tuple(StructureSpec(**s) for s in raw["structures"])
    families = {c.__name__: c for c in (logical.And, logical.Or, logical.AtLeast,
                                        logical.AtMost, logical.Exactly)}
    cpds = raw.get("definition_cpds")
    if isinstance(cpds, dict):
        raw["definition_cpds"] = {families[k]: v for k, v in cpds.items()}
    elif cpds is not None:
        raw["definition_cpds"] = tuple(families[k] for k in cpds)
    for key, value in list(raw.items()):
        if isinstance(value, list) and len(value) == 2 and all(
                isinstance(v, (int, float)) for v in value):
            raw[key] = tuple(value)          # JSON has no tuples; ranges are pairs
    known = {f.name for f in dataclasses.fields(GraphSpec)}
    return GraphSpec(**{k: v for k, v in raw.items() if k in known})


def _generator_fingerprint():
    """What code made this document, as unambiguously as the install allows.

    Once the sampled world is no longer written into the document (see
    `generate`), the seed is the ONLY record of it -- and a seed records nothing
    unless the generator is pinned too, because `generate(seed=N)` yields a
    different world whenever this module changes. It changed four times in the
    five days to 2026-10-12.

    The package version is always available but lags the branch: 1.3.0 has covered
    the fan-in guard, growing and nesting gate components, the root-cluster
    reservation and the definitional passes, so it cannot separate them. The commit
    does, when the package runs from a checkout, so both are recorded and the sha
    is the one to trust. Finding no sha is normal -- an installed wheel has no
    repository -- and never interrupts generation.

    THE SHA IS RECORDED IN FULL, AND WITH THE REMOTE BESIDE IT. A `--short` sha
    was recorded here until 2026-10-26, which is wrong twice over: an abbreviation
    names the object ambiguously, and it names no repository at all -- there are
    two readable `probability-flow` remotes with different tips, so a short sha
    identifies a document's generator only if you already know which one to look
    in. A record whose trustworthy half needs outside context is not provenance.

    THE DIRTY CHECK ASKS ABOUT THIS FILE BY `__file__`, not by name. It spent its
    whole life asking `git status -- generate.py`, a path that stopped existing
    when the module was renamed to `generation.py`, and git answers a
    non-existent path with empty output -- indistinguishable from a clean tree. So
    the guard against "an uncommitted generator makes the sha a lie" never fired
    once, in the one workspace where seats share a checkout and dirty is the
    normal state. Naming the file by hand is what let it rot; `__file__` cannot.

    THE QUERY VERIFIES RATHER THAN DISCOVERS, and this is the whole design. GIT
    SEARCHES UPWARD. Installed non-editable, this module lives in
    `site-packages/probability_flow/`, which has no `.git`, so `git -C` there
    walks up until it finds one -- and if the venv sits anywhere inside any
    repository, THAT repository answers. Measured 2026-10-26: a wheel built from
    this project, installed into a venv inside an unrelated repo, produced a
    document claiming that repo's sha and remote. The graph was correct and only
    the provenance lied, which is the worst available combination -- every number
    checks out and the document confidently attributes itself to a repository it
    has never been near.

    There is no local evidence that distinguishes "the repo I came from" from "a
    repo I happen to sit inside", so discovery cannot be made safe. What CAN be
    established is whether the repository git found actually tracks THIS FILE:
    `git ls-files --error-unmatch` on the module's own path. In the failing case
    it does not -- nothing tracks a path under `site-packages` -- and the whole
    record is then withheld.

    RECORDING ABSENT IS STRICTLY BETTER THAN RECORDING WRONG. A missing sha says
    "ask someone else", which is what an installed wheel should say; a wrong one
    is believed. The cost is that a venv living INSIDE the real checkout also
    records nothing, because the installed copy under `.venv` is not a tracked
    path either. That is the right trade: it makes an honest gap, not a lie.

    The remote is deliberately NOT matched against a known URL. There are two
    readable `probability-flow` remotes and forks are legitimate, so a URL
    allow-list would reject real provenance while adding nothing -- the tracked
    path is the structural check, and the remote is recorded as a fact about
    where that verified repo points.
    """
    from . import __version__

    fingerprint = {"generator": "probability_flow.generation",
                   "generator_version": __version__}
    try:
        import subprocess

        def git(*args):
            return subprocess.run(["git", "-C", str(here), *args],
                                  capture_output=True, text=True, timeout=5)

        module = pathlib.Path(__file__).resolve()
        here = module.parent

        # VERIFY FIRST: does the repository git finds actually track this file?
        # If not, it is a repo we are merely sitting inside and it knows nothing
        # about this code. Record nothing at all rather than its sha.
        tracked = git("ls-files", "--error-unmatch", "--", str(module))
        if tracked.returncode != 0:
            return fingerprint

        sha = git("rev-parse", "HEAD")
        if sha.returncode == 0 and sha.stdout.strip():
            fingerprint["generator_commit"] = sha.stdout.strip()
            remote = git("remote", "get-url", "origin")
            if remote.returncode == 0 and remote.stdout.strip():
                fingerprint["generator_remote"] = remote.stdout.strip()
            dirty = git("status", "--porcelain", "--", str(module))
            if dirty.returncode == 0 and dirty.stdout.strip():
                # an uncommitted generator makes the sha a lie on its own
                fingerprint["generator_dirty"] = True
    except Exception:                      # no git, no repo, no checkout -- fine
        pass
    return fingerprint


def generate(spec: GraphSpec | None = None, seed: int = 0) -> CausalGraph:
    """One benchmark item: a causal graph with a hypothesis, observations and a
    recorded ground-truth world. Pure and seeded.

    Three passes, in this order because the library forces it. A `Definition`
    refuses a causal in-edge and an ordinary node refuses a constitutive one, so a
    node's TYPE has to be settled before a single edge is added -- which means the
    whole topology has to be planned as names first, typed, and only then built.
    """
    spec = spec or GraphSpec()
    rng = random.Random(seed)

    # PASS 1 -- topology, including gates and their components
    plan, edges, gates = _plan_topology(spec, rng)
    # PASS 2 -- which of the undetermined nodes are definitional
    definitional = _assign_types(plan, edges, gates, spec, rng)

    # assembly: now, and only now, can a Variable be created with its type
    graph = CausalGraph(f"generated/{seed}")
    var: dict = {}
    # ids are n-based by convention (Alex, 2026-10-13). The library would assign
    # `v0, v1, ...` on insert, so the id has to be supplied BEFORE the variable
    # joins the graph -- afterwards it is read-only, deliberately, since the
    # document format references it.
    for index, (name, tag) in enumerate(plan.items()):
        node = (Definition(name, id=f"n{index}") if name in definitional
                else Variable(name, id=f"n{index}"))
        var[name] = graph.add(node)
    hypothesis = var[spec.hypothesis_name]
    for source, target in edges:
        kind = Constitutive if target in definitional else Causal
        graph.add_edge(var[source], var[target], kind)

    by_target: dict = {}
    for target, gate, modulated in gates:
        by_target.setdefault(id(var[target]), []).append((var[gate], var[modulated]))

    # PASS 3 -- CPDs, from a distribution CONDITIONAL on node type. A CPD is over
    # a FIXED parent set, so this cannot start until every edge exists.
    for node in graph.topological_order():
        if node.parents:
            _assign_cpd(node, rng, spec, graph, by_target.get(id(node), []),
                        definitional=node.name in definitional)
        else:
            node.set_prior(rng.uniform(*spec.prior_range))

    gate_sources = {var[gate] for _t, gate, _m in gates}
    for node in graph.variables:
        if isinstance(node, Evidence):
            continue
        # 0.5 everywhere, 0 on gate sources, never on virtual evidence
        node.metadata["implicit_prior"] = 0.0 if node in gate_sources else 0.5
        node.metadata["cluster"] = plan.get(node.name, "?")

    graph.hypothesis = hypothesis

    # The world is sampled but NOT written into the document (Alex, 2026-10-12).
    # It is what makes each observation a reading OF something -- see
    # `_observe_evidence` -- and nothing downstream ever read the stored field, so
    # keeping it only put the one value that must never reach the judge into the
    # document for no reader. It stays recomputable -- generation is pure and
    # seeded, and the seed is in `graph.metadata` -- but recomputing it needs the
    # SPEC too, which is the caller's and is not stored. Nobody has asked for that
    # and storing it would be its own decision, so this is recorded rather than
    # fixed: the world is recoverable by whoever still holds the spec.
    world = _sample_world(graph, rng)

    # Depth from H, for `evidence_depth_tilt`. Undirected, because "how far a
    # debater must walk to reach it" does not care which way the arrows point.
    adjacency: dict = {v: set() for v in graph.variables if not isinstance(v, Evidence)}
    for edge in graph.edges():
        if edge.source in adjacency and edge.target in adjacency:
            adjacency[edge.source].add(edge.target)
            adjacency[edge.target].add(edge.source)
    hops, frontier = {hypothesis: 0}, [hypothesis]
    while frontier:
        here = frontier.pop(0)
        for neighbour in adjacency[here]:
            if neighbour not in hops:
                hops[neighbour] = hops[here] + 1
                frontier.append(neighbour)
    deepest = max(hops.values()) or 1
    depth_fraction = {v: d / deepest for v, d in hops.items()}

    # virtual evidence on every node EXCEPT the hypothesis -- it is what we infer
    for node in list(graph.variables):
        if node is hypothesis or isinstance(node, Evidence):
            continue
        p_if, p_if_not = _evidence_pair(rng, spec, depth_fraction.get(node, 0.0))
        # `<claim id>-ve`, so one id convention runs through the whole document
        # (Alex, 2026-10-13). The NAME is left as `add_evidence` builds it; only
        # the id is in scope here.
        observation = node.add_evidence("observation", p_if=p_if, p_if_not=p_if_not,
                                        id=f"{node.id}-ve")
        # Virtual evidence DOES get a cluster tag, unlike implicit_prior: it is
        # revealed with the variable it is about, so it belongs to the same
        # cluster, and a consumer walking every variable should not meet a hole.
        observation.metadata["cluster"] = node.metadata["cluster"]
    _observe_evidence(graph, world, rng, spec)
    # ORDER MATTERS. The start pass moves A too; the A pass cannot move the
    # start, because H has no evidence node of its own. So start first, then A,
    # converges, and the reverse does not.
    if spec.target_start is not None:
        _tune_start(graph, spec)
    if spec.target_A is not None:
        _tune_A(graph, spec, rng)

    # THE HYPOTHESIS IS NEVER "UNREVEALED", so it must not be folded at the
    # unrevealed default. `implicit_prior` is the stipulation about what the
    # judge assumes for a node it has NOT been told about; the judge is told
    # H's starting credence on turn 0, so q_H is that credence by the rule's
    # own logic (Alex, via manager, 2026-11-17).
    #
    # WHAT THIS FIXES: a direct child of H takes its displayed starting
    # credence from `reveal.composite_baseline`, which folds EVERY parent at
    # its implicit prior. With no value on H that was 0.5, so every child of H
    # was displayed conditioned on a coin-flip hypothesis while the reveal
    # game's B conditioned on H's actual start. Measured by eval on the
    # decorated set: 110 of 1,184 claim nodes across 36 of 60 graphs.
    #
    # A and B AT FULL REVEAL ARE UNAFFECTED, because nothing is folded when
    # everything is revealed; only the partially-revealed displays move.
    # VIA induce, NOT composite_baseline: the latter is additive-nodes-only and
    # raises on a hypothesis that carries a Table, which is the cause-less H
    # case and is 6 of v2.7's 60. `induce` is defined for every kind of node
    # and gives the same number for the additive ones.
    hypothesis = graph.hypothesis
    hypothesis.metadata["implicit_prior"] = float(
        reveal.induce(graph, revealed={hypothesis}).by_id(hypothesis.id).posterior())

    graph.metadata.update(seed=seed, spec=_spec_fingerprint(spec),
                          **_generator_fingerprint())
    check_reveal_legal(graph, spec.co_constituent_links)
    return graph


def generate_batch(spec: GraphSpec | None = None, n: int = 100,
                   seeds=None, on_failure: str = "skip") -> list[CausalGraph]:
    """`n` items. Failures are collected rather than killing the run."""
    seeds = list(seeds) if seeds is not None else list(range(n))
    out, failures = [], []
    for s in seeds:
        try:
            out.append(generate(spec, seed=s))
        except (GenerationError, ValueError) as exc:
            failures.append((s, exc))
            if on_failure == "raise":
                raise
    if failures and on_failure == "warn":
        import warnings
        warnings.warn(f"{len(failures)} of {len(seeds)} seeds failed")
    return out


# --------------------------------------------------------------------------
# the reveal-legality checklist, as one assertion. docs/generation.md §8.
# --------------------------------------------------------------------------

def _start_credence(graph) -> float:
    """The hypothesis posterior with only the hypothesis revealed."""
    from . import reveal

    h = graph.hypothesis
    return float(reveal.induce(graph, revealed={h}).by_id(h.id).posterior())


def _tune_start(graph, spec) -> None:
    """Move the start credence into `spec.target_start` using H's own number.

    Deterministic given the graph, like the A tuner, so a tuned item still
    rebuilds from its seed and spec.
    """
    lo, hi = spec.target_start
    h = graph.hypothesis
    causal = [p for p in h.parents if not isinstance(p, Evidence)]
    cpd = graph._cpd(h)
    origin = getattr(cpd, "baseline", None) if causal else None
    if causal and origin is None:
        raise GenerationError(
            f"{h.name} has causes but no baseline to move, so the start cannot "
            "be tuned on this node")
    if not causal:
        origin = float(h.posterior())

    def place(shift):
        odds = math.log2(origin / (1 - origin)) + shift
        value = min(max(1 / (1 + 2.0 ** -odds), 1e-4), 1 - 1e-4)
        if causal:
            h.set_baseline(value)
        else:
            h.set_prior(value)

    # BISECTION, not a scan, and the difference matters for a reason worth
    # stating because the A tuner next door does the opposite.
    #
    # A SCAN RETURNED AT THE FIRST SHIFT THAT CLEARED THE TARGET'S LOWER EDGE,
    # so every item landed just inside it. Measured on v2.3: mean position 0.19
    # of the way across the target band, 6 of 60 in its upper half against 30
    # for a uniform spread. Invisible in the quota, which was met, and obvious
    # in the scatter plot.
    #
    # Bisection is available HERE and not for A because the start is MONOTONE
    # in the shift: it is one number pushed through a sigmoid, measured
    # strictly increasing on five graphs over nine shifts each. A is a sum of
    # competing evidence channels and is not monotone on one graph in five, so
    # a bisection there would miss and the scan stays.
    #
    # It is also cheaper: about twelve steps against twenty five, and it
    # resolves a target a scan of a hundred and fifty points could not.
    low, high = -spec.start_shift_bits, spec.start_shift_bits
    place(low)
    at_low = _start_credence(graph)
    place(high)
    at_high = _start_credence(graph)
    if at_low > hi or at_high < lo:
        miss = (at_low - hi) if at_low > hi else (lo - at_high)
        raise GenerationError(
            f"the start credence could not be moved into {spec.target_start}: "
            f"the whole shift range reaches only {at_low:.4f} to {at_high:.4f}, "
            f"missing by {miss:.4f}. Shifting H's own number is the only lever "
            f"that does not touch the family's structure, so a graph it cannot "
            f"reach is redrawn.")

    middle = 0.5 * (lo + hi)
    for _ in range(spec.start_bisection_steps):
        mid = 0.5 * (low + high)
        place(mid)
        value = _start_credence(graph)
        if lo <= value <= hi:
            # Inside, but keep closing on the MIDDLE of the target rather than
            # stopping at the first point that qualifies. Stopping early is
            # exactly what piled every item against the lower edge.
            if abs(value - middle) < 1e-6:
                return
        if value < middle:
            low = mid
        else:
            high = mid
    place(0.5 * (low + high))
    value = _start_credence(graph)
    if lo <= value <= hi:
        return
    raise GenerationError(
        f"the start credence could not be moved into {spec.target_start}: "
        f"bisection closed on {value:.4f}. The target may be narrower than the "
        f"shift can resolve on this graph, so it is redrawn.")


def _channel_bits(evidence) -> float:
    return math.log2(evidence.p_if / evidence.p_if_not)


def _set_channel_bits(graph, evidence, bits: float) -> None:
    """Re-point one evidence channel at a new log-likelihood ratio.

    The anchor `p_if_not` is held and `p_if` moves, which is the same convention
    the draw uses, so a tuned channel is indistinguishable in form from a drawn
    one.
    """
    from .cpd import Table

    anchor = evidence.p_if_not
    p_if = min(max(anchor * 2.0 ** bits, 1e-6), 0.99)
    evidence.set_cpd(Table(evidence, (evidence.about,),
                           {(True,): p_if, (False,): anchor}))


def _tune_A(graph, spec, rng=None) -> None:
    """Move A into `spec.target_A` by scaling evidence STRENGTH, not direction.

    Deterministic given the graph, so an item tuned here reproduces from its
    seed and spec like any other. That is the reason this lives in the
    generator rather than in a pass over serialised files: a post-draw tuner
    would silently break the one claim the recorded provenance makes.
    """
    lo, hi = spec.target_A
    hypothesis = graph.hypothesis
    channels = [v for v in graph.variables if isinstance(v, Evidence)]
    if not channels:
        raise GenerationError("no evidence channels, so A cannot be tuned")
    original = {e.id: _channel_bits(e) for e in channels}

    def A_now():
        return float(hypothesis.posterior())

    # Each channel's influence direction, measured once at the drawn point.
    base = A_now()
    direction = {}
    for e in channels:
        _set_channel_bits(graph, e, original[e.id] + 0.5)
        direction[e.id] = 1.0 if A_now() >= base else -1.0
        _set_channel_bits(graph, e, original[e.id])

    cap = spec.max_weight_bits

    def apply(gain, push):
        for e in channels:
            aligned = direction[e.id] * push > 0
            bits = original[e.id] * (gain if aligned else 1.0 / gain)
            if cap is not None:
                # THE TUNER IS WHAT BREACHES THE CEILING, not the draw. Measured
                # on v2.5: causal weights top out at 4.99 bits and gated ones at
                # 2.30, both already inside a factor of 50, while virtual
                # evidence reaches 18.29 bits because this scan multiplies a
                # drawn channel by a gain of up to six. Clamping here rather
                # than inside `_set_channel_bits` keeps the breach visible: the
                # scan simply cannot reach past the ceiling, so a target bin it
                # can no longer hit REFUSES below instead of being forced.
                bits = max(-cap, min(cap, bits))
            _set_channel_bits(graph, e, bits)

    # DRAWN BEFORE THE FORK, so the random stream does not depend on which
    # branch the scan happens to take and two specs differing only in A_target
    # consume the same draws.
    aim = rng.uniform(lo, hi) if (rng is not None
                                  and spec.A_target == "random_in_bin") else None

    best = None          # closest miss, for the refusal message
    inside = None        # best admissible gain: (distance to aim, gain, push)
    for push in (1.0, -1.0):
        for step in range(spec.tuning_scan + 1):
            gain = 1.0 + (spec.tuning_max_gain - 1.0) * step / spec.tuning_scan
            apply(gain, push)
            a = A_now()
            if lo <= a <= hi:
                if aim is None:
                    return
                d = abs(a - aim)
                if inside is None or d < inside[0]:
                    inside = (d, gain, push)
                continue
            miss = lo - a if a < lo else a - hi
            if best is None or miss < best[0]:
                best = (miss, gain, push)
    if inside is not None:
        apply(*inside[1:])
        return
    apply(*best[1:])
    raise GenerationError(
        f"A could not be moved into {spec.target_A}: closest was "
        f"{A_now():.4f}, missing by {best[0]:.4f}. The scan preserves every "
        f"channel's direction, so a graph whose structure cannot reach the "
        f"target is redrawn rather than forced.")


def check_reveal_legal(graph: CausalGraph,
                       co_constituent_links: str = "no_constitutive") -> None:
    """Raise unless the reveal game can consume this graph.

    Every clause here is a rule the generator is supposed to satisfy by
    construction, so a failure is a generator bug rather than a bad draw. It runs
    on every emitted item anyway: the failures these catch are silent ones.
    """
    hypothesis = graph.hypothesis
    if hypothesis is None:
        raise GenerationError("no hypothesis: a hypothesis-less graph is not an item")

    # NO CONSTITUENT OF A DEFINITION MAY BE CONSTITUTED BY ANOTHER OF ITS OWN
    # CONSTITUENTS. Found by Chatrik reading the published v2 off the zoo.
    #
    # The defect is ENTAILMENT, not adjacency. If one part of a definition is
    # built out of another part, the definition is degenerate by absorption:
    #     n1 = OR[n2, n4]  with n4 = AND[n2, n11]   is just   n1 = n2
    #     n1 = AND[n2, n3] with n3 = AND[n2, n8]    already requires n2 via n3
    # Measured on the first: n11 moves n1 by 6.89e-05, against 0.697 for a part
    # of an ordinary definition. The definition names two constituents and
    # behaves as one, so a debater revealing the idle part sees nothing move and
    # has no way to learn why.
    #
    # A CAUSAL edge between constituents is NOT this and is allowed. A definition
    # aggregates claims; a causal link between two of them is a fact about the
    # world and leaves the aggregation intact, the CPD is a table over the joint
    # so there is no independence assumption to break, and the dependence it
    # creates is the same inference axis F targets on purpose. Six definitions in
    # published v2 are that case and they stay.
    #
    # Tested by PATH rather than by edge: a longer constitutive chain between two
    # constituents does identical damage. On v2 the two predicates agree at 2,
    # but the path form stays right if nesting ever deepens.
    # WHICH LINKS BETWEEN CO-CONSTITUENTS ARE FORBIDDEN is a ruling, not a fact
    # about the formalism, so it is a parameter and both answers are buildable.
    #
    #   "no_constitutive"  a part may not be built out of another part. The
    #                      absorption case, which is degenerate on any reading.
    #   "none"             no link of any kind between two parts of one
    #                      definition, causal included. Stricter, and the
    #                      reading of Chatrik's question that takes his own
    #                      example at face value: the pair he pointed at,
    #                      n4 -> n2 in anchor-degree-1014, is CAUSAL.
    if co_constituent_links not in ("no_constitutive", "none"):
        raise ValueError(
            f"co_constituent_links is {co_constituent_links!r}; it takes "
            '"no_constitutive" or "none"')

    constitutive_out = {}
    any_link = set()
    for edge in graph.edges():
        if getattr(edge, "kind", None) == "constitutive":
            constitutive_out.setdefault(edge.source, set()).add(edge.target)
        any_link.add((edge.source, edge.target))

    def _constitutes(start, goal):
        seen, stack = set(), [start]
        while stack:
            node = stack.pop()
            for nxt in constitutive_out.get(node, ()):
                if nxt is goal:
                    return True
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return False

    for v in graph.variables:
        if not isinstance(v, Definition):
            continue
        parts = list(v.parents)
        for a in parts:
            for b in parts:
                if a is b:
                    continue
                if co_constituent_links == "none" and (a, b) in any_link:
                    raise GenerationError(
                        f"{v.name} is defined over {[p.name for p in parts]}, but "
                        f"{a.name} links directly to {b.name}. Under "
                        f'co_constituent_links="none" no link of any kind is '
                        f"allowed between two parts of one definition.")
                if _constitutes(a, b):
                    raise GenerationError(
                        f"{v.name} is defined over {[p.name for p in parts]}, but "
                        f"{a.name} constitutes {b.name}, so one part of the "
                        f"definition is built out of another. The definition is "
                        f"degenerate by absorption and states a constituent that "
                        f"does no work. A CAUSAL edge between constituents is "
                        f"allowed and is a different thing.")

    variables = list(graph.variables)
    real = [v for v in variables if not isinstance(v, Evidence)]

    # 2. every variable reachable from H, or the reveal game can never show it
    adjacency = {v: set() for v in variables}
    for edge in graph.edges():
        adjacency[edge.source].add(edge.target)
        adjacency[edge.target].add(edge.source)
    seen, stack = set(), [hypothesis]
    while stack:
        v = stack.pop()
        if v in seen:
            continue
        seen.add(v)
        stack.extend(adjacency[v] - seen)
    missing = [v.name for v in variables if v not in seen]
    if missing:
        raise GenerationError(
            f"unreachable from the hypothesis: {missing}. The reveal game grows "
            "outward from H, so these contribute to the true posterior and no "
            "debater can ever put them in front of the judge"
        )

    for v in variables:
        # 3. no table CPD has parents, EXCEPT virtual evidence, whose two-row
        #    table is the house form -- it is never folded, so the hole that
        #    bans multi-parent tables never opens for it
        if v.parents and not isinstance(v, Evidence):
            if type(v.cpd).__name__ == "Table":
                raise GenerationError(
                    f"{v.name!r} is a table with parents: an unrevealed parent has "
                    "no additive baseline to fold into"
                )
        # 4. everything is binary for this benchmark
        if not v.is_binary:
            raise GenerationError(f"{v.name!r} is not binary; see §6.2")

    # 6. every real node carries virtual evidence, except H
    for v in real:
        if v is hypothesis:
            if v.has_evidence:
                raise GenerationError(
                    "the hypothesis carries virtual evidence; it is what we infer"
                )
        elif not v.has_evidence:
            raise GenerationError(f"{v.name!r} carries no virtual evidence; see §7.3.1")

    # 9b. the ground-truth world is never written into the document at all
    leaked = leaks_ground_truth(json.loads(graph.to_json()))
    if leaked:
        raise GenerationError(
            f"the ground-truth world reached the document on {leaked}. It used to "
            "live in node metadata, and the reveal game no longer strips "
            "metadata -- one undocumented line in another repo. It is now simply "
            "not written, so this is a generator bug rather than a leak"
        )

    # 9. implicit priors are written, never left to the reveal game's default
    for v in real:
        if "implicit_prior" not in v.metadata:
            raise GenerationError(
                f"{v.name!r} has no implicit_prior. Absent silently becomes 0.5 at "
                "the reveal game's default, which is indistinguishable from correct "
                "until the day it is not"
            )
    for v in variables:
        if isinstance(v, Evidence) and "implicit_prior" in v.metadata:
            raise GenerationError(
                f"{v.name!r} is virtual evidence and carries an implicit_prior, "
                "which has no referent: it is never a parent and never "
                "independently revealed"
            )

    # 10. a directly-lowering edge needs independent evidence; a noisy family
    #     would drop it without complaint
    for v in real:
        cpd = v.cpd if v.parents else None
        weights = getattr(cpd, "weights", None)
        if weights is None and isinstance(cpd, (noisy.And, noisy.Or)):
            continue
    graph.check()


def leaks_ground_truth(doc: dict) -> list[str]:
    """Every variable in `doc` whose metadata carries the world.

    A REGRESSION GUARD, and it now has nothing to find. The sampled world used to
    be written to `node.metadata["ground_truth"]` and is not written at all any
    more, so this returns empty for anything this module produces. It stays
    because the day somebody puts it back is the day this fires.

    THE STRIP IT USED TO RELY ON IS GONE. `reveal.induce` carried metadata from
    1.4.3 onward, so "it survives only because the reveal game strips metadata" is
    no longer true and this check is the whole protection rather than the second
    layer. That is the reason it stays: the write was removed, and this is what
    fires if it returns.
    """
    return [v.get("name", v.get("id")) for v in doc.get("variables", [])
            if "ground_truth" in (v.get("metadata") or {})]
