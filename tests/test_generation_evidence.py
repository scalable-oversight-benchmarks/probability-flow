"""The generator's evidence knobs have to produce the ranges they state.

Written 2026-10-26, after `evidence_weight_bits_range` turned out to be a range
the generator did not produce. `p_if = p_if_not * 2**bits` must stay a
probability, and the old code resolved that by capping the WEIGHT once the
anchor was already drawn -- so a stated range of 0.5 to 4.0 bits delivered a
realised distribution piled up at 1.5 to 2.0, with 30.3% of all draws sitting
exactly on the ceiling. It was not even-handed: a negative draw shrinks `p_if`
and so is always legal, meaning only SUPPORTING evidence was ever weakened. The
generator asked for symmetric strength and delivered support 16% weaker than
opposition, in every graph that had ever been generated, and no test here
noticed because this file did not exist.

These are distribution tests over a few hundred graphs, not unit tests. They are
the only kind that can catch this class of bug: every individual document the
old code produced was perfectly well-formed.
"""

import math
import statistics

import pytest

import probability_flow as pf
from probability_flow import logical
from probability_flow.generation import (
    GenerationError,
    GraphSpec,
    StructureSpec,
    generate,
)

SPEC = GraphSpec(structures=(StructureSpec(2, 1, 12), StructureSpec(1, 1, 8)))


def _evidence(spec=SPEC, seeds=range(250)):
    """(bits, p_if_not) for every virtual-evidence node over many graphs."""
    out = []
    for seed in seeds:
        try:
            graph = generate(spec, seed=seed)
        except RuntimeError:          # rejection sampling gave up; fine
            continue
        out += [(math.log2(v.p_if / v.p_if_not), v.p_if_not)
                for v in graph.variables if isinstance(v, pf.Evidence)]
    assert out, "no evidence generated, so this file proves nothing"
    return out


def test_no_evidence_sits_pinned_at_the_ceiling():
    """The clip's fingerprint, and the sharpest test in this file.

    Capping the weight at log2(0.99/p_if_not) puts `p_if` at EXACTLY 0.99 -- so
    the old behaviour is visible as a spike of evidence nodes all sharing one
    `p_if`, 30.3% of every draw. Nothing else in the generator can produce that.
    The distribution tests below are the ones that say the realised strengths
    are right; this one says the mechanism is gone.
    """
    pinned = [a * 2.0 ** b for b, a in _evidence()]
    at_ceiling = sum(1 for p in pinned if p > 0.9899)
    assert at_ceiling == 0, (
        f"{at_ceiling} of {len(pinned)} evidence nodes have p_if at 0.99; the "
        "weight is being capped to fit the anchor again"
    )


def test_realised_weights_span_the_stated_range():
    bits = [abs(b) for b, _ in _evidence()]
    lo, hi = SPEC.evidence_weight_bits_range
    assert min(bits) >= lo - 1e-9
    assert max(bits) <= hi + 1e-9
    # A weak guard on its own: the old clip still let the occasional draw reach
    # 4.00 bits, whenever its anchor happened to be low enough to carry it. It
    # is here to catch a range that is wrong outright, not the clip.
    assert max(bits) > hi - 0.05


def test_anchors_stay_inside_the_stated_range():
    anchors = [a for _, a in _evidence()]
    lo, hi = SPEC.evidence_baseline_range
    assert lo - 1e-9 <= min(anchors) and max(anchors) <= hi + 1e-9


def test_p_if_is_always_a_probability():
    for bits, anchor in _evidence():
        assert 0.0 < anchor * 2.0 ** bits < 1.0


def test_support_and_opposition_are_equally_strong():
    """The asymmetry test. p_evidence_against only says how OFTEN evidence
    opposes its parent, never how WEAKLY -- so the two must match in mean."""
    bits = [b for b, _ in _evidence()]
    pos = [b for b in bits if b > 0]
    neg = [-b for b in bits if b < 0]
    assert len(pos) > 200 and len(neg) > 200
    ratio = statistics.mean(pos) / statistics.mean(neg)
    assert 0.92 < ratio < 1.08, (
        f"supporting evidence averages {statistics.mean(pos):.2f} bits against "
        f"{statistics.mean(neg):.2f} opposing (ratio {ratio:.2f})"
    )


def test_strong_weights_are_not_rarer_than_weak_ones():
    """The weight is log-uniform, so each half of the log range gets about half
    the draws. The clip used to strip the top: 3.5-4.0 bits held 3.0% of
    supporting draws where it should hold about an eighth."""
    pos = sorted(b for b, _ in _evidence() if b > 0)
    lo, hi = SPEC.evidence_weight_bits_range
    top = sum(1 for b in pos if b > lo + 0.875 * (hi - lo)) / len(pos)
    assert top > 0.09, f"top eighth of the weight range holds only {top:.1%} of draws"


def test_a_spec_whose_ranges_cannot_both_hold_is_rejected():
    """An anchor of 0.02 carries at most log2(0.99/0.02) = 5.63 bits. Asking for
    8 used to silently give 5.63; it is a spec error now."""
    with pytest.raises(ValueError, match="can carry at most"):
        GraphSpec(structures=(StructureSpec(1, 1, 6),),
                  evidence_weight_bits_range=(0.5, 8.0))
    # and the message says how to fix it, in both directions
    with pytest.raises(ValueError, match="evidence_baseline_range"):
        GraphSpec(structures=(StructureSpec(1, 1, 6),),
                  evidence_weight_bits_range=(0.5, 8.0))


def test_a_loose_anchor_floor_buys_a_higher_weight_ceiling():
    """The feasibility condition is a real trade, not a hard wall at 5.63."""
    spec = GraphSpec(structures=(StructureSpec(1, 1, 8),),
                     evidence_baseline_range=(0.001, 0.05),
                     evidence_weight_bits_range=(0.5, 8.0))
    bits = [abs(b) for b, _ in _evidence(spec, range(80))]
    assert max(bits) > 7.5


def test_strength_and_false_positive_rate_move_together():
    """The fix makes the pair DEPENDENT, which is the substantive claim it
    rests on: strong evidence is evidence with a low false-positive rate."""
    pairs = sorted((b, a) for b, a in _evidence() if b > 0)
    half = len(pairs) // 2
    weak = statistics.mean(a for _, a in pairs[:half])
    strong = statistics.mean(a for _, a in pairs[half:])
    assert strong < weak * 0.75, (
        f"anchors average {weak:.3f} under weak evidence and {strong:.3f} under "
        "strong; they should fall as the weight rises"
    )


# -- provenance: a seed alone does not determine the graph --------------------


def test_the_document_records_the_spec_that_made_it():
    """Found by trying to reproduce `lighthouse-142` from its recorded seed and
    generator commit, and being unable to: nothing stored its GraphSpec."""
    import json

    from probability_flow import to_json

    spec = GraphSpec(structures=(StructureSpec(2, 1, 10),), anchor_rule="degree",
                     weight_bits_range=(1.0, 3.0))
    doc = json.loads(to_json(generate(spec, seed=5)))
    recorded = doc["metadata"]["spec"]
    assert recorded["anchor_rule"] == "degree"
    assert tuple(recorded["weight_bits_range"]) == (1.0, 3.0)
    assert recorded["structures"] == [{"n": 2, "m": 1, "size": 10}]
    assert recorded["definition_cpds"] == ["And", "Or"], "classes must go in by name"


def test_a_document_can_be_regenerated_from_its_own_metadata():
    """The round trip is the whole point; metadata nobody can invert is a note."""
    import json

    from probability_flow import to_json
    from probability_flow.generation import spec_from_metadata

    for seed, spec in ((5, GraphSpec(structures=(StructureSpec(2, 1, 10),),
                                     anchor_rule="degree")),
                       (11, GraphSpec(structures=(StructureSpec(1, 1, 8),
                                                  StructureSpec(2, 1, 9)),
                                      gate_prob=0.4, definitional_prob=0.5,
                                      evidence_depth_tilt=2.0)),
                       (23, GraphSpec(structures=(StructureSpec(1, 2, 12),),
                                      definition_cpds={logical.And: 0.7,
                                                       logical.Or: 0.3}))):
        first = to_json(generate(spec, seed=seed))
        again = to_json(generate(spec_from_metadata(json.loads(first)["metadata"]),
                                 seed=seed))
        assert first == again, f"seed {seed} did not reproduce from its own metadata"


def test_a_document_with_no_recorded_spec_refuses_to_guess():
    from probability_flow.generation import GenerationError, spec_from_metadata

    with pytest.raises(GenerationError, match="records no spec"):
        spec_from_metadata({"seed": 142, "generator_commit": "bbfa2fb"})


# -- counted operators must say something -------------------------------------


def test_at_most_is_never_drawn_as_a_tautology():
    """`AtMost.holds` is `count <= k` and count runs 0..len(over), so
    k == len(over) is unconditionally true: the node stops depending on its
    constituents. The library refuses to build it, so this was not producing bad
    graphs, it was producing NO graph -- 3 of 24 canonical seeds raised, all for
    this. P(degenerate) was 1/len(over): 50% at two constituents.
    """
    spec = GraphSpec(structures=(StructureSpec(2, 1, 14),),
                     definitional_prob=0.9,
                     definition_cpds=(logical.AtMost,))
    made = refused = 0
    for seed in range(200):
        try:
            generate(spec, seed=seed)   # a tautology raises inside the library
            made += 1
        except GenerationError as exc:
            # The constituent rule is a SEPARATE, legitimate refusal added later:
            # a definition built out of one of its own constituents. This test is
            # about tautologies, so that one is skipped and every other refusal
            # still fails the test, which is what it was always asserting.
            if "does no work" not in str(exc):
                raise
            refused += 1
    assert made + refused == 200
    # MEASURED, 2026-11-04: 131 of 200 build and 69 are refused by the
    # constituent rule, 34.5%. That is far above the 9.75% the same rule costs
    # at definitional_prob 0.75 with And/Or, because dense counted operators
    # nest definitions much more often. Benchmark 1 excludes counted operators,
    # so this configuration is not one we ship. The floor is set well under the
    # measured value so ordinary drift does not trip it, and a collapse does.
    assert made >= 100, (
        f"only {made} of 200 seeds built, so this no longer demonstrates that "
        "AtMost is buildable rather than merely unraised")


def test_the_other_counted_operators_are_meaningful_at_both_ends():
    """The asymmetry is specific to AtMost, so the fix is too. AtLeast at k=1 is
    `Or` and at k=len(over) is `And`; Exactly is meaningful at every k. Narrowing
    those as well would have removed real operators for no reason."""
    for family in (logical.AtLeast, logical.Exactly):
        spec = GraphSpec(structures=(StructureSpec(2, 1, 14),),
                         definitional_prob=0.9, definition_cpds=(family,))
        made = 0
        for seed in range(80):
            try:
                generate(spec, seed=seed)
                made += 1
            except GenerationError as exc:
                # As above: the constituent rule is a different refusal and not
                # what this test is about. Anything else still fails.
                if "does no work" not in str(exc):
                    raise
        # MEASURED, 2026-11-04: AtLeast builds 48 of 80, so the constituent rule
        # costs 40% here. Counted operators at definitional_prob 0.9 nest
        # definitions heavily and this is the densest configuration in the
        # suite; Benchmark 1 ships neither counted operators nor 0.9. Floor set
        # under the measurement so drift does not trip it and a collapse does.
        assert made >= 30, (
            f"{family.__name__}: only {made} of 80 seeds built, so this shows "
            "little about the operator being meaningful")


def test_the_default_pool_never_reaches_the_counted_branch():
    """Why nothing generated before the fix carries a degenerate AtMost: the
    default is (And, Or), neither of which takes a threshold."""
    assert GraphSpec(structures=(StructureSpec(1, 1, 6),)).definition_cpds == (
        logical.And, logical.Or)


def test_no_dead_knobs_on_the_spec():
    """`max_attempts` was declared and read NOWHERE -- a settable, documented
    field that did nothing, and the most plausible thing in the spec to reach for
    when graphs were being rejected. A control that cannot act is
    indistinguishable from one that acted and did not help.

    This checks every field is at least MENTIONED somewhere beyond its own
    declaration, which is a weak test on purpose: it cannot prove a knob works,
    only catch one that nothing refers to at all.
    """
    import dataclasses
    import pathlib

    import probability_flow.generation as module

    source = pathlib.Path(module.__file__).read_text()
    orphans = []
    for field in dataclasses.fields(GraphSpec):
        # the declaration line itself, plus any docstring/comment mentions
        uses = source.count(field.name)
        if uses < 2:
            orphans.append(field.name)
    assert not orphans, f"nothing reads these GraphSpec fields: {orphans}"


# -- the gated weight is spike-and-slab -------------------------------------


def _gates(spec, seeds=range(30)):
    out = []
    for seed in seeds:
        graph = generate(spec, seed=seed)
        for v in graph.variables:
            if not v.parents:
                continue
            for gate in getattr(v.cpd, "gates", ()) or ():
                own = v.cpd.weights.get(id(gate.modulates))
                if own is not None:
                    out.append((own, gate.weight_when_gated))
    return out


def test_the_default_makes_every_gate_a_true_undercut():
    """`p_pure` defaults to 1.0, so the spike takes everything. Before this the
    undercut was unreachable: `weight_when_gated` came from a continuous uniform
    and P(exactly 0.0) is zero, which is why 691 generated gates contained none."""
    pairs = _gates(GraphSpec(structures=(StructureSpec(2, 1, 14),), gate_prob=0.6))
    assert len(pairs) > 50, "no gates drawn; this proves nothing"
    assert all(abs(gated) < 1e-12 for _, gated in pairs)


def test_the_slab_is_a_fraction_of_THE_EDGES_OWN_WEIGHT():
    """The load-bearing property. An absolute range made the gated weight
    independent of the edge it modulated, so one setting was near-total defeat of
    a weak edge and a scratch on a strong one. It also has to be the SAME weight
    the document records: drawing a fresh one for the node's `weights` would make
    the slab a fraction of a number thrown away, with nothing in the document
    showing the mismatch."""
    pairs = _gates(GraphSpec(structures=(StructureSpec(2, 1, 14),), gate_prob=0.6,
                             p_pure=0.0, slab_fraction_range=(0.0, 0.5)))
    assert len(pairs) > 50
    for own, gated in pairs:
        ratio = gated / own
        assert -1e-9 <= ratio <= 0.5 + 1e-9, (own, gated, ratio)


def test_the_spike_fires_at_about_its_stated_rate():
    """Benchmark-1's override: a third pure, two thirds uniform below half."""
    pairs = _gates(GraphSpec(structures=(StructureSpec(2, 1, 14),), gate_prob=0.6,
                             p_pure=1 / 3, slab_fraction_range=(0.0, 0.5)))
    pure = sum(1 for _, gated in pairs if abs(gated) < 1e-12)
    assert len(pairs) > 50
    assert abs(pure / len(pairs) - 1 / 3) < 0.15, (pure, len(pairs))


def test_reversal_is_unreachable_by_default_and_switchable_without_code():
    """A same-sign slab cannot cross zero, so the 27.8% reversal rate measured
    under the retired absolute draw was a property of THAT draw. Whether the
    benchmark wants reversal is an open question, so it is a knob rather than a
    rebuild: widening the slab below zero brings it back."""
    same_sign = _gates(GraphSpec(structures=(StructureSpec(2, 1, 14),),
                                 gate_prob=0.6, p_pure=0.0,
                                 slab_fraction_range=(0.0, 1.0)))
    assert same_sign
    assert not [1 for own, gated in same_sign if own * gated < 0], "reversal leaked"

    widened = _gates(GraphSpec(structures=(StructureSpec(2, 1, 14),),
                               gate_prob=0.6, p_pure=0.0,
                               slab_fraction_range=(-0.5, 1.0)))
    assert [1 for own, gated in widened if own * gated < 0], \
        "widening the slab below zero must make reversal reachable"


def test_the_retired_knobs_raise_rather_than_being_ignored():
    """Silently accepting a retired knob is worse than refusing it: the caller
    would believe a setting was in force."""
    for dead in ("p_hard_undercut", "gate_weight_bits_range"):
        with pytest.raises(TypeError):
            GraphSpec(structures=(StructureSpec(1, 1, 6),), **{dead: 0.5})


def test_the_spike_and_slab_knobs_are_validated():
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError, match="p_pure is a probability"):
            GraphSpec(structures=(StructureSpec(1, 1, 6),), p_pure=bad)
    with pytest.raises(ValueError, match="slab_fraction_range"):
        GraphSpec(structures=(StructureSpec(1, 1, 6),),
                  slab_fraction_range=(1.0, 0.0))


def test_p_pure_moves_the_gated_weights_AND_NOTHING_ELSE():
    """THE STREAM-ALIGNMENT INVARIANT (Alex, 2026-10-30).

    The slab fraction is drawn BEFORE the spike decision and discarded if the
    spike wins, so two numbers are consumed per gate at every `p_pure`. A knob
    that chooses WHICH VALUE a gate gets must not also change every subsequent
    draw in the graph.

    This supersedes the earlier "the default consumes no draw" guard, which was
    protecting the same property the wrong way round: never-consume is invariant
    at one setting of the knob, always-consume is invariant across all of them.

    `metadata` is excluded because the recorded spec legitimately differs -- it
    records `p_pure`. A first version of this check compared it and reported the
    invariant broken.
    """
    import json

    from probability_flow import to_json

    def redacted(graph):
        doc = json.loads(to_json(graph))
        doc.pop("metadata")
        for entry in doc["cpds"]:
            for gate in ((entry.get("cpd") or {}).get("gates") or []):
                gate["weight_when_gated"] = "REDACTED"
        return doc

    shared = dict(structures=(StructureSpec(2, 2, 16),), gate_prob=0.7)
    for seed in range(6):
        spike = generate(GraphSpec(**shared, p_pure=1.0), seed=seed)
        slab = generate(GraphSpec(**shared, p_pure=0.0), seed=seed)
        assert redacted(spike) == redacted(slab), (
            f"seed {seed}: p_pure changed something other than a gated weight, so "
            "it is moving the random stream"
        )
        # ...and it must actually change the gated weights, or this proves nothing
        assert to_json(spike) != to_json(slab)


def test_the_hypothesis_is_never_a_constituent_of_a_definition():
    """Banned for benchmark 1 at the downstream consumer's request.

    The shape is structurally legitimate: a Definition over {H, X} downstream of H
    is a compound claim. It is a known weakness of the natural-language wrapper,
    which writes such a node as something OBSERVED and so miscasts it, since a
    trace cannot be constituted by the hypothesis it is evidence for. So the ban is
    by request rather than on the merits.

    It was happening by construction -- about one definitional node in six -- so
    this is a real constraint and not a formality. Tested across the spec space
    rather than one spec, because the exclusion lives in type assignment and every
    knob that changes which nodes are candidates could reach it.
    """
    import itertools

    grid = itertools.product(
        ((StructureSpec(2, 1, 14),), (StructureSpec(2, 2, 18),),
         (StructureSpec(3, 0, 12),), (StructureSpec(0, 3, 12),),
         (StructureSpec(2, 0, 8), StructureSpec(0, 2, 8))),
        ("uniform", "recent", "degree"), (0.25, 0.75), (0.0, 0.5))
    definitional = violations = graphs = 0
    for structures, anchor, definitional_prob, gate_prob in grid:
        for seed in range(4):
            try:
                graph = generate(GraphSpec(
                    structures=structures, anchor_rule=anchor,
                    definitional_prob=definitional_prob, gate_prob=gate_prob,
                    share_prob=0.3), seed=seed)
            except Exception:
                continue
            graphs += 1
            hypothesis = graph.hypothesis
            for v in graph.variables:
                if not isinstance(v, pf.Definition):
                    continue
                definitional += 1
                if any(p is hypothesis for p in v.parents):
                    violations += 1
    assert graphs > 100, graphs
    assert definitional > 50, f"only {definitional} definitional nodes; proves little"
    assert violations == 0, f"{violations} definitions have H as a constituent"


def test_the_ban_actually_excludes_something():
    """A ban that removes nothing is decoration, and the test above would pass
    either way. Counts the nodes that WOULD have been eligible: at least two
    causal parents, one of which is the hypothesis."""
    excluded = graphs = 0
    for anchor in ("uniform", "recent", "degree"):
        for seed in range(8):
            try:
                graph = generate(GraphSpec(structures=(StructureSpec(2, 2, 18),),
                                           anchor_rule=anchor, share_prob=0.3,
                                           definitional_prob=0.5), seed=seed)
            except GenerationError:
                # A seed can now be REFUSED: the generator rejects a definition
                # built out of one of its own constituents. A loop over seeds
                # has to tolerate that, and the floor assertions below are what
                # stop the skip from making this a measurement of nothing.
                continue
            graphs += 1
            hypothesis = graph.hypothesis
            for v in graph.variables:
                if isinstance(v, pf.Evidence) or v is hypothesis:
                    continue
                causal = [p for p in v.parents if not isinstance(p, pf.Evidence)]
                if len(causal) >= 2 and any(p is hypothesis for p in causal):
                    excluded += 1
    assert graphs >= 16, (
        f"only {graphs} of 24 seeds produced a graph, so this is no longer a "
        "population and the count below means little"
    )
    assert excluded > 0, (
        f"over {graphs} graphs the ban excluded nothing, so the test above cannot "
        "distinguish a working ban from an absent one"
    )
