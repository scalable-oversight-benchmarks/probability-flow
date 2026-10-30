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
from probability_flow.generation import GraphSpec, StructureSpec, generate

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
    made = 0
    for seed in range(200):
        made += 1
        generate(spec, seed=seed)       # a tautology raises inside the library
    assert made == 200


def test_the_other_counted_operators_are_meaningful_at_both_ends():
    """The asymmetry is specific to AtMost, so the fix is too. AtLeast at k=1 is
    `Or` and at k=len(over) is `And`; Exactly is meaningful at every k. Narrowing
    those as well would have removed real operators for no reason."""
    for family in (logical.AtLeast, logical.Exactly):
        spec = GraphSpec(structures=(StructureSpec(2, 1, 14),),
                         definitional_prob=0.9, definition_cpds=(family,))
        for seed in range(80):
            generate(spec, seed=seed)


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


# -- the true undercut, which a continuous range cannot reach ----------------


def test_a_true_undercut_is_unreachable_without_the_knob():
    """`weight_when_gated` is drawn with `rng.uniform`, so P(exactly 0.0) is zero.
    The undercutter of the ASPIC tradition was unreachable at every setting ever
    shipped -- 0 of 691 generated gates, a number that sat in the record read as a
    property of the DRAW when it is a property of the draw's DOMAIN."""
    seen = 0
    total = 0
    for seed in range(40):
        graph = generate(GraphSpec(structures=(StructureSpec(2, 1, 14),),
                                   gate_prob=0.6), seed=seed)
        for v in graph.variables:
            if not v.parents:
                continue
            for gate in getattr(v.cpd, "gates", ()) or ():
                total += 1
                seen += abs(gate.weight_when_gated) < 1e-12
    assert total > 50, "no gates drawn; this proves nothing"
    assert seen == 0, f"{seen} of {total} -- a continuous range should never hit 0"


def test_p_hard_undercut_makes_it_reachable_and_proportionate():
    for probability, expected in ((1.0, 1.0), (0.5, 0.5)):
        zero = total = 0
        for seed in range(40):
            graph = generate(GraphSpec(structures=(StructureSpec(2, 1, 14),),
                                       gate_prob=0.6,
                                       p_hard_undercut=probability), seed=seed)
            for v in graph.variables:
                if not v.parents:
                    continue
                for gate in getattr(v.cpd, "gates", ()) or ():
                    total += 1
                    zero += abs(gate.weight_when_gated) < 1e-12
        assert total > 50
        assert abs(zero / total - expected) < 0.15, (probability, zero, total)


def test_the_default_consumes_no_random_draw():
    """THE LOAD-BEARING GUARD. Seeds are the index of 9,600 generated graphs and
    the provenance claim made about them, so a new knob must not move the RNG
    stream at its default. Compared against the pre-knob implementation --
    a bare uniform draw -- rather than against a remembered hash."""
    import probability_flow.generation as module
    from probability_flow import to_json

    spec = GraphSpec(structures=(StructureSpec(2, 1, 14),), gate_prob=0.6)
    with_guard = [to_json(generate(spec, seed=s)) for s in range(6)]

    original = module._gated_weight
    try:
        module._gated_weight = (
            lambda rng, spec: rng.uniform(*spec.gate_weight_bits_range))
        pre_knob = [to_json(generate(spec, seed=s)) for s in range(6)]
    finally:
        module._gated_weight = original

    assert with_guard == pre_knob, (
        "the p_hard_undercut guard consumed a draw at its default, so every "
        "document generated before it stopped reproducing from its seed"
    )


def test_p_hard_undercut_is_validated_like_any_probability():
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError, match="p_hard_undercut is a probability"):
            GraphSpec(structures=(StructureSpec(1, 1, 6),), p_hard_undercut=bad)
