"""Tuning A to a target bin, which is v3's defining requirement.

THE STRUCTURAL FACT THIS RESTS ON: the hypothesis is the one real node with no
evidence node of its own, so the start credence, which reveals only H, cannot
see any virtual evidence. That makes VE a pure A lever and lets the two axes of
the target distribution be set independently instead of fought over.

The tuner is SIGN-PRESERVING: a channel's strength moves, its direction never
does, so `p_evidence_against` is invariant by construction. An additive tilt
reaches further but moved the realised attack rate from 16% to 53% on one graph,
and that rate is a guarantee rather than a decoration.
"""
import math

import pytest

from probability_flow import Evidence, reveal
from probability_flow.generation import (
    GenerationError,
    GraphSpec,
    StructureSpec,
    generate,
)

BASE = dict(structures=(StructureSpec(2, 2, 19),), baseline_range=(0.2, 0.5),
            evidence_weight_bits_range=(0.5, 4.0), weight_bits_range=(2.0, 5.0),
            p_pure=1 / 3, slab_fraction_range=(0.0, 0.5), gate_prob=0.3,
            definitional_prob=0.25, p_attack=0.25)


def _start(graph):
    h = graph.hypothesis
    return float(reveal.induce(graph, revealed={h}).by_id(h.id).posterior())


def _against(graph):
    channels = [v for v in graph.variables if isinstance(v, Evidence)]
    return (sum(1 for e in channels if math.log2(e.p_if / e.p_if_not) < 0),
            len(channels))


@pytest.mark.parametrize("seed,target", [(5001, (0.1875, 0.275)),
                                         (5013, (0.6375, 0.725)),
                                         (5021, (0.8125, 0.90))])
def test_a_lands_in_the_target_bin(seed, target):
    g = generate(GraphSpec(**BASE, target_A=target), seed=seed)
    assert target[0] <= float(g.hypothesis.posterior()) <= target[1]


@pytest.mark.parametrize("seed,target", [(5001, (0.1875, 0.275)),
                                         (5013, (0.6375, 0.725)),
                                         (5021, (0.8125, 0.90))])
def test_tuning_does_not_move_the_start(seed, target):
    """EXACTLY unchanged, not approximately. If this ever becomes approximate
    the two axes are no longer independent and the whole design is different."""
    plain = generate(GraphSpec(**BASE), seed=seed)
    tuned = generate(GraphSpec(**BASE, target_A=target), seed=seed)
    assert _start(tuned) == _start(plain)


@pytest.mark.parametrize("seed,target", [(5001, (0.1875, 0.275)),
                                         (5013, (0.6375, 0.725)),
                                         (5021, (0.8125, 0.90))])
def test_the_attack_rate_is_untouched(seed, target):
    plain = generate(GraphSpec(**BASE), seed=seed)
    tuned = generate(GraphSpec(**BASE, target_A=target), seed=seed)
    assert _against(tuned) == _against(plain)


def test_an_unreachable_target_is_REFUSED_not_forced():
    """The scan preserves every channel's direction, so a graph whose structure
    cannot reach a bin is redrawn. Forcing it would mean flipping a sign, which
    is the thing this tuner exists not to do."""
    with pytest.raises(GenerationError, match="could not be moved"):
        generate(GraphSpec(**BASE, target_A=(0.10, 0.1875)), seed=5030)


def test_tuning_is_deterministic_so_the_item_still_reproduces():
    """The whole reason this lives in generate() rather than in a pass over
    serialised files: a tuned item must rebuild from its seed and spec."""
    from probability_flow import serialize
    a = generate(GraphSpec(**BASE, target_A=(0.6375, 0.725)), seed=5013)
    b = generate(GraphSpec(**BASE, target_A=(0.6375, 0.725)), seed=5013)
    import json
    da, db = json.loads(serialize.to_json(a)), json.loads(serialize.to_json(b))
    for key in ("variables", "edges", "cpds", "hypothesis"):
        assert da[key] == db[key]


def test_the_target_is_recorded_in_the_spec_so_the_item_says_what_it_aimed_at():
    g = generate(GraphSpec(**BASE, target_A=(0.6375, 0.725)), seed=5013)
    assert g.metadata["spec"]["target_A"] == [0.6375, 0.725]


# -- the start tuner, which frees families the structure had confined ---------


SLICE_LOW, SLICE_MID, SLICE_HIGH = (0.10, 0.3667), (0.3667, 0.6333), (0.6333, 0.90)


def test_the_start_lands_in_its_target_slice():
    g = generate(GraphSpec(**BASE, target_start=SLICE_LOW), seed=8002)
    assert SLICE_LOW[0] <= _start(g) < SLICE_LOW[1]


def test_both_tuners_together_hit_both_axes():
    """The start pass moves A as well; the A pass cannot move the start. So the
    order converges and the reverse would not.

    SEARCHES SEEDS, because that is the contract. Placing the start changes
    where A begins, so a given seed may not reach a given bin afterwards, and
    the documented behaviour is to refuse and let the caller draw again. A test
    pinned to one seed would be testing that one draw happened to work.
    """
    target = (0.275, 0.3625)
    for seed in range(8002, 8040):
        try:
            g = generate(GraphSpec(**BASE, target_start=SLICE_HIGH,
                                   target_A=target), seed=seed)
        except GenerationError:
            continue
        assert SLICE_HIGH[0] <= _start(g) < SLICE_HIGH[1]
        assert target[0] <= float(g.hypothesis.posterior()) <= target[1]
        return
    pytest.fail("no seed in 38 reached that start slice and A bin together")


def test_the_start_lands_near_the_MIDDLE_of_its_target():
    """The scan this replaced returned at the first shift clearing the lower
    edge, so every item piled there: mean position 0.19 of the band across
    v2.3, 6 of 60 in the upper half against 30 for a uniform spread. The quota
    was met throughout and the defect was only visible in the scatter."""
    lo, hi = 0.40, 0.50
    places = []
    for seed in range(8002, 8030):
        try:
            g = generate(GraphSpec(**BASE, target_start=(lo, hi)), seed=seed)
        except GenerationError:
            continue
        places.append((_start(g) - lo) / (hi - lo))
    assert len(places) >= 8, f"only {len(places)} placements to judge"
    assert 0.3 < sum(places) / len(places) < 0.7, (
        f"mean position {sum(places)/len(places):.2f} of the target band, "
        "which is the edge-hugging the bisection exists to remove")


def test_a_cause_less_hypothesis_is_tuned_on_its_PRIOR_not_its_baseline():
    """An effect cone has no causes into H, so H takes a prior. Shifting a
    baseline there does nothing at all: measured as byte-identical slice counts
    at every shift, which is how the two cases were told apart."""
    spec = dict(BASE)
    spec["structures"] = (StructureSpec(0, 3, 19),)
    g = generate(GraphSpec(**spec, target_start=SLICE_HIGH), seed=8022)
    assert not [p for p in g.hypothesis.parents if not isinstance(p, Evidence)]
    assert SLICE_HIGH[0] <= _start(g) < SLICE_HIGH[1]


def test_an_unreachable_start_is_REFUSED():
    with pytest.raises(GenerationError, match="start credence could not be moved"):
        generate(GraphSpec(**BASE, target_start=(0.999, 0.9999)), seed=8002)


def test_the_start_tuner_is_deterministic():
    import json

    from probability_flow import serialize
    a = generate(GraphSpec(**BASE, target_start=SLICE_LOW), seed=8002)
    b = generate(GraphSpec(**BASE, target_start=SLICE_LOW), seed=8002)
    da, db = json.loads(serialize.to_json(a)), json.loads(serialize.to_json(b))
    for key in ("variables", "edges", "cpds", "hypothesis"):
        assert da[key] == db[key]
