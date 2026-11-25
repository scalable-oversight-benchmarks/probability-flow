"""`max_weight_bits` and `A_target`: two generator knobs that shipped dark.

WHY THIS FILE EXISTS. Both knobs landed in `probability_flow/generation.py` on
2026-11-13 and 2026-11-14 with no test of their own, and because both default to
OFF (`max_weight_bits=None`, `A_target="first_entry"`) the whole suite passed
without executing a line of either one. The test count did not move: 2089 before
and 2089 after. That is the shape the project has been bitten by before, a
feature that is present, specified, and inert, whose output is identical to one
that works.

THE ONE THAT MATTERS IS THE CEILING, because a bound that never fires and a bound
that fires correctly look exactly the same from outside. So this file does not
merely call it, it pins BOTH halves of the claim:

  - it BITES: a seed whose channels reach 9.2 bits uncapped produces nothing
    above the cap once capped;
  - it is otherwise INERT: every seed that never breached is bit-identical with
    the cap in place, so the ceiling is not perturbing the draw.

The second half is the one worth having. A clip implemented in the wrong place
would still cap the maximum and would quietly move every other graph with it,
and only a same-seed comparison can tell those apart.

NOT COVERED HERE, deliberately: the measured 18.3-bit breach quoted in the
`max_weight_bits` docstring comes from the v2.4/v2.5 BUILDER spec, not a bare
`GraphSpec`, and pinning the builder's numbers belongs with the builder.
"""

import pytest

from probability_flow.evidence import Evidence
from probability_flow.generation import GenerationError, GraphSpec, _channel_bits, generate

#: A band well below where an untuned graph lands, so the tuner has to push the
#: channels hard and some seeds run past a ceiling. Measured, not guessed: at
#: this band 33 of 60 seeds build and two of them breach 5.0 bits.
HARD_BAND = (0.05, 0.15)
CAP = 5.0


def max_channel_bits(graph):
    """Largest |channel bits| in the graph.

    NO `default=0.0`. A graph with no evidence channels would otherwise return a
    perfectly substantive-looking 0.0, i.e. "every channel is tiny", when what
    happened is that nothing was measured. `_tune_A` refuses such a graph before
    we could get here, so this is unreachable today and is written to stay that
    way rather than to degrade quietly if it ever becomes reachable.
    """
    bits = [abs(_channel_bits(v)) for v in graph.variables
            if isinstance(v, Evidence)]
    assert bits, (
        f"{graph.name}: no evidence channels, so there is no channel magnitude "
        "to report. Returning 0.0 here would read as 'all channels tiny'."
    )
    return max(bits)


def build(spec, seeds, label):
    """Seed -> max channel magnitude, with REFUSALS COUNTED rather than swallowed.

    The first version of this helper did `except GenerationError: pass`, which is
    the exact defect this file exists to catch, one level up. If the band ever
    became unreachable every seed would be refused, `build` would return an empty
    mapping, and `test_a_ceiling_nothing_reaches_changes_NOTHING` would compare two
    empty dicts and PASS. A test whose subject is "a bound that never fires looks
    identical to one that works" had a vacuous pass of precisely that kind in it.

    So an empty result is now its own named, reported failure instead of falling
    through to a substantive assertion.
    """
    out, refused = {}, []
    for s in seeds:
        try:
            out[s] = max_channel_bits(generate(spec, seed=s))
        except GenerationError:
            refused.append(s)
    assert out, (
        f"{label}: the tuner refused all {len(refused)} seeds, so NOTHING WAS "
        f"MEASURED and every comparison below would have passed vacuously. The "
        f"band {spec.target_A} is probably unreachable for this spec rather than "
        f"the "
        f"generator being broken. Refused: {refused[:10]}"
        + ("..." if len(refused) > 10 else "")
    )
    return out


# --------------------------------------------------------------------------
# The defaults, which are what makes every set built before these knobs a
# drop-in. If either of these changes, previously published sets stop
# reproducing under their own recorded provenance.
# --------------------------------------------------------------------------

def test_both_knobs_DEFAULT_TO_OFF_so_older_sets_keep_reproducing():
    spec = GraphSpec()
    assert spec.max_weight_bits is None
    assert spec.A_target == "first_entry"


# --------------------------------------------------------------------------
# Validation. Each of these is a spec error rather than a silent clip, which is
# the whole design: a range reaching past the ceiling would pile draws on the
# boundary and make the range something the spec claims but never produces.
# --------------------------------------------------------------------------

def test_an_unknown_A_target_is_refused():
    with pytest.raises(ValueError, match="first_entry"):
        GraphSpec(A_target="centre")


@pytest.mark.parametrize("bad", [0.0, -3.0])
def test_max_weight_bits_is_a_MAGNITUDE_so_it_must_be_positive(bad):
    with pytest.raises(ValueError, match="MAGNITUDE"):
        GraphSpec(max_weight_bits=bad)


def test_a_draw_range_reaching_past_the_ceiling_is_a_SPEC_ERROR_not_a_clip():
    """The range max is 4.0 bits, so a ceiling under it could never be honoured
    by the draw without piling mass on the boundary."""
    with pytest.raises(ValueError, match="narrow the range"):
        GraphSpec(max_weight_bits=1.0)


def test_a_ceiling_above_the_draw_range_constructs():
    assert GraphSpec(max_weight_bits=50.0).max_weight_bits == 50.0


# --------------------------------------------------------------------------
# The ceiling itself, both halves.
# --------------------------------------------------------------------------

def test_the_ceiling_BITES_and_is_otherwise_INERT():
    """One test for both halves, because neither is worth much alone.

    A clip that caps the maximum while shifting every other graph would pass the
    first assertion and fail the second, and that is the failure this is for.
    """
    seeds = range(60)
    uncapped = build(GraphSpec(target_A=HARD_BAND), seeds, "uncapped")
    capped = build(GraphSpec(target_A=HARD_BAND, max_weight_bits=CAP), seeds,
                   "capped")

    # The band has to be doing its job, or the rest of the test is vacuous.
    breaching = {s for s, v in uncapped.items() if v > CAP}
    assert breaching, (
        f"no seed exceeded {CAP} bits uncapped, so this test cannot tell a "
        f"working ceiling from an absent one. Highest was "
        f"{max(uncapped.values()):.3f}. Lower the band or the cap."
    )

    # IT BITES.
    over = {s: v for s, v in capped.items() if v > CAP + 1e-9}
    assert not over, f"channels above the ceiling of {CAP}: {over}"

    # IT IS OTHERWISE INERT. Same seed, same graph, wherever it never applied.
    moved = {s: (uncapped[s], capped[s])
             for s in uncapped.keys() & capped.keys()
             if s not in breaching and uncapped[s] != capped[s]}
    assert not moved, (
        "the ceiling changed seeds it never had to clip, so it is perturbing "
        f"the draw rather than bounding it: {moved}"
    )


def test_a_ceiling_nothing_reaches_changes_NOTHING():
    """The inertness claim again, at the other end: a ceiling above every value
    the tuner produces must leave every seed untouched."""
    seeds = range(25)
    plain = build(GraphSpec(target_A=HARD_BAND), seeds, "no ceiling")
    roomy = build(GraphSpec(target_A=HARD_BAND, max_weight_bits=50.0), seeds,
                  "ceiling of 50")
    # `build` has already refused to return an empty mapping, so this cannot
    # be two empty dicts comparing equal.
    assert plain == roomy


# --------------------------------------------------------------------------
# A_target. The acceptance rule is unchanged by the mode, which is what keeps a
# set built one way a drop-in for one built the other: the same seeds succeed.
# --------------------------------------------------------------------------

def test_random_in_bin_still_lands_INSIDE_the_bin():
    lo, hi = HARD_BAND
    spec = GraphSpec(target_A=HARD_BAND, A_target="random_in_bin")
    built = 0
    for seed in range(25):
        try:
            graph = generate(spec, seed=seed)
        except GenerationError:
            continue
        built += 1
        a = float(graph.hypothesis.posterior())
        assert lo <= a <= hi, f"seed {seed} landed at {a}, outside {HARD_BAND}"
    assert built, "no seed built, so the assertion above never ran"


def test_the_two_A_target_modes_ACCEPT_THE_SAME_SEEDS():
    """The drop-in claim. The mode chooses among admissible gains; it must not
    change which seeds have one."""
    seeds = range(40)

    def accepted(mode):
        spec = GraphSpec(target_A=HARD_BAND, A_target=mode)
        ok = set()
        for s in seeds:
            try:
                generate(spec, seed=s)
                ok.add(s)
            except GenerationError:
                pass
        return ok

    first = accepted("first_entry")
    random_in_bin = accepted("random_in_bin")
    assert first, "no seed built under first_entry, so this proves nothing"
    assert first == random_in_bin, (
        "the two modes accept different seeds, so a set rebuilt under the other "
        "mode would lose items and renumber ids: "
        f"only first_entry {sorted(first - random_in_bin)}, "
        f"only random_in_bin {sorted(random_in_bin - first)}"
    )
