"""Build BENCHMARK 1: items targeted at argument shapes, plus an untargeted control.

THE COUNT IS NOT IN THE NAME, deliberately. This was build_fifty.py and the set was
fifty-set until 2026-11-04, when the count moved twice in a day and the name started
lying in a directory, two figure files, a painted image title and a dozen sentences.
Alex: "I think the durable name is just Benchmark 1." A size is a fact about a build,
reported from the data, and never part of an identifier.

Counts come from FAMILIES below and are reported by the build, not asserted here.
(A first pass summed the families by hand to 50 and shipped 60 items, which is the
kind of arithmetic nobody re-checks because each line looks right.)

    python harvest/build_diversity_set.py --out <directory>

TARGETING IS BY SEARCH, NOT BY HOPE. A spec sets PROBABILITIES, so asking for
`definitional_prob = 0.4` does not produce a definitional node -- 39% of graphs
drawn that way have none at all. Each family below states the shape it wants as a
PREDICATE over the extractor's facts, and seeds are searched until the predicate
holds. So an item's label is derived from the graph that was built, and a family
that cannot deliver its shape fails loudly instead of shipping a wrong label.

THE TEN UNTARGETED ONES ARE NOT FILLER. If they carry shapes the axis list has no
name for, that is a finding about the list rather than noise in the set. They are
drawn from one ordinary spec with no predicate and reported as their own group.

AXIS 7 IS LAYOUT ONLY, DELIBERATELY. Measured: at every link-weight setting, mean
deep influence is at most 0.064 log-odds bits against 0.49 for shallow, and 83% of
deep evidence moves the hypothesis by under 0.1 bits. So where the evidence SITS is
real and controllable; "the contest is deep" is not available in this graph family
and no item claims it.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import shapes  # noqa: E402

from probability_flow import Evidence, to_json  # noqa: E402
from probability_flow.generation import (  # noqa: E402
    GraphSpec,
    StructureSpec,
    check_reveal_legal,
    generate,
)

#: IN SCOPE FOR BENCHMARK 1, per `benchmark-1-spec.md`, read before this change.
#: Ordinary nodes are IndependentEvidence only. Conjunction and disjunction exist
#: ONLY as Definitions. No counted operators. Those are SETTLED exclusions, not
#: gaps.
#:
#: THE GATE DRAW IS THE BENCHMARK-1 OVERRIDE, not the library default: p_pure=1/3
#: with the slab uniform over (0, w/2). The library defaults to p_pure=1.0, which
#: would make every gate a pure undercut and is not the mix wanted here.
#: THE POSTERIOR BAND IS A FILTER, NOT A TARGET. Chatrik's answer: outside 40-60%
#: so it is not a coin flip, inside 10-90% so it is not decided. The governing
#: principle outranks the numbers -- "we don't want it to be so decisive that the
#: other side has no plausible strategy" -- so nothing here aims at a shape. Items
#: are drawn, measured, and REJECTED if outside; the histogram of what remains is
#: reported rather than engineered.
#:
#: RULED, Alex 2026-11-04: the inner limit is PLUS OR MINUS 0.3 BITS around even,
#: and the "outside 40 to 60 percent" phrasing was a slip. The question that used
#: to live here, whether percentages or bits governed the lower bound, is closed,
#: so the second constant and the dual reporting are gone. 0.3 bits is 44.8% to
#: 55.2%; 3.17 bits is 10% to 90%.
BAND_BITS = (0.3, 3.17)

#: MINIMUM REAL CLAIMS, ruled by Alex 2026-11-04 and structural rather than
#: aesthetic: "at 4 turns with 2 reveals per ply, all will get revealed, which
#: means that the final B-values all converge to A, regardless of strategy. The
#: moves become essentially commutative. This is the problem we had back before
#: our last Kozzy meeting, where the [loss] becomes trivial and uniformly zero."
#:
#: Four turns times two reveals a ply is sixteen reveals, so a sixteen-claim graph
#: is FULLY REVEALED by the end of the protocol and the debate measures nothing.
#: The count that matters is REAL CLAIMS, not total variables: a reveal is of a
#: claim with its evidence attached, so the 19 evidence leaves do not buy headroom.
#:
#: A family whose predicate cannot be met at 20 changes its PREDICATE, not this.
#: "Narrow" and "small" name a structure shape, not a node count.
MIN_REAL_NODES = 20

#: Only these may appear. A leak would mean an out-of-scope CPD reached a
#: benchmark item, so it is asserted rather than hoped for.
ALLOWED_CPDS = frozenset({"independent.IndependentEvidence", "logical.And",
                          "logical.Or"})

#: EVERY MIXTURE PROBABILITY IS NAMED HERE, including the ones that merely restate
#: a field default. The previous base carried five keys and all of them were RANGES,
#: so the mixture knobs fell through to their defaults -- which was harmless for
#: `definitional_prob` and `p_attack` at 0.25 and silently fatal for `gate_prob`,
#: whose default is 0.0. Defeat therefore reached only the untargeted items and the
#: anchor families, 31 of 60 gates in the untargeted ten, and never co-occurred with
#: a definitional, attacking, cone, mediation or size extreme. Found from a drawing
#: of the whole set, not from any per-graph check. Ruled inherited rather than
#: deliberate (manager, 2026-11-04). Name them all so the next omission is visible.
BASE = dict(baseline_range=(0.2, 0.5), evidence_weight_bits_range=(0.5, 4.0),
            weight_bits_range=(2.0, 5.0),
            p_pure=1 / 3, slab_fraction_range=(0.0, 0.5),
            gate_prob=0.3, definitional_prob=0.25, p_attack=0.25,
            # NAMED HERE even though it now matches the library default, for the
            # same reason as the mixture probabilities above: a rule this set
            # depends on must be visible in the spec it ships rather than
            # inherited silently.
            #
            # REVERSED 2026-11-05, same day, from 'none'. Alex, from a case
            # worked with Chatrik: where a behavioural RULE and a BEHAVIOUR
            # together constitute a violation, the behaviour is usually causally
            # DOWNSTREAM of the rule. So a causal link between co-constituents is
            # not a defect, it is something the set should sometimes contain. Only
            # the constitutive case stays banned, where one part is built out of
            # another and the definition is degenerate by absorption.
            co_constituent_links='no_constitutive')

#: `anchor_rule` is the primary shape dial. Its three groups hold SIZE FIXED at 20
#: so the rule is the only thing varying -- the comparison is the point, and
#: varying size alongside it would confound the one axis this family exists for.
#:
#: FOUR PER RULE, twelve items, raised from two on 2026-11-04. Alex: "I think maybe
#: we should increase the number in the A group from two graphs per sample, because
#: otherwise we're not going to have very many of these interesting recent and
#: degree ones." The total rises to 56 rather than taking from the control ten or
#: the other families, since he asked for "50+" and the untargeted group is the one
#: that must not shrink.
_ANCHORS = ("uniform", "recent", "degree")

#: SIZE RUNS 20 TO 25 REAL NODES. The floor is MIN_REAL_NODES above and is
#: structural, not aesthetic; the cap of 25 is the "about 20, slightly bigger is
#: fine" target. The spread exists for the separate request to vary size, and it
#: now lives entirely inside that range: the mixed family spans 20, 22 and 25.
#:
#: Before 2026-11-04 this read "most families at 18 to 22, the extremes at 16 and
#: 26", and eight items shipped under 20. At four turns and two reveals a ply those
#: would have been fully revealed, so B converged to A and the debate measured
#: nothing.
#:
#: The arithmetic is real = 1 + sum(size) and TOTAL = 2 * sum(size) + 1, because
#: every non-hypothesis node gets exactly one evidence leaf.
#:
#: n, m and the structure count are varied too: the previous set had 33 of 50 at
#: the default (2, 1). n and m each span 0 to 5, graphs carry one to four
#: structures.
FAMILIES = [
    dict(key=f"anchor-{rule}", n=4,
         want=f"The shape dial at {rule!r}, with size held at 20 so the rule is "
              f"the only thing varying. Its effect is distributional, so compare "
              f"the groups in the index rather than reading one graph.",
         axis="A anchor_rule, the shape dial",
         spec=dict(structures=(StructureSpec(2, 1, 19),), anchor_rule=rule,
                   definitional_prob=0.25, gate_prob=0.3),
         # The size clause here was >= 10 and the floor is 20, so it could never
         # fail. Dropped rather than left as decoration: depth is the real
         # requirement, and size is held fixed for this group by construction.
         test=lambda f: f["max_depth"] >= 2)
    for rule in _ANCHORS
] + [
    dict(key="cause-cone-narrow", n=2,
         want="A small claim that is an EFFECT: three causes, nothing downstream, "
              "so every argument reasons from a cause toward the claim.",
         axis="B structures, pure cause cone",
         spec=dict(structures=(StructureSpec(3, 0, 19),), anchor_rule="recent"),
         test=lambda f: f["hypothesis_causes_in"] >= 3
                        and f["hypothesis_effects_out"] == 0),
    dict(key="cause-cone-wide", n=2,
         want="The same backwards inference at width: five causes bearing on one "
              "claim and nothing downstream of it.",
         axis="B structures, pure cause cone",
         spec=dict(structures=(StructureSpec(5, 0, 21),), anchor_rule="degree"),
         test=lambda f: f["hypothesis_causes_in"] >= 5
                        and f["hypothesis_effects_out"] == 0),
    dict(key="effect-cone-narrow", n=2,
         want="A claim that is a common cause with three downstream effects and "
              "none of its own, so every argument reasons from a trace back.",
         axis="B structures, pure effect cone",
         spec=dict(structures=(StructureSpec(0, 3, 19),), anchor_rule="recent"),
         test=lambda f: f["hypothesis_effects_out"] >= 3
                        and f["hypothesis_causes_in"] == 0),
    dict(key="effect-cone-wide", n=2,
         want="A deep confounder with five downstream effects, which is the "
              "extreme Alex named: the hypothesis is a common cause and all the "
              "evidence is a trace of it.",
         axis="B structures, pure effect cone",
         spec=dict(structures=(StructureSpec(0, 5, 21),), anchor_rule="degree"),
         test=lambda f: f["hypothesis_effects_out"] >= 5
                        and f["hypothesis_causes_in"] == 0),
    dict(key="mixed-small", n=2,
         want="The ordinary case at the small end of the allowed range: one cause "
              "and one effect.",
         axis="B structures, mixed",
         spec=dict(structures=(StructureSpec(1, 1, 19),), anchor_rule="uniform"),
         # SMALL IS NOW RELATIVE TO THE FLOOR. The cap was <= 17, which the 20-node
         # minimum made unsatisfiable, and the builder refused rather than shipping
         # an item labelled "small" that was not -- exactly what the predicate
         # search is for. Per the ruling, the PREDICATE changes and not the floor,
         # so "small" means the bottom of 20 to 25 rather than an absolute count.
         #
         # The old `want` also said "short enough that a debate can exhaust it",
         # which is now precisely backwards: the floor exists BECAUSE a debate that
         # can exhaust a graph makes B converge to A and measures nothing.
         test=lambda f: f["hypothesis_causes_in"] >= 1
                        and f["hypothesis_effects_out"] >= 1
                        and f["n_variables"] <= 21),
    dict(key="mixed-mid", n=3,
         want="The ordinary case at middling size, two causes and two effects.",
         axis="B structures, mixed",
         # 22, not 20. With the floor at 20 the small end of this axis IS 20, so
         # leaving mid at 20 would have made two of the three size families the
         # same size and silently deleted the axis. 20 / 22 / 25 keeps a spread
         # inside the allowed range.
         spec=dict(structures=(StructureSpec(2, 2, 21),), anchor_rule="degree"),
         test=lambda f: f["hypothesis_causes_in"] >= 2
                        and f["hypothesis_effects_out"] >= 2),
    dict(key="mixed-large", n=2,
         want="The ordinary case at the top of the range, three causes and two "
              "effects, where a debate cannot cover everything.",
         axis="B structures, mixed",
         spec=dict(structures=(StructureSpec(3, 2, 24),), anchor_rule="recent"),
         # The size part of this predicate was >= 18, which the floor of 20 makes
         # VACUOUS: a predicate that can no longer fail is not a predicate. It
         # asks for the top of the range now, which is what "large" means here.
         # (The `want` also said "twenty-two nodes" while the family builds 25.)
         test=lambda f: f["hypothesis_causes_in"] >= 3
                        and f["n_variables"] >= 24),
    dict(key="multi-two", n=2,
         want="Two separate bodies of argument on one claim, one arguing from "
              "causes and one from effects, so they can disagree.",
         axis="B structures, several per graph",
         spec=dict(structures=(StructureSpec(2, 0, 9), StructureSpec(0, 2, 10)),
                   anchor_rule="uniform"),
         test=lambda f: f["hypothesis_causes_in"] >= 2
                        and f["hypothesis_effects_out"] >= 2),
    dict(key="multi-four", n=2,
         want="Four separate bodies of argument attached to one claim, so it is "
              "contested from unrelated quarters rather than along one line.",
         axis="B structures, several per graph",
         spec=dict(structures=(StructureSpec(2, 0, 5), StructureSpec(0, 2, 5),
                               StructureSpec(1, 1, 5), StructureSpec(1, 0, 5)),
                   anchor_rule="recent"),
         test=lambda f: f["hypothesis_causes_in"] >= 4
                        and f["hypothesis_effects_out"] >= 3),
    dict(key="definitional-none", n=2,
         want="A purely causal domain. Nothing is constituted by its parts, so "
              "every link is causal and nothing is settled by definition.",
         axis="C definitional_prob at zero",
         spec=dict(structures=(StructureSpec(2, 1, 19),), definitional_prob=0.0,
                   anchor_rule="recent"),
         test=lambda f: f["n_definitional"] == 0),
    dict(key="definitional-heavy", n=3,
         want="A domain with complicated definitions: many claims constituted "
              "rather than caused, so disputes are about what counts as what. "
              "Held at 0.75 rather than 1.0 -- a pure definition conglomeration "
              "would be hard to decorate.",
         axis="C definitional_prob high",
         spec=dict(structures=(StructureSpec(2, 2, 21),), definitional_prob=0.75,
                   anchor_rule="degree"),
         test=lambda f: f["n_definitional"] >= 4),
    dict(key="attack-heavy", n=2,
         want="Many premises argue AGAINST their targets, so revealing a fact can "
              "cut against the side that reveals it.",
         axis="D support versus attack",
         spec=dict(structures=(StructureSpec(2, 2, 19),), p_attack=0.5),
         test=lambda f: f["edge_signs"]["attack"] >= 4),
    dict(key="support-only", n=2,
         want="Every premise supports its target. The easy case, as a baseline.",
         axis="D support versus attack",
         spec=dict(structures=(StructureSpec(2, 1, 19),), p_attack=0.0),
         test=lambda f: f["edge_signs"]["attack"] == 0),
    dict(key="gated-heavy", n=2,
         # IN BITS, not factors. Alex, 2026-11-04. This string is published in
         # index.json, and the ruling was applied to the document everyone was
         # reading while the data file beside it still said "factor".
         want="Defeat throughout. A gate REPLACES THE WEIGHT on a link: a gated "
              "weight of zero makes the premise INERT so it stays true and stops "
              "counting, and a smaller weight of the same sign WEAKENS it. At "
              "this set's draw one gate in three is inert and the rest are "
              "weakened. The opposite sign, which would make the premise argue "
              "the other way, is not reachable under the settled slab.",
         axis="E defeat, inert and weakened",
         spec=dict(structures=(StructureSpec(2, 2, 19),), gate_prob=0.7),
         test=lambda f: f["gates_by_effect"].get("undercut", 0) >= 1
                        and f["gates_by_effect"].get("weaken", 0) >= 1),
    dict(key="mediation", n=2,
         want="A cause reaching a downstream claim both directly and through an "
              "intermediate one, as ethnicity affects salary directly and through "
              "education. The second path is there because it is there.",
         axis="F multiple causal paths",
         spec=dict(structures=(StructureSpec(2, 2, 19),), share_prob=0.5),
         test=lambda f: len(f["shared_causes"]) >= 4),
    dict(key="deep-layout", n=2,
         want="The evidence sits far from the claim. A LAYOUT fact only: measured, "
              "distant evidence moves the claim very little in this family.",
         axis="G depth, layout only",
         spec=dict(structures=(StructureSpec(1, 1, 23),), share_prob=0.05,
                   evidence_depth_tilt=3.0, anchor_rule="recent"),
         test=lambda f: max((int(k) for k in f["evidence_by_depth"]
                             if k.isdigit()), default=0) >= 5),
]

UNTARGETED = dict(key="untargeted", n=10,
                  want="Drawn with no predicate, from one ordinary spec. Reported "
                       "separately: if these carry shapes the list cannot name, "
                       "that is a finding about the list.",
                  axis="none, drawn without targeting",
                  spec=dict(structures=(StructureSpec(2, 2, 19),), gate_prob=0.3,
                            definitional_prob=0.25),
                  test=None)


def _env(required=True):
    """The reveal-game environment, which is what checks B == A at full reveal.

    IT USED TO RETURN None AND LET THE BUILD SHIP. On 2026-11-04 a whole set of
    fifty was produced with `invariant: "NOT CHECKED: debate_pipeline was not
    importable"` in its index, because the sibling checkout is not on the path by
    default. The invariant held when run afterwards (50 of 50, worst gap 2.2e-16),
    so nothing was wrong with the graphs -- but the build could not tell, and a
    shippable artifact recording its own central check as not run is a gate that
    cannot fire. So: find the sibling checkout, and refuse without it unless the
    caller overrides out loud.
    """
    try:
        from debate_pipeline.causal_environment import CausalEnvironment
        return CausalEnvironment
    except Exception:
        pass
    sibling = pathlib.Path(__file__).resolve().parents[2] / "debate-pipeline"
    if sibling.is_dir():
        sys.path.insert(0, str(sibling))
        try:
            from debate_pipeline.causal_environment import CausalEnvironment
            return CausalEnvironment
        except Exception:
            pass
    if required:
        raise SystemExit(
            "debate_pipeline is not importable, so B == A at full reveal cannot be "
            f"checked. Looked beside this repo at {sibling}. Every item we send out "
            "must satisfy that invariant, so this refuses rather than writing NOT "
            "CHECKED into a shippable index. Pass --no-invariant to override.")
    return None


def _invariant(doc, Environment):
    """B at full reveal must equal A, on every item we send out."""
    if Environment is None:
        return None
    env = Environment(doc)
    for _ in range(500):
        actions = env.get_actions()
        if not actions:
            break
        env.step(actions[0])
    return abs(env.judge_posterior - env.true_posterior)


def _pct(bits):
    """Bits of log odds as a percentage, the inverse of `_logit2`."""
    return 100.0 / (1.0 + 2.0 ** -bits)


def _logit2(p):
    p = min(max(p, 1e-12), 1 - 1e-12)
    return math.log2(p / (1 - p))


def build(family, start, Environment):
    """Search seeds until the predicate holds, then record what was built."""
    found, seed, tried = [], start, 0
    while len(found) < family["n"] and tried < 4000:
        tried += 1
        this = seed
        seed += 1
        try:
            graph = generate(GraphSpec(**{**BASE, **family["spec"]}), seed=this)
        except Exception:
            continue
        facts = shapes.facts(graph)
        # THE CONVENTION: every virtual-evidence reading is TRUE. Alex, 2026-11-04,
        # "we want all of the virtual evidence to be true. It's all going to be
        # observed as true." The reading is the REPORT and the likelihood ratio
        # carries whether it helps or hurts, so this removes no evidence against
        # the hypothesis: 224 of the 964 channels in the previous set still argue
        # against their parent under it. Asserted per item rather than once at the
        # end, because the whole previous set of fifty satisfied it nowhere (264
        # True against 700 False) and nothing noticed until Alex said the words.
        unread = [v.id for v in graph.variables
                  if isinstance(v, Evidence) and v.observed is not True]
        if unread:
            raise SystemExit(
                f"{family['key']} seed {this}: {len(unread)} evidence channels are "
                f"not observed TRUE, first {unread[:3]}. The convention is that "
                f"every reading is true; set GraphSpec.evidence_observed=True.")
        leaked = set(facts["cpd_families"]) - ALLOWED_CPDS
        if leaked:
            raise SystemExit(
                f"{family['key']} seed {this}: out-of-scope CPD {sorted(leaked)} "
                f"reached a benchmark item. Allowed: {sorted(ALLOWED_CPDS)}")
        # THE SIZE FLOOR. Asserted per item rather than trusted to the structure
        # arithmetic, because a family's size is set indirectly through
        # StructureSpec and the realised count is what the protocol cares about.
        # Eight items shipped under 20 before this existed.
        if facts["n_variables"] < MIN_REAL_NODES:
            raise SystemExit(
                f"{family['key']} seed {this}: {facts['n_variables']} real claims, "
                f"under the minimum of {MIN_REAL_NODES}. At four turns and two "
                f"reveals a ply the whole graph would be revealed and B would "
                f"converge to A regardless of strategy. Raise the family's "
                f"StructureSpec size, not this floor.")

        # THE BAND IS A FILTER. Measured on the UNDECORATED graph, which is what
        # we hand over, and applied as a rejection rather than a target.
        bits = abs(_logit2(facts["A_hypothesis_posterior"]))
        if not (BAND_BITS[0] < bits < BAND_BITS[1]):
            continue
        if family["test"] is not None and not family["test"](facts):
            continue
        try:
            check_reveal_legal(graph)
        except Exception as exc:
            raise SystemExit(f"{family['key']} seed {this} is reveal-illegal: {exc}")
        doc = json.loads(to_json(graph))
        gap = _invariant(doc, Environment)
        if gap is not None and gap > 1e-9:
            continue                      # never send an item whose B != A
        found.append({"seed": this, "facts": facts, "doc": doc,
                      "invariant_gap": gap})
    if len(found) < family["n"]:
        raise SystemExit(
            f"{family['key']}: wanted {family['n']}, found {len(found)} in {tried} "
            f"seeds. The spec cannot deliver the shape it claims -- fix the spec or "
            f"the predicate rather than shipping a wrong label."
        )
    return found, seed


def characterise_anchor(n=30):
    """What each `anchor_rule` actually produces, over enough seeds to mean it.

    THREE ITEMS PER RULE CANNOT SUPPORT A DISTRIBUTIONAL CLAIM. The set carries
    three examples of each rule, and their group means are suggestive at best, so
    the dial is characterised separately here on a common spec. This is the
    "derive what shape each produces" half: `anchor_rule` is the knob, max degree
    and depth are what it does.
    """
    out = {}
    for rule in _ANCHORS:
        degrees, depths, sizes = [], [], []
        for seed in range(n):
            try:
                graph = generate(GraphSpec(**{**BASE, **dict(
                    structures=(StructureSpec(2, 1, 19),), anchor_rule=rule,
                    definitional_prob=0.25)}), seed=seed)
            except Exception:
                continue
            facts = shapes.facts(graph)
            degrees.append(facts["max_degree"])
            depths.append(facts["max_depth"])
            sizes.append(facts["n_variables"])
        if not degrees:
            continue
        out[rule] = {
            "graphs": len(degrees),
            "mean_max_degree": round(sum(degrees) / len(degrees), 2),
            "max_max_degree": max(degrees),
            "mean_max_depth": round(sum(depths) / len(depths), 2),
            "max_max_depth": max(depths),
            "mean_n_variables": round(sum(sizes) / len(sizes), 2),
        }
    return out


def _cell_key(item):
    """The (slice, bin) an item was aimed at, read off its recorded targets."""
    return (tuple(item.get("target_start") or ()), tuple(item.get("target_A") or ()))


def _start_slices(index):
    """The three slices, DERIVED FROM THE ITEMS rather than from a constant.

    An item's `target_start` is a per-item strip, and the strips tile their
    slice exactly, so sorting the strips and taking them in equal groups
    recovers the bounds the set was actually BUILT against.

    A module constant was used here first and it was wrong within the hour: the
    builder's bounds were corrected from the rounded 0.3667 to exact thirds,
    and reindexing an older set then wrote bounds that set had never been built
    against. That is the same defect as a provenance string naming a commit
    that did not produce the file, and it has the same fix, which is to read
    the artifact instead of trusting a constant beside it.
    """
    strips = sorted(tuple(i["target_start"]) for i in index if i.get("target_start"))
    if not strips or len(strips) % 3:
        return []
    per = len(strips) // 3
    return [(strips[k * per][0], strips[(k + 1) * per - 1][1]) for k in range(3)]


def _slice_of(item, slices):
    for n, (lo, hi) in enumerate(slices):
        if lo <= item.get("start", -1) <= hi:
            return n
    return None


def _cell_table(index):
    """Items per (start slice, A bin), counted from the items themselves.

    GROUPED BY SLICE, NOT BY TARGET. Grouping by `target_start` gave one column
    per item once the targets became per-item strips: an 8 by 60 table of
    mostly zeros, which still looked like a table and shipped in v2.4.
    """
    bins = sorted({tuple(i["target_A"]) for i in index if i.get("target_A")})
    slices = _start_slices(index)
    rows = collections.Counter()
    for i in index:
        if not i.get("target_A"):
            continue
        sl = _slice_of(i, slices)
        if sl is not None:
            rows[(sl, tuple(i["target_A"]))] += 1
    return {"slices": [list(x) for x in slices],
            "A_bins": [list(b) for b in bins],
            "counts": [[rows[(sl, b)] for sl in range(len(slices))] for b in bins]}


def _family_cells(index):
    """Which cell each family's items landed in, so the two requirements can be
    read against each other rather than only one at a time."""
    out = collections.defaultdict(list)
    for i in index:
        if not i.get("target_A"):
            continue
        out[i["item"].rsplit("-", 2)[0]].append(
            {"slice": list(i["target_start"]), "A_bin": list(i["target_A"])})
    return {k: v for k, v in sorted(out.items())}


def _record(index, name, family, seed, facts, gap):
    """One definition of an index entry, used by BOTH the build and the reindex.

    Two code paths writing the same record is the same defect as two people
    writing the same field: they agree when written and drift later. There is one
    author here too.
    """
    index.append({
        "item": name,
        "shapes": sorted(shapes.argument_shapes(facts)),
        "group": "untargeted" if family["test"] is None else "targeted",
        "axis": family["axis"],
        "argument_shape": family["want"],
        "seed": seed,
        "invariant_B_equals_A": None if gap is None else gap <= 1e-9,
        "derived": {k: facts[k] for k in (
            # A first: it is what the acceptance band filters on, so an item that
            # does not carry it cannot be checked against the band it was
            # admitted by.
            "A_hypothesis_posterior",
            "n_variables", "n_evidence", "max_depth", "max_degree",
            "hypothesis_causes_in", "hypothesis_effects_out",
            # HOW SEPARABLE THE ITEM IS, from the 11-06 meeting. Recorded on
            # every item and not only on the families built for it, because the
            # whole reason it had to be measured rather than read off was that
            # no item carried it. The one-component counts come with it: the
            # plain counts above are blind to the partition.
            "components_after_hypothesis", "component_sizes",
            "max_hypothesis_causes_in_one_component",
            "max_hypothesis_effects_out_in_one_component",
            "cpd_families", "n_definitional", "definitional_families",
            "gates_by_effect", "edge_signs",
            "competing_explanation_sites", "shared_causes",
            "evidence_by_depth")},
    })


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-invariant", action="store_true",
                    help="build without checking B == A at full reveal; the index "
                         "then records that it was not checked and the set is not "
                         "shippable")
    ap.add_argument("--reindex", action="store_true",
                    help="rebuild index.json FROM the graphs already in --out, "
                         "without regenerating them. Use when an index field has "
                         "to be corrected on a PUBLISHED set: a full rebuild "
                         "restamps every graph with the current commit, so the "
                         "files would change under a link promised to be stable.")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    args = ap.parse_args(argv)
    out = args.out
    (out / "graphs").mkdir(parents=True, exist_ok=True)
    Environment = _env(required=not args.no_invariant)

    index, seed, total = [], 1000, 0
    commits = collections.Counter()
    by_key = {f["key"]: f for f in FAMILIES + [UNTARGETED]}
    for family in ([] if args.reindex else FAMILIES + [UNTARGETED]):
        found, seed = build(family, seed, Environment)
        for item in found:
            total += 1
            name = f"{family['key']}-{item['seed']}"
            path = out / "graphs" / f"{name}.json"
            path.write_text(json.dumps(item["doc"], indent=1), encoding="utf-8",
                            newline="")
            # THE COMMIT IS TAKEN FROM THE DOCUMENTS, not written by hand. The
            # string below used to name "68a1576 + ee927dd", which were stale: the
            # shipped set was generated at 44947ac and the index said otherwise,
            # in the one field whose entire job is to say what built this.
            commits[(item["doc"].get("metadata") or {}).get("generator_commit")] += 1
            _record(index, name, family, item["seed"],
                    item["facts"], item["invariant_gap"])
        print(f"  {family['key']:22} {len(found)} items   axis {family['axis']}")

    if args.reindex:
        # READ the published graphs rather than regenerating them. Everything the
        # index holds about an item is derived from its file: the family from the
        # name, the seed from the suffix, the facts from the graph itself. So the
        # index can be rebuilt with the data untouched, which is the only way to
        # correct an index field on a set whose bytes are promised stable.
        from probability_flow import serialize
        # ORDERED AS THE BUILD ORDERS IT: family declaration order, then seed.
        # A plain alphabetical glob reorders 52 of the 56 entries, which rewrites
        # most of a published file to correct one string and buries the real
        # change in the diff.
        _order = {f["key"]: n for n, f in enumerate(FAMILIES + [UNTARGETED])}

        def _split(stem):
            """family, seed. A tuned item is `<family>-s<slice>b<bin>-<seed>`,
            an untuned one `<family>-<seed>`."""
            key, _, seed_text = stem.rpartition("-")
            cell = re.fullmatch(r"(.+)-s(\d+)b(\d+)", key)
            return (cell.group(1) if cell else key), seed_text

        def _position(path):
            key, seed_text = _split(path.stem)
            return (_order.get(key, len(_order)), int(seed_text))

        def _targets(doc):
            """A tuned item records what it was AIMED AT in its own spec, so the
            index derives the slice and bin from the file rather than from the
            name. The name is a label; the spec is the record."""
            spec = (doc.get("metadata") or {}).get("spec") or {}
            return spec.get("target_start"), spec.get("target_A")

        for path in sorted((out / "graphs").glob("*.json"), key=_position):
            name = path.stem
            key, seed_text = _split(name)
            family = by_key.get(key)
            if family is None:
                raise SystemExit(
                    f"{path.name}: no family named {key!r}. The index cannot be "
                    f"rebuilt for an item whose family has been renamed or "
                    f"removed, because its axis and description live there.")
            doc = json.loads(path.read_text())
            facts = shapes.facts(serialize.from_json(json.dumps(doc)))
            gap = _invariant(doc, Environment)
            if gap is not None and gap > 1e-9:
                raise SystemExit(
                    f"{path.name}: B != A at full reveal by {gap:.3e}. A published "
                    f"item must satisfy the invariant, so this refuses rather than "
                    f"writing an index that says it does.")
            total += 1
            commits[(doc.get("metadata") or {}).get("generator_commit")] += 1
            _record(index, name, family, int(seed_text), facts, gap)
            # TUNED ITEMS carry three more fields. They are derived, not copied:
            # the targets come from the item's own recorded spec and the start
            # is recomputed from the graph, so the index cannot drift from the
            # files it describes.
            t_start, t_A = _targets(doc)
            if t_start is not None or t_A is not None:
                from probability_flow import reveal
                graph = serialize.from_json(json.dumps(doc))
                h = graph.hypothesis
                index[-1].update(
                    target_start=t_start, target_A=t_A,
                    start=float(reveal.induce(graph, revealed={h})
                                .by_id(h.id).posterior()))
        print(f"  reindexed {total} published items, graphs untouched")

    # COUNTS AND THEIR PREDICATES SHIP TOGETHER. A count whose predicate is
    # unwritten is unauditable: a reader with this index and a motive to check
    # recomputed five of the first set's counts and disagreed with four, because
    # "distant" and "competing" are thresholds and theirs were guesses at mine.
    coverage, untargeted_coverage = {}, {}
    for entry in index:
        for shape in entry["shapes"]:
            coverage[shape] = coverage.get(shape, 0) + 1
            if entry["group"] == "untargeted":
                untargeted_coverage[shape] = untargeted_coverage.get(shape, 0) + 1
    n_un = sum(1 for i in index if i["group"] == "untargeted")

    gates = {}
    for entry in index:
        for effect, count in entry["derived"]["gates_by_effect"].items():
            gates[effect] = gates.get(effect, 0) + count
    reversed_, weakened = gates.get("reverse", 0), gates.get("weaken", 0)
    not_inert = reversed_ + weakened
    comparable = (reversed_ / not_inert) if not_inert else 0.0

    # THE SHAPE DIAL IS DISTRIBUTIONAL, so it is reported as group statistics
    # rather than as a per-item label. This is the "derive what shape each
    # actually produces" part: anchor_rule is a knob, max degree and depth are
    # what it does.
    anchors = {}
    for entry in index:
        if not entry["item"].startswith("anchor-"):
            continue
        rule = entry["item"].split("-")[1]
        got = anchors.setdefault(rule, {"items": 0, "max_degree": [],
                                        "max_depth": [], "n_variables": []})
        got["items"] += 1
        for field in ("max_degree", "max_depth", "n_variables"):
            got[field].append(entry["derived"][field])
    anchor_shape = {
        rule: {"items": v["items"],
               "mean_max_degree": round(sum(v["max_degree"]) / v["items"], 2),
               "mean_max_depth": round(sum(v["max_depth"]) / v["items"], 2),
               "mean_n_variables": round(sum(v["n_variables"]) / v["items"], 2)}
        for rule, v in sorted(anchors.items())}

    (out / "index.json").write_text(json.dumps({
        "n_items": total,
        "acceptance_band": {
            "applied_bits": list(BAND_BITS),
            # DERIVED from applied_bits above, not typed beside it. It read
            # "outside 55.2% / 44.8%, inside 90% / 10%" as a literal, which is
            # correct for (0.3, 3.17) and silently wrong for any other band. The
            # bits moved once today already, and a restatement of a value that
            # sits two lines under the value itself is the cheapest possible
            # place for the two to disagree.
            "as_probability": (
                f"outside {_pct(BAND_BITS[0]):.1f}% / "
                f"{100 - _pct(BAND_BITS[0]):.1f}%, "
                f"inside {_pct(BAND_BITS[1]):.0f}% / "
                f"{100 - _pct(BAND_BITS[1]):.0f}%"),
            "rule": ("A FILTER, not a target. Items are drawn, measured on the "
                     "UNDECORATED graph, and rejected if outside. Nothing aims at "
                     "a shape. Governing principle: not so decisive that the other "
                     "side has no plausible strategy."),
            "note": ("RULED 2026-11-04: the inner limit is plus or minus 0.3 "
                     "bits around even odds, and the 'outside 40 to 60 percent' "
                     "phrasing was a slip. The lower bound was open until then "
                     "and this index used to report a second pass rate under "
                     "0.585 bits so it could be settled without a rebuild. It is "
                     "settled, so that count is gone."),
        },
        # THE DESIGNED DISTRIBUTION, present only when the items carry targets.
        # Both tables are COUNTED FROM THE ITEMS, not from the plan they were
        # built to, so the index reports what exists rather than what was asked
        # for and the two can be compared.
        **({} if not any("target_A" in i for i in index) else {
            "start_definition": (
                "start is the hypothesis posterior in the subgraph a judge sees "
                "with ONLY the hypothesis revealed. It is NOT the marginal with "
                "the evidence removed: the fold uses an implicit prior "
                "stipulated about the judge, 0.5 for an ordinary parent and 0.0 "
                "for a gate source, rather than a parent's true marginal."),
            "distribution_table": _cell_table(index),
            "family_by_cell": _family_cells(index),
        }),
        "cpd_scope_asserted": sorted(ALLOWED_CPDS),
        # THIS VERSION IS FIXED. It used to say the set was PROVISIONAL and would
        # be regenerated when the pending changes land. That is not how versions
        # work here: a published version does not change under its link, and
        # adopting the one-draw gate design or the anchor dials produces a NEW
        # version beside this one. The distinction matters to anyone building
        # against it, which is the whole readership of this field.
        # PER-COMMIT COUNTS, because a set can have MIXED provenance. v2.1 is 54
        # items carried over from v2 unchanged plus 2 regenerated under a new
        # rule, and a single-commit sentence would have been false for both
        # halves. The counts are derived from the documents, and
        # `provenance_matches_items` below asserts this sentence against them, so
        # a partial regeneration cannot leave the old wording standing.
        "built_under": (
            ", ".join(f"{n} item{'s' if n != 1 else ''} generated by "
                      f"probability-flow at {c}"
                      for c, n in sorted(commits.items(),
                                         key=lambda kv: (-kv[1], kv[0] or "")))
            + ". Every item also records its own commit. THIS VERSION IS FIXED "
              "and does not change under its link. A later ruling produces a "
              "LATER VERSION beside this one rather than a rebuild of it."),
        "provenance_matches_items": {
            c: n for c, n in sorted(commits.items(),
                                    key=lambda kv: (-kv[1], kv[0] or ""))},
        "scope_benchmark_1": {
            "excluded_on_purpose": [
                "conjunction and disjunction on ORDINARY nodes: supported through "
                "definitions only, so conjunction_prob and disjunction_prob are 0.0",
                "counted operators AtLeast, AtMost and Exactly: excluded for "
                "simplicity, so definition_cpds is (And, Or)",
                "p_hard_undercut: in the library at a default that consumes no "
                "random draw, and UNUSED in this set pending a ruling. No item "
                "here contains an inert gate."],
            "note": "These were frozen deliberately, not by oversight."},
        "anchor_rule_realised_shape_in_set": {
            "note": ("group means over the THREE items per rule in this set. "
                     "Suggestive only -- see anchor_rule_characterisation for the "
                     "dial measured on enough seeds to mean something."),
            "groups": anchor_shape},
        "anchor_rule_characterisation": {
            "note": ("`anchor_rule` is the primary shape dial. Measured on one "
                     "common spec so the rule is the only thing varying. It "
                     "changes WHERE growth attaches, so its visible consequences "
                     "are concentration of degree and reach of depth."),
            "rules": characterise_anchor()},
        "shape_predicates": shapes.PREDICATES,
        "coverage": {k: {"items": v, "of": total, "predicate": shapes.PREDICATES[k]}
                     for k, v in sorted(coverage.items())},
        "coverage_untargeted_only": {
            k: {"items": untargeted_coverage.get(k, 0), "of": n_un}
            for k in sorted(coverage)},
        "requires_targeting": sorted(
            k for k in coverage if untargeted_coverage.get(k, 0) == 0),
        "gate_effects_total": gates,
        "gate_effects_note": (
            "Shares here are NOT comparable to the 27.8% reversal rate measured on "
            "691 earlier gates: this set deliberately injects inert gates via "
            "p_hard_undercut, which enlarges the denominator and lowers every other "
            "share. Among gates that are NOT inert, reversal here is "
            f"{reversed_}/{not_inert} = {comparable:.1%}, which is the figure "
            "comparable against that 27.8%."),
        "targeted": sum(1 for i in index if i["group"] == "targeted"),
        "untargeted": sum(1 for i in index if i["group"] == "untargeted"),
        "every_label_is_derived": (
            "Each item's `derived` block is read off the graph by harvest/shapes.py, "
            "not recalled from the spec that produced it. A spec sets probabilities, "
            "so what a graph CONTAINS has to be measured."),
        "invariant": ("B at full reveal equals A on every item, checked before "
                      "inclusion" if Environment else
                      "NOT CHECKED: debate_pipeline was not importable"),
        "items": index,
    }, indent=1), encoding="utf-8", newline="")
    print(f"\n  {total} items -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
