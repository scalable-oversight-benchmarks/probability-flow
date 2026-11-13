"""Benchmark 1 v2.5 and v2.6: the component-targeted line.

THE NAME SAYS v2.5 AND IT BUILDS BOTH. v2.6 is this same design with a ceiling
on weight magnitude, passed as --max-weight-factor, and nothing else changed.
One parameterised builder rather than a forked copy, because two code paths
building the same set is the same defect as two people writing one field: they
agree when written and drift later. The file keeps its name only because
v2.5's published checker imports it by name.

New requirement, 11-06 meeting. Alex's definition, endorsed by Chatrik over
d-separation because H is never observed: delete the hypothesis and count the
connected components of what remains. Published v2.4 measures 56/2/0/2 over
k = 1/2/3/4, so the property is carried by two families and nothing else.

THE TARGET IS A MARGINAL, NOT A CROSS, and the set does NOT grow (Alex,
11-09: "finish it without growing them"). Chatrik asked for 15 each of
1/2/3/4; Alex softened it to a few with one, a bunch with two, a bunch with
three, a few with four, which is `K_TARGET` below. A marginal fits in 60 items.
Crossed with the existing slice and bin targets it would not: 3 slices x 8 bins
x 4 component counts is 96 cells at one item each, and holding the per-slice
1:2:3:4:4:3:2:1 quota at every k needs 240.

THREE THINGS THE MEASUREMENT FORCED, all in `agents/state/generation/
components-after-h-v2.5-assessment.md`:

1. The component count is NOT A TUNE LEVER. It is exactly the number of
   StructureSpec entries, fixed when the spec is written, so it is assigned per
   item here rather than reached by a tuner.

2. NINE PREDICATES HAD TO BE TIGHTENED. They test an edge count AROUND H, and
   splitting preserves the total edges at H, so they pass at every k while the
   shape their names describe disappears: `cause-cone-wide`'s largest component
   holds 5, 3, 2, 2 of its five causes as k goes 1 to 4 with the total pinned at
   5. Tightened to require the count INSIDE ONE COMPONENT, they constrain the
   split -- and then the split has to be ASYMMETRIC, because dividing a
   requirement of 3 or 5 across k components leaves no component meeting it, by
   arithmetic rather than by chance (measured: 0% at every k >= 2).

3. SATELLITES GET FOUR NODES, NOT THREE. A component needs 4 nodes to hold an
   argument at all: at size 3 the three nodes ARE the direct causes and depth
   has nowhere to go, measured 0% against 100% at size 4. With 3-node
   satellites no draw has every component substantial; with 4-node satellites
   every draw does. The family's TOTAL size is preserved, because three
   families use total size as their axis and a uniform budget would delete it.

Two constraints that measurement ruled OUT, recorded so they are not
re-litigated: a substantial component costs 4 nodes and not 8 to 10, so four
real bodies of argument fit inside the 25-node cap; and H's fan-in is not a
ceiling either, since 20 edges into H builds at exactly 25 nodes, costing only
wall-clock (0.037 s a draw at 4 edges against 1.214 s at 20).

THE WEIGHT CEILING (v2.6, Alex 2026-11-12). No weight anywhere may exceed what
nl-wrapper's bands can represent: its top band is open-ended at 15.81 and up,
so a likelihood of a million and one of twenty decorate identically and no
judge can recover the difference. Alex's scope: "any time we have a weight", so
causal edge weights, weight_when_gated, and virtual-evidence channels alike,
symmetric.

MEASURED ON v2.5, THE CEILING BINDS IN ONE PLACE ONLY. Causal weights top out
at 4.99 bits and gated weights at 2.30, both already inside a factor of 50.
Virtual evidence reaches 18.29 bits, a factor of 320,684, because the A tuner
multiplies a drawn channel by a gain of up to six. So this is not a draw-time
clip: the ceiling is enforced inside the tuner, which then simply cannot reach
some extreme A bins and REFUSES rather than exceeding. Unfilled cells are
reported, not bought by loosening the ceiling.

    python harvest/build_v25_set.py --out <dir>                       # v2.5
    python harvest/build_v25_set.py --out <dir> --max-weight-factor 50  # v2.6
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import shutil
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import build_diversity_set as B  # noqa: E402
import shapes  # noqa: E402

from probability_flow import Evidence, reveal, to_json  # noqa: E402
from probability_flow.generation import (  # noqa: E402
    GenerationError,
    GraphSpec,
    StructureSpec,
    generate,
)

FAMS = B.FAMILIES + [B.UNTARGETED]
BY_KEY = {f["key"]: f for f in FAMS}

#: Alex's shape: a few with one, a bunch with two, a bunch with three, a few
#: with four. Sums to 60, which is the set size and is not growing.
K_TARGET = {1: 10, 2: 20, 3: 20, 4: 10}

#: The two families NAMED for having several bodies of argument. Their shipped
#: predicates test `hypothesis_causes_in` and nothing else, so collapsing
#: multi-four to ONE structure with four causes into H passes 99 draws in 100.
#: They are pinned to their own k and the count is now checked directly.
PINNED_K = {"multi-two": 2, "multi-four": 4}

#: Nodes per satellite component. Four, not three: see the header.
SATELLITE = 4

#: (causes, effects) that must be present IN A SINGLE COMPONENT, replacing the
#: partition-blind totals these families shipped with. The numbers are the ones
#: already in each family's predicate, so what changes is where they are
#: counted and not how much is asked for.
IN_ONE_COMPONENT = {
    "cause-cone-narrow": (3, 0), "cause-cone-wide": (5, 0),
    "effect-cone-narrow": (0, 3), "effect-cone-wide": (0, 5),
    "mixed-small": (1, 1), "mixed-mid": (2, 2), "mixed-large": (3, 0),
}

_LO = 1 / (1 + 2 ** B.BAND_BITS[0])
_HI = 1 / (1 + 2 ** -B.BAND_BITS[0])
_START_LO, _START_HI = 0.10, 0.90
SLICES = [(_START_LO + k * (_START_HI - _START_LO) / 3,
           _START_LO + (k + 1) * (_START_HI - _START_LO) / 3) for k in range(3)]
_EDGES = [0.10, 0.1875, 0.275, 0.3625, 0.45, 0.55, 0.6375, 0.725, 0.8125, 0.90]
_RAW = [(_EDGES[i], _EDGES[i + 1]) for i in (0, 1, 2, 3, 5, 6, 7, 8)]
#: clipped to the acceptance band, which is the older and harder constraint
BINS = [(lo, min(hi, _LO)) if hi <= 0.5 else (max(lo, _HI), hi) for lo, hi in _RAW]
QUOTA = [1, 2, 3, 4, 4, 3, 2, 1]


def structures_for(family, k):
    """The family's structures tuple, rebuilt to give exactly `k` components.

    The family's TOTAL SIZE and its total attachment to H are preserved, so
    `mixed-small` stays small and a pure effect cone stays pure. One component
    carries the whole requirement and the rest are satellites, which is the
    only arrangement a within-one-component predicate can satisfy.
    """
    base = family["spec"]["structures"]
    if len(base) == k:
        return base                      # the multi families already are this
    tn = sum(s.n for s in base)
    tm = sum(s.m for s in base)
    total = sum(s.size for s in base)
    if k == 1:
        n, m = tn, tm
        if n + m == 0:
            n = 1
        return (StructureSpec(n, m, max(total, n + m)),)
    big = total - (k - 1) * SATELLITE
    if big < tn + tm or big < SATELLITE:
        raise ValueError(f"{family['key']} cannot give {k} components inside "
                         f"{total} nodes: the carrying component would be {big}")
    out = [StructureSpec(tn, tm, big)]
    for _ in range(k - 1):
        # A satellite must touch H, and it touches it the way the family does,
        # so a pure effect cone does not gain a cause it forbids. Forcing a
        # cause here is what made the first sweep read 0% for both effect cones.
        out.append(StructureSpec(0, 1, SATELLITE) if tn == 0
                   else StructureSpec(1, 0, SATELLITE))
    return tuple(out)


def accepts(family, graph, facts, k):
    """The family's predicate, tightened, plus the component count it was given."""
    if facts["components_after_hypothesis"] != k:
        return False
    key = family["key"]
    if key in PINNED_K and facts["components_after_hypothesis"] != PINNED_K[key]:
        return False
    need = IN_ONE_COMPONENT.get(key)
    if need is not None:
        if not _in_one_component(graph, *need):
            return False
        # the size half of these predicates is about the WHOLE item, so it is
        # still read off the totals
        if key == "mixed-small" and facts["n_variables"] > 21:
            return False
        if key == "mixed-large" and facts["n_variables"] < 24:
            return False
        if key.startswith("effect-cone") and facts["hypothesis_causes_in"]:
            return False
        return True
    return family["test"] is None or family["test"](facts)


def _in_one_component(graph, need_causes, need_effects):
    """Does SOME ONE component hold this many of H's causes and effects?

    Both counts in the same component, not each in its own: the mixed families
    describe H sitting between a cause and an effect, and two maxima taken in
    different components would satisfy the numbers without the shape.
    """
    h = graph.hypothesis
    causes = {p.id for p in h.parents if not isinstance(p, Evidence)}
    effects = {e.target.id for e in graph.edges()
               if e.source is h and not isinstance(e.target, Evidence)}
    return any(len(causes & c) >= need_causes and len(effects & c) >= need_effects
               for c in shapes.components_without_hypothesis(graph))


def allocate_k(counts):
    """Which of each family's items go to which component count.

    The two multi families are pinned. The rest take, for each of their items,
    whichever k is furthest from its target, which spreads every family across
    several component counts instead of making a few families carry a whole k.
    """
    need = dict(K_TARGET)
    plan = collections.defaultdict(list)
    for key, k in PINNED_K.items():
        for _ in range(counts[key]):
            plan[key].append(k)
            need[k] -= 1
    for key in sorted(k for k in counts if k not in PINNED_K):
        for _ in range(counts[key]):
            try:
                k = max((k for k in need if need[k] > 0
                         and _reachable(BY_KEY[key], k)), key=lambda k: need[k])
            except ValueError:
                raise SystemExit(f"no component count left that {key} can take")
            plan[key].append(k)
            need[k] -= 1
    if any(v for v in need.values()):
        raise SystemExit(f"component quota not exhausted: {need}")
    return plan


def _reachable(family, k):
    try:
        structures_for(family, k)
    except ValueError:
        return False
    return True


def start_of(graph):
    h = graph.hypothesis
    return float(reveal.induce(graph, revealed={h}).by_id(h.id).posterior())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--seeds", type=int, default=6000,
                    help="seeds offered per family before giving up")
    ap.add_argument("--a-target", choices=("first_entry", "random_in_bin"),
                    default=None,
                    help="where in its A bin an item aims. first_entry is what "
                         "v2.4-v2.7 did and piles items on the bin edges; "
                         "random_in_bin picks a uniform point in the bin. Not "
                         "the bin CENTRE, on Alex's ruling: centres make the "
                         "histogram spikier and this distribution is a rough "
                         "pressure, not load-bearing.")
    ap.add_argument("--definitional-leak", type=float, default=None,
                    help="upper end of definitional_leak_range, e.g. 0 for "
                         "v2.7's exactly-logical definitions. Omit to leave "
                         "the library default. This is the DEFINITION leak, "
                         "not `leak_range`, which belongs to noisy.Or on "
                         "ordinary causal nodes and is out of scope.")
    ap.add_argument("--max-weight-factor", type=float, default=None,
                    help="ceiling on |weight| as a FACTOR, e.g. 50 for v2.6. "
                         "Omit for no ceiling, which is v2.5. Not hard-coded "
                         "and not defaulted: a build records which it used.")
    args = ap.parse_args(argv)
    out = args.out

    cap_bits = (None if args.max_weight_factor is None
                else math.log2(args.max_weight_factor))
    leak = (None if args.definitional_leak is None
            else (0.0, args.definitional_leak))
    counts = {f["key"]: f["n"] for f in FAMS}
    while sum(counts.values()) < 60:
        counts[min(counts, key=lambda x: counts[x])] += 1
    plan = allocate_k(counts)
    need_cell = {(s, b): QUOTA[b] for s in range(3) for b in range(8)}
    SUBS = {s: [(SLICES[s][0] + i * (SLICES[s][1] - SLICES[s][0]) / 20,
                 SLICES[s][0] + (i + 1) * (SLICES[s][1] - SLICES[s][0]) / 20)
                for i in range(20)] for s in range(3)}
    free_sub = {s: list(range(20)) for s in range(3)}
    Env = B._env()
    print(f"families {len(counts)}, items {sum(counts.values())}, "
          f"cells {sum(need_cell.values())}, component target {K_TARGET}")
    print("weight ceiling: " + ("none" if cap_bits is None else
          f"factor {args.max_weight_factor:g} = {cap_bits:.4f} bits"))
    print("definitional leak: " + ("library default" if leak is None
                                   else f"{leak[0]} to {leak[1]}"))
    print(f"A target: {args.a_target or 'library default (first_entry)'}")

    if out.exists():
        shutil.rmtree(out)
    (out / "graphs").mkdir(parents=True)
    index, stats = [], collections.Counter()
    t0 = time.time()

    # hardest families first, so the cheap ones fill what is left rather than
    # taking the cells the expensive ones need
    order = sorted(counts, key=lambda k: -({"definitional-heavy": 9,
                                            "gated-heavy": 8,
                                            "deep-layout": 7,
                                            "mediation": 6}.get(k, 0)))
    for key in order:
        family = BY_KEY[key]
        wanted_k = list(plan[key])
        seed, tried = 11000, 0
        while wanted_k and tried < args.seeds:
            tried += 1
            s = seed
            seed += 1
            k = wanted_k[0]
            spec = {**B.BASE, **family["spec"],
                    "structures": structures_for(family, k),
                    "max_weight_bits": cap_bits}
            if leak is not None:
                spec["definitional_leak_range"] = leak
            if args.a_target is not None:
                spec["A_target"] = args.a_target
            try:
                g = generate(GraphSpec(**spec), seed=s)
            except GenerationError:
                continue
            open_cells = [c for c, n in need_cell.items() if n]
            if not open_cells:
                break
            placed = False
            for (sl, b) in sorted(open_cells, key=lambda c: -need_cell[c]):
                stats["attempts"] += 1
                if not free_sub[sl]:
                    continue
                got, tuned = None, None
                here = start_of(g)
                for i in sorted(free_sub[sl],
                                key=lambda j: abs(sum(SUBS[sl][j]) / 2 - here)):
                    try:
                        tuned = generate(GraphSpec(**spec,
                                                   target_start=SUBS[sl][i],
                                                   target_A=BINS[b]), seed=s)
                    except GenerationError:
                        continue
                    got = i
                    break
                if got is None:
                    continue
                f = shapes.facts(tuned)
                if not accepts(family, tuned, f, k):
                    stats[f"predicate: {key}"] += 1
                    break
                if f["n_variables"] < B.MIN_REAL_NODES:
                    stats["too small"] += 1
                    break
                if set(f["cpd_families"]) - B.ALLOWED_CPDS:
                    break
                doc = json.loads(to_json(tuned))
                gap = B._invariant(doc, Env)
                if gap is not None and gap > 1e-9:
                    stats["invariant refused"] += 1
                    break
                name = f"{key}-k{k}-s{sl}b{b}-{s}"
                (out / "graphs" / f"{name}.json").write_text(
                    json.dumps(doc, indent=1), encoding="utf-8", newline="")
                need_cell[(sl, b)] -= 1
                free_sub[sl].remove(got)
                wanted_k.pop(0)
                B._record(index, name, family, s, f, gap)
                index[-1].update(components=k, slice=sl, bin=b,
                                 start=start_of(tuned),
                                 target_start=list(SUBS[sl][got]),
                                 target_A=list(BINS[b]),
                                 commit=doc["metadata"]["generator_commit"])
                placed = True
                stats["placed"] += 1
                break
            if not placed:
                stats[f"no cell: {key}"] += 1
        if wanted_k:
            stats[f"SHORT {key}"] = len(wanted_k)
        print(f"  {key:20} {counts[key] - len(wanted_k)}/{counts[key]}  "
              f"k={plan[key]}  ({tried} seeds, {time.time() - t0:.0f}s)")
        sys.stdout.flush()

    commits = collections.Counter(i["commit"] for i in index)
    k_counts = collections.Counter(i["components"] for i in index)
    (out / "index.json").write_text(json.dumps({
        "n_items": len(index),
        "design": ("The twenty axis families and the 3x8 start-by-A "
                   "distribution of v2.4, plus a marginal target on components "
                   "after deleting the hypothesis. Sixty items, not grown."),
        "A_target": args.a_target,
        "A_bin_note": (
            "The bins describe the graph AS BUILT, before decoration. An item "
            "aims at a uniformly random point inside its bin rather than "
            "stopping at the first setting that enters it, because stopping "
            "at first entry left 22 of 60 within 0.005 of an edge. Not the "
            "centre: that makes the histogram spikier and this distribution "
            "is a rough pressure, not load-bearing."
            if args.a_target == "random_in_bin" else
            "An item stops at the first setting that enters its A bin."),
        "definitional_leak_range": list(leak) if leak else None,
        "definition_note": (
            "Every Definition is exactly logical: P(def | all parts hold) = 1 "
            "and P(def | a part fails) = 0 for And, the complement for Or. "
            "`leak` is the only probability a Definition carries and it is "
            "zero here. Alex: a definition doesn't have any probability of "
            "being true when it shouldn't be, or false when it should be."
            if leak == (0.0, 0.0) else
            "Definitions carry the library's default leak."),
        "max_weight_factor": args.max_weight_factor,
        "max_weight_bits": cap_bits,
        "weight_ceiling_note": (
            "No |weight| exceeds this, across causal edge weights, "
            "weight_when_gated and virtual-evidence channels alike. The "
            "ceiling exists for representability: nl-wrapper's top band is "
            "open-ended at 15.81 and up, so larger factors decorate "
            "identically and are not recoverable by a judge."
            if cap_bits is not None else
            "No ceiling was applied in this build."),
        "component_target": {str(k): v for k, v in K_TARGET.items()},
        "component_counts": {str(k): k_counts.get(k, 0) for k in sorted(K_TARGET)},
        "component_definition": (
            "Connected components of the causal and constitutive edge graph "
            "once the hypothesis is deleted. Gate links are NOT counted as "
            "connectors. Measured on all sixty v2.4 items the two readings "
            "agree exactly, so this records which one is meant rather than "
            "resting on their agreement."),
        "tightened_predicates": sorted(IN_ONE_COMPONENT) + sorted(PINNED_K),
        "satellite_nodes": SATELLITE,
        "slices": [list(x) for x in SLICES],
        "A_bins": [list(b) for b in BINS],
        "quota_per_slice": QUOTA,
        "family_counts": counts,
        "built_under": ", ".join(f"{n} items generated by probability-flow at {c}"
                                 for c, n in commits.most_common()),
        "provenance_matches_items": dict(commits),
        "build_stats": dict(stats),
        "items": index,
    }, indent=1), encoding="utf-8", newline="")
    print(f"\n{len(index)} items in {time.time() - t0:.0f}s")
    print(f"components: {dict(sorted(k_counts.items()))} against {K_TARGET}")
    print(f"unfilled cells: {({k: v for k, v in need_cell.items() if v}) or 'none'}")
    return 0 if len(index) == 60 else 1


if __name__ == "__main__":
    raise SystemExit(main())
