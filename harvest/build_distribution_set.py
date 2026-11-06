"""Build the distribution set: the axis families AND a target spread of A.

    python harvest/build_distribution_set.py

Sixty items as three start slices of twenty, each spread 1:2:3:4:4:3:2:1 over
eight A bins, while every axis family still gets its planned count. Three
independent controls make that possible: H's own number sets the start, the
strength of the virtual evidence sets A without touching the start, and the
family predicate is untouched by either.

GREEDY TWICE, and that is the whole performance story. A draw is offered the A
bin nearest where it already lands, and the start strip nearest where it
already starts. Offering strips in index order instead took the build from 53
seconds to 447, because a strip is twenty times narrower than a slice and late
in a slice most draws fail every remaining one in turn. Greedy brings it to
159.

THE BINS ARE CLIPPED TO THE ACCEPTANCE BAND. The spec's inner edges are 0.45
and 0.55 and the band excludes 0.4482 to 0.5518, so the two overlap in a sliver
0.0018 wide and a tuner aiming at the bin can land inside the band. One item
did, at 0.2981 bits against a limit of 0.3.

THIS FILE WAS A SCRATCH SCRIPT until 2026-11-06, which meant the set it built
could not be rebuilt by anyone else. That is the same defect as a figure script
reading a session scratchpad, and it is committed here for the same reason.
"""
import collections
import json
import os
import pathlib
import shutil
import sys
import time

sys.path.insert(0, "/Users/alexroman/projects/debate_research/probability-flow-v1/harvest")
sys.path.insert(0, "/Users/alexroman/projects/debate_research/debate-pipeline")
import build_diversity_set as B
import shapes

from probability_flow import reveal, to_json
from probability_flow.generation import GenerationError, GraphSpec, generate

_DEFAULT_OUT = ("/Users/alexroman/projects/debate_research/agents"
                "/state/generation/benchmark-1-v2.4")
OUT = pathlib.Path(os.environ.get("DIST_OUT", _DEFAULT_OUT))
# COMPUTED, not typed. These were 0.3667 and 0.6333, which made slice 1
# narrower than the other two by 3.3e-5 so "three equal bands" was not quite
# true of the construction. The error is immaterial to any item's placement and
# it cost a reconciliation anyway: two people measured the same items against
# lattices defined on rounded and on exact bounds and got 3.6e-6 and 1.2e-4,
# a factor of thirty five, with neither measurement wrong.
#
# A boundary that a reader will recompute must be computed here too, or the two
# disagree in the last digits and the disagreement looks like drift.
_START_LO, _START_HI = 0.10, 0.90
SLICES = [(_START_LO + k * (_START_HI - _START_LO) / 3,
           _START_LO + (k + 1) * (_START_HI - _START_LO) / 3) for k in range(3)]
EDGES = [0.10, 0.1875, 0.275, 0.3625, 0.45, 0.55, 0.6375, 0.725, 0.8125, 0.90]
_RAW = [(EDGES[i], EDGES[i+1]) for i in (0, 1, 2, 3, 5, 6, 7, 8)]
# CLIPPED TO THE ACCEPTANCE BAND. The spec's inner bin edges are 0.45 and 0.55;
# the band excludes 0.4482 to 0.5518. So the two overlap in a sliver 0.0018 wide
# at each inner edge, and a tuner aiming at the BIN can land inside the BAND.
# One item did, at |logit2| = 0.2981 against a limit of 0.3. The band is the
# older and harder constraint, so the bins give way to it.
_LO = 1 / (1 + 2 ** B.BAND_BITS[0])
_HI = 1 / (1 + 2 ** -B.BAND_BITS[0])
BINS = [(lo, min(hi, _LO)) if hi <= 0.5 else (max(lo, _HI), hi)
        for lo, hi in _RAW]
QUOTA = [1, 2, 3, 4, 4, 3, 2, 1]
FAMS = B.FAMILIES + [B.UNTARGETED]
Env = B._env()

# 60 items over 20 families: each family's v2.2 count, scaled to 60.

def main():
    """Run the build. BEHIND A GUARD, because without one `import
    build_distribution_set` starts a 159-second build: I hit that importing it
    to check a constant, which is also what anyone writing a test would do.
    The sibling builder has had a guard all along."""
    # TOPS UP THE SMALLEST FAMILIES until the set reaches 60. It looked more
    # considered than it is: there was a proportional-scaling expression here
    # whose result was computed and then thrown away, so the loop has always
    # just incremented whichever family currently has fewest. Removed rather
    # than kept, because a reader would reasonably assume the arithmetic
    # mattered. A `total` holding the before-count went the same way: it was
    # for a report that never got written.
    counts = {f["key"]: f["n"] for f in FAMS}
    while sum(counts.values()) < 60:
        counts[min(counts, key=lambda x: counts[x])] += 1
    need_cell = {(s, b): QUOTA[b] for s in range(3) for b in range(8)}
    # PER-ITEM SUB-INTERVALS. Twenty items a slice, so the slice is cut into twenty
    # equal strips and each item is given one. Uniform-in-x becomes a TARGET in the
    # same way the A marginal is, rather than something hoped for from a tuner that
    # was never asked for it. The old per-slice target let the tuner stop at the
    # slice's lower edge: mean position 0.19 across v2.3, 6 of 60 in the upper half
    # against 30 for a uniform spread.
    SUBS = {s: [(SLICES[s][0] + k * (SLICES[s][1] - SLICES[s][0]) / 20,
                 SLICES[s][0] + (k + 1) * (SLICES[s][1] - SLICES[s][0]) / 20)
                for k in range(20)] for s in range(3)}
    free_sub = {s: list(range(20)) for s in range(3)}
    need_fam = dict(counts)
    print(f"families {len(need_fam)}, items {sum(need_fam.values())}, "
          f"cells {sum(need_cell.values())}")
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "graphs").mkdir(parents=True)
    by_key = {f["key"]: f for f in FAMS}
    items, stats = [], collections.Counter()
    t0 = time.time()

    def start_of(g):
        h = g.by_id("n0")
        return float(reveal.induce(g, revealed={h}).by_id(h.id).posterior())

    for key in sorted(need_fam, key=lambda k: -({"definitional-heavy": 9,
                                                 "gated-heavy": 8}.get(k, 0))):
        fam = by_key[key]
        seed, tried = 11000, 0
        while need_fam[key] and tried < 3000:
            tried += 1
            s = seed
            seed += 1
            wanted = [c for c, n in need_cell.items() if n]
            if not wanted:
                break
            try:
                g = generate(GraphSpec(**{**B.BASE, **fam["spec"]}), seed=s)
            except GenerationError:
                continue
            placed = False
            for (sl, b) in sorted(wanted, key=lambda c: -need_cell[c]):
                stats["attempts"] += 1
                if not free_sub[sl]:
                    continue
                # GREEDY BY REACHABILITY, not in index order. Offering strips in
                # order made a draw fail every remaining one late in a slice, and
                # took the build from 53 seconds to 447. The A bins were always
                # cheap because the builder picks the nearest bin a draw can reach,
                # so the strips get the same treatment: nearest to where this draw
                # already starts, first.
                got = None
                here = start_of(g)
                for k in sorted(free_sub[sl],
                                key=lambda j: abs(sum(SUBS[sl][j]) / 2 - here)):
                    try:
                        g = generate(GraphSpec(**{**B.BASE, **fam["spec"]},
                                               target_start=SUBS[sl][k],
                                               target_A=BINS[b]), seed=s)
                    except GenerationError:
                        continue
                    got = k
                    break
                if got is None:
                    continue
                f = shapes.facts(g)
                if fam["test"] is not None and not fam["test"](f):
                    break
                if f["n_variables"] < B.MIN_REAL_NODES:
                    break
                if set(f["cpd_families"]) - B.ALLOWED_CPDS:
                    break
                doc = json.loads(to_json(g))
                gap = B._invariant(doc, Env)
                if gap is not None and gap > 1e-9:
                    stats["invariant refused"] += 1
                    break
                st = start_of(g)
                name = f"{key}-s{sl}b{b}-{s}"
                (OUT / "graphs" / f"{name}.json").write_text(
                    json.dumps(doc, indent=1), encoding="utf-8", newline="")
                need_cell[(sl, b)] -= 1
                need_fam[key] -= 1
                free_sub[sl].remove(got)
                items.append(dict(item=name, family=key, seed=s, slice=sl, bin=b,
                                  start=st, A=f["A_hypothesis_posterior"],
                                  target_start=list(SUBS[sl][got]),
                                  slice_bounds=list(SLICES[sl]), sub=got,
                                  target_A=list(BINS[b]),
                                  invariant_B_equals_A=(gap is not None and gap <= 1e-9),
                                  n_variables=f["n_variables"],
                                  commit=doc["metadata"]["generator_commit"]))
                placed = True
                stats["placed"] += 1
                break
            if not placed:
                stats[f"no cell: {key}"] += 1
        if need_fam[key]:
            stats[f"SHORT {key}"] = need_fam[key]
        print(f"  {key:20} {counts[key] - need_fam[key]}/{counts[key]}  "
              f"({tried} seeds, {time.time()-t0:.0f}s)")

    commits = collections.Counter(i["commit"] for i in items)
    (OUT / "index.json").write_text(json.dumps({
        "n_items": len(items),
        "design": ("The twenty axis families of v2.2 AND the 3x8 distribution. The "
                   "quota is set-level: all items together fill 1:2:3:4:4:3:2:1 in "
                   "each of three start slices."),
        "slices": [list(x) for x in SLICES], "A_bins": [list(b) for b in BINS],
        "quota_per_slice": QUOTA,
        "family_counts": counts,
        "tuning": ("H's own number sets the start slice, a baseline when H has "
                   "causes and a prior when it has none; virtual evidence strength "
                   "sets the A bin without moving the start. Both inside "
                   "generate(), deterministic, recorded in the spec."),
        "built_under": ", ".join(f"{n} items generated by probability-flow at {c}"
                                 for c, n in commits.most_common()),
        "provenance_matches_items": dict(commits),
        "build_stats": dict(stats),
        "items": items,
    }, indent=1), encoding="utf-8", newline="")
    print(f"\n{len(items)} items in {time.time()-t0:.0f}s")
    print(f"unfilled cells: { {k: v for k, v in need_cell.items() if v} or 'none'}")
    print(f"short families: { {k: v for k, v in need_fam.items() if v} or 'none'}")


if __name__ == "__main__":
    main()
