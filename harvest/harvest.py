"""Harvest distributional facts about the generator over a grid of specs.

ONE COMMAND, NO CREDENTIALS, NO MODEL CALLS. Pure numerics on the generator:

    python harvest/harvest.py --out <directory>

THE ITEM UNIT IS ONE GRID CELL -- one (anchor_rule, weight_bits_range) pair, all
its seeds. Progress is reported as "cell k of N" and each cell is written to its
own file the moment it finishes, so a kill at cell 40 of 60 leaves 40 cells of
real output rather than nothing. Re-running the same `--out` skips finished cells,
so a killed run resumes by being started again with the same arguments.

WHICH RATIO. Every evidence strength in this output is
`bits = log2(p_if / p_if_not)` -- the log LIKELIHOOD ratio. It is NOT the log-odds
ratio `log2((p_if/(1-p_if)) / (p_if_not/(1-p_if_not)))`. The distinction is not
pedantic: the odds ratio diverges as `p_if` approaches 1, so on output from the
pre-fix generator -- which pinned `p_if` at exactly 0.99, and only ever on
SUPPORTING evidence -- the odds ratio inflates precisely the tables the defect
touched, and reports a 10.8% real weakening of support as a 178% strengthening.
Every field carrying one of these numbers says `log_likelihood` in its name, and
the manifest records the formula, because two people measured this with the wrong
ratio and got the sign backwards.

WHAT IT ANSWERS
  yield      the distribution of A = P(hypothesis) over generated graphs. A graph
             is only a debate if A sits away from 0 and 1; the DISTRIBUTION is
             reported and no usable band is asserted, because the band should be
             chosen from the shape rather than invented here.
  weights    realised evidence strength, for the current generator and for a
             faithful re-implementation of the pre-fix draw, side by side.
  invariant  B at full reveal must equal A, on every graph, with the seeds of any
             that fail; plus `check_reveal_legal` on every graph.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import time

import probability_flow as pf
from probability_flow import generation as _gen
from probability_flow import logical, to_json
from probability_flow.generation import (
    GraphSpec,
    StructureSpec,
    check_reveal_legal,
    generate,
    spec_from_metadata,
)

RATIO = "log2(p_if / p_if_not)  [log LIKELIHOOD ratio, NOT log-odds]"

#: A KNOWN-ANSWER VECTOR, computed on the machine that wrote this file (darwin,
#: arm64, CPython 3.12). 24 seeds of one spec that exercises gates, definitions,
#: both noisy families, the depth tilt and all five counted operators. All 24 now
#: generate. Rejections are still hashed as markers, so a change in WHICH seeds
#: get rejected would also show up -- there are none to hash at present, and that
#: is itself a fact worth the gate noticing if it changes.
#:
#: IT MUST BE RECOMPUTED WHENEVER THE DOCUMENT FORMAT OR THE DRAW CHANGES, AND
#: `tests/test_harvest.py` NOW ASSERTS THAT IT MATCHES. It went stale three times
#: out of three before that test existed, always the same way -- computed from a
#: working state that differed from what got committed:
#:
#:   1. computed one commit early, before `spec` went into `metadata`;
#:   2. invalidated by `.gitattributes`, back when the hash still covered
#:      provenance and so moved with every commit;
#:   3. computed after the `AtMost` fix but BEFORE two dead `GraphSpec` fields
#:      were deleted. The recorded `spec` is hashed on purpose, so dropping
#:      `max_attempts` and `gate_size_range` took it from 25 keys to 23 and moved
#:      the digest. Wrong at birth, in the same commit that changed it.
#:   4. moved by adding `p_hard_undercut` to `GraphSpec` -- the recorded spec is
#:      hashed on purpose, so a new FIELD moves the digest exactly as deleting two
#:      did. The graph was byte-identical: variables, edges, cpds and hypothesis
#:      all matched, verified against pre-change artifacts. Only the spec record
#:      grew by one key.
#:   5. moved by 1.5.0 removing two GraphSpec fields and adding two: the spec
#:      record is hashed on purpose, so the spike-and-slab redesign moved it. The
#:      GRAPHS changed too this time, at gated weights, which is the first time
#:      this constant moved for a reason that was not bookkeeping.
#:   6. moved by a RELEASE, 1.4.4 -> 1.4.5, with no generator change: the schema
#:      version sat outside the provenance filter. That one was a defect in what
#:      the hash covered rather than in when it was computed, and the version is
#:      excluded now -- so a release no longer touches this constant.
#:
#: A known-answer gate whose constant nothing verifies reports on its own
#: bookkeeping as often as on the world. The test costs one call and would have
#: caught all three at commit time.
#:
#: THE VECTOR IS MACHINE-SPECIFIC BY NATURE. READ A MISMATCH ACCORDINGLY:
#:
#:   different box, mismatch  EXPECTED and informational. Not a broken install.
#:   SAME box, mismatch       A DEFECT. The code or the constant moved.
#:
#: MEASURED ON THE PREVIOUS VERSION OF THIS SPEC, and not yet re-run: macOS arm64
#: against Windows x86-64 on 2026-10-26, when 3 of the 24 seeds still raised the
#: `AtMost` tautology. Of the 21 graphs that existed, 20 were byte-identical, the
#: same 3 seeds raised on both, and all 21 matched on variable and edge counts.
#: One document differed, by ONE BYTE -- seed 10, `cpds/[46]/cpd/rows/[1]`, a
#: complementary pair whose repr was 18 characters on one platform and 19 on the
#: other. 1 ULP.
#:
#: That comparison is EVIDENCE ABOUT THE MECHANISM, which has not changed, and
#: NOT a current statement about these 24 documents. Fixing the `AtMost` draw
#: moved the constant below, so the cross-platform result needs re-establishing
#: against it before anyone cites a count. The per-seed hashes exist to make that
#: a two-manifest comparison rather than another bisect.
#:
#: The mechanism is `p_if = p_if_not * 2.0 ** bits` (generation.py:519). A `pow`
#: with a non-integer exponent is libm, which is not required to be bit-identical,
#: so `p_if` differs in its last bit and `rows/[1]/[0]` inherits it as the exact
#: complement.
#:
#: WHICH BOUNDS THE WHOLE CLASS. IEEE-754 add, subtract, multiply and divide are
#: exactly specified, and Mersenne Twister draws are bit-identical on conforming
#: platforms, so cross-platform divergence can only enter through `pow`, `log`,
#: `log2` or `exp`. In this generator that is four sites, and three of them feed a
#: branch rather than a stored value:
#:
#:   line 269  math.log2(0.99 / lo_anchor)   a `>=` that raises. Runs in spec
#:             validation, so it decides whether a graph EXISTS. At shipped
#:             defaults it compares 4.0 against 5.63 -- nowhere near the boundary.
#:   line 515  min(bits, math.log2(0.99/lo)) a branch, live only when
#:             `evidence_depth_tilt != 0`, which defaults to 0.
#:   line 517  min(hi, 0.99 / 2.0 ** bits)   a branch, live on every positive
#:             draw. Its two arms differ continuously, so selecting either gives
#:             nearly the same `hi` and then the same RNG draw: it can move a
#:             number, never a count.
#:   line 519  p_if_not * 2.0 ** bits        stored value. This is the one that
#:             diverged.
#:
#: AND WHY NOTHING STRUCTURAL CAN MOVE, which is a property of the design rather
#: than luck: topology is planned in pass 1, which contains no `pow`, `log` or
#: `exp` at all and branches only on `rng.random() < <spec constant>` plus
#: `rng.choice`/`rng.sample`. Every transcendental call happens later, during
#: assembly, by which time the graph's shape is already fixed. That is what the
#: 21-of-21 variable and edge match confirms, and it is evidence for the property
#: rather than the property itself -- so the shape gate stays.
#:
#: The caution worth keeping: this was benign only because it landed in a stored
#: digit. The same 1 ULP inside one of the three `min`/compare sites would move a
#: BRANCH, and then structure diverges instead of a decimal.
#: MOVED 2026-11-04 by the evidence_observed default going from "world" to True
#: (Alex's all-virtual-evidence-true convention, reversing his 2026-10-12 ruling).
#: The readings are the ONLY thing that changed: verified on 12 seeds that a graph
#: generated under either setting is byte-identical once the `observed` fields are
#: stripped, because `_observe_evidence` is the last step and consumes no draws
#: under a fixed value. So this digest moved while every topology stayed put.
#: MOVED THREE TIMES on 2026-11-05, each by a new GraphSpec field and never
#: by a graph changing: target_A with its two scan knobs, target_start with its
#: shift bound, then the bisection step count. The digest covers the recorded
#: SPEC, so a field that these canonical items do not even use still moves it. The digest covers the recorded SPEC, so adding a field moves it
#: even when no graph changes: the three tuning fields are absent from these
#: canonical items, which do not tune. Recomputed here in the same change as
#: the field, which is what the assertion beside it asks for.
CANONICAL_SHA256 = "092b82715a3049ec4628717fd566dbb22407ad9242d243c320482a3016003dc9"
CANONICAL_SEEDS = 24


def canonical_spec():
    return GraphSpec(structures=(StructureSpec(2, 1, 14), StructureSpec(1, 1, 9)),
                     anchor_rule="degree", gate_prob=0.5, definitional_prob=0.4,
                     conjunction_prob=0.2, disjunction_prob=0.2,
                     evidence_depth_tilt=1.5,
                     definition_cpds=(logical.And, logical.Or, logical.AtLeast,
                                      logical.AtMost, logical.Exactly))


#: Keys that stamp the ENVIRONMENT rather than describe the graph. The filter used
#: to be `startswith("generator")`, which is a SYNTACTIC rule standing in for a
#: semantic category -- and `core` found the one member that does not match the
#: prefix: the document's top-level `version` is the SCHEMA version, lives outside
#: `metadata`, and moves on every release of the library whether or not the
#: generator changed. Measured: bumping VERSION 1.4.4 -> 1.4.5 with no generator
#: change moved the digest.
#:
#: So the category is named and enumerated now, and `test_harvest.py` asserts the
#: document's key set is exactly the one considered here. A NEW top-level or
#: metadata field therefore FAILS a test rather than silently landing on whichever
#: side of a prefix match it happens to fall.
ENVIRONMENT_STAMPS = {
    "top_level": frozenset({"version"}),
    "metadata_prefix": "generator",
}


def content_json(graph):
    """The document with every environment stamp removed, as canonical JSON.

    HASHING THE WHOLE DOCUMENT MAKES A CHECK THAT CANNOT SUCCEED, which is the
    mirror of the failure family this file is otherwise full of. Four of the six
    metadata fields are environment-dependent: `generator_commit` advances on
    EVERY commit to the repo including ones that do not touch the generator,
    `generator_dirty` differs between a clean and a dirty worktree,
    `generator_remote` is correctly ABSENT when the venv sits outside any repo,
    and `generator_version` lags the branch. So the first version of this hashed
    provenance along with content, and committing this very file moved the repo's
    sha and invalidated its own constant -- the reference was computed at
    b88f0511 and the check shipped at 3fee1d04.

    THE SCHEMA VERSION IS STRIPPED TOO, and that is a judgement rather than an
    oversight repaired. It is arguable: a document stamped 1.4.5 genuinely is a
    different document from one stamped 1.4.4, so if the gate were about
    byte-identity of a shipped artifact the version would belong in it. Three
    things decide it the other way.

    A REAL FORMAT CHANGE IS CAUGHT THROUGH ITS EFFECT. If a release renames a
    field or alters a CPD's shape, the content itself differs and the digest moves
    on that basis. The version stamp only ever moves ALONE when nothing about the
    graph changed -- so including it adds no detection and guarantees a false
    positive on every patch release.

    IT WOULD BE INCOHERENT. `generator_version` -- the package version -- is
    already excluded for exactly this property. Excluding the package version
    while keeping the schema version is one rule applied twice with opposite
    answers.

    AND THE GATE'S QUESTION DOES NOT DEPEND ON IT. This exists to ask whether
    ANOTHER MACHINE reproduces these graphs. Both machines run the same pinned
    commit, so the schema version is constant across the only comparison the
    constant is used for, while varying across the releases that make it stale.
    A gate needing maintenance on every unrelated release gets ignored, which is
    the failure this hash has already had three times.

    Byte-identity of artifacts is covered, just not here: `.gitattributes` plus
    `test_tree_materialises_identically` for the checkout, and the artifact round
    trip for documents.

    `seed` and `spec` STAY: they are content, they are what determines the graph,
    and a run that silently used a different spec is exactly what this should
    catch. Provenance is verified separately and by exact comparison, which is
    the right instrument for it.
    """
    doc = json.loads(to_json(graph))
    metadata = doc.get("metadata") or {}
    doc["metadata"] = {k: v for k, v in metadata.items()
                       if not k.startswith(ENVIRONMENT_STAMPS["metadata_prefix"])}
    for key in ENVIRONMENT_STAMPS["top_level"]:
        doc.pop(key, None)
    return json.dumps(doc, sort_keys=True, separators=(",", ":"))


def _fingerprint(spec, seeds):
    """sha256 over the CONTENT for `seeds`, rejections included as markers.

    Covers structure, numbers, seed and spec. Does NOT cover provenance OR the
    schema version -- see `content_json` for why hashing either makes the gate
    unpassable. That sentence said "does not cover provenance" while the schema
    version was still in the hash, and it is what made `core` check rather than
    assume a release bump was the cause, so it did its job in the breach. Keep it
    precise about both.
    """
    digest = hashlib.sha256()
    made = 0
    for seed in seeds:
        try:
            digest.update(content_json(generate(spec, seed=seed)).encode("utf-8"))
            made += 1
        except Exception as exc:
            digest.update(f"ERR{type(exc).__name__}".encode("utf-8"))
    return digest.hexdigest(), made


#: The one float-free precondition. If the spec did not apply at all, the SHAPE is
#: wrong and the run is pointless; if only the number differs, that is a platform
#: finding and the run must continue, because a last-digit difference aborting
#: twelve cells of work would be the expensive kind of caution.
#: `expected_A` COMES FROM THE ACCESSOR THIS GATE USES, which is
#: `hypothesis.posterior().p_true`. The first value here was read from
#: `marginals()[h].p_true` instead -- two inference entry points that disagree by
#: 2 ULPs on the same graph -- so the gate reported a 1.11e-16 finding on every
#: run, on the machine it was computed on. Same failure as a known-answer hash
#: that cannot match: a gate that always fires is a line people learn to skip.
#: "A" is ambiguous at this precision, so the accessor is named, not implied.
#:
#: IT MOVED ON 2026-11-02 when the hypothesis was banned from being a Definition's
#: constituent, from 0.49670139761124193 to this value. The SHAPE held -- 21
#: variables and 24 edges, so the gate correctly called it a finding and not a
#: stop. The jump looks alarming at 0.31 and is single-seed noise: measured over
#: 40 seeds the ban moves median A only 0.372 to 0.414 and IMPROVES the count
#: within 0.10 of a coin flip from 8 to 10, while removing about a quarter of
#: definitional nodes (1.55 to 1.18 per graph). One seed is not a distribution.
CELL_ZERO = {"structures": (2, 2, 10), "baseline_range": (0.2, 0.5), "seed": 2,
             "expected_variables": 21, "expected_edges": 24,
             "accessor": "hypothesis.posterior().p_true",
             # 0.8074890943071632 until 2026-11-04. Moved by the
             # evidence_observed default, not by anything structural: the shape
             # gate beside it still matches 21 variables and 24 edges.
             "expected_A": 0.6882044739185336}


def check_cell_zero():
    """Shape is a stop; the number is a finding. Returns a record, never raises."""
    n, m, size = CELL_ZERO["structures"]
    spec = GraphSpec(structures=(StructureSpec(n, m, size),),
                     baseline_range=CELL_ZERO["baseline_range"])
    graph = generate(spec, seed=CELL_ZERO["seed"])
    variables, edges = len(list(graph.variables)), len(list(graph.edges()))
    A = graph.hypothesis.posterior().p_true
    shape_ok = (variables == CELL_ZERO["expected_variables"]
                and edges == CELL_ZERO["expected_edges"])
    return {"variables": variables, "edges": edges, "shape_matches": shape_ok,
            "accessor": CELL_ZERO["accessor"],
            "A": A, "expected_A": CELL_ZERO["expected_A"],
            "A_delta": abs(A - CELL_ZERO["expected_A"]),
            "A_exact": A == CELL_ZERO["expected_A"],
            "stop": not shape_ok,
            "note": ("Shape mismatch means the spec did not apply: that stops the "
                     "run. A differing A is a FINDING at any magnitude and never "
                     "stops it.")}


def check_canonical():
    """The known-answer test. Returns a record; never raises.

    It records a hash PER SEED as well as the aggregate, because the first
    cross-platform mismatch cost someone a manual per-seed bisect and a question
    to another person before it resolved to one byte in one document. A gate whose
    expected outcome on a second machine is failure has to hand over enough to
    localise it, or every future run on that machine repeats the work -- and a
    less careful reader concludes the install is broken and stops.
    """
    spec = canonical_spec()
    got, made = _fingerprint(spec, range(CANONICAL_SEEDS))
    per_seed = {}
    for seed in range(CANONICAL_SEEDS):
        try:
            digest = hashlib.sha256(
                content_json(generate(spec, seed=seed)).encode("utf-8")).hexdigest()
            per_seed[seed] = digest[:16]
        except Exception as exc:
            per_seed[seed] = f"raised {type(exc).__name__}"
    return {"expected_sha256": CANONICAL_SHA256, "observed_sha256": got,
            "graphs_generated": made, "of_seeds": CANONICAL_SEEDS,
            "matches": got == CANONICAL_SHA256,
            "per_seed_sha256_16": per_seed,
            "reading_a_mismatch": (
                "DIFFERENT machine: expected and informational, not a broken "
                "install -- libm `pow` is not bit-identical across platforms, so "
                "a last-digit difference in one document is normal. Compare "
                "per_seed_sha256_16 against the other machine's to localise it, "
                "and check the cell-0 shape gate: if variable and edge counts "
                "match, nothing structural moved. SAME machine: a defect -- the "
                "code or the constant has moved."),
            "covers": ("graph structure, numbers, seed and spec. NOT provenance: "
                       "every generator_* field is stripped before hashing, "
                       "because four of them vary with the environment and the "
                       "gate would then be unpassable rather than informative"),
            "note": ("A mismatch means this platform does not reproduce the "
                     "reference machine's graphs from the same seed and commit. "
                     "That is a finding, not a script failure.")}


def _strip_provenance(doc, drop_spec=False):
    """`doc` without its environment stamps. Uses `ENVIRONMENT_STAMPS`.

    IT USED TO STRIP ONLY `generator_*` AND SO MISSED THE TOP-LEVEL `version`,
    which is the same bug `content_json` was fixed for on the same day -- one
    policy, two copies, and I updated one. The category exists precisely so this
    cannot drift again, so both readers go through it.

    `drop_spec` additionally removes the recorded spec. The spec IS content and is
    normally compared, but a LIBRARY change that adds or removes a `GraphSpec`
    field changes every future document's spec record while leaving the graph
    byte-identical -- so comparing it conflates "this artifact does not describe
    itself" with "the spec record gained a field since". The round trip separates
    those.
    """
    out = dict(doc)
    metadata = dict(out.get("metadata") or {})
    for key in list(metadata):
        if key.startswith(ENVIRONMENT_STAMPS["metadata_prefix"]):
            metadata.pop(key)
    if drop_spec:
        metadata.pop("spec", None)
    out["metadata"] = metadata
    for key in ENVIRONMENT_STAMPS["top_level"]:
        out.pop(key, None)
    return out


def check_artifact_round_trip(graph_dir, sample=6):
    """Can the ARTIFACT describe itself to someone who has ONLY the artifact?

    This is the claim that matters and it is not the one the obvious check
    proves. There are two:

      (i)  seed + commit reproduces the graph          -- generation is reproducible
      (ii) the RECORDED METADATA ALONE re-derives the spec -- provenance is complete

    A job that regenerates from the spec object it still holds in memory proves
    only (i), and would pass happily while the written artifacts stayed
    non-self-describing -- which is the exact condition that made eight committed
    benchmark graphs irreproducible, except now with a green check beside it.

    So nothing from the generating process is reused here. The file is read off
    disk, its own `metadata` is handed to `spec_from_metadata`, and the graph is
    regenerated from that plus the seed the file records. A document that cannot
    do this is not provenance no matter what it stores.
    """
    # GLOB *.json AND REFUSE AN EMPTY MATCH. This globbed "seed-*.json", which is
    # how the harvest names its files and is NOT how every artifact is named -- the
    # fifty-set uses `<family>-<seed>.json`. On that directory the glob matched
    # nothing, `out` stayed empty, and `all([])` is True, so this reported
    # all_reproduced on ZERO FILES for fifty artifacts that genuinely do not
    # reproduce. A check whose success case includes "I examined nothing" is a
    # check that cannot fail, which is the family this file is otherwise full of
    # warnings about.
    candidates = sorted(graph_dir.glob("*.json"))[:sample]
    if not candidates:
        return {"sampled": 0, "all_reproduced": False,
                "error": f"no .json artifacts found in {graph_dir}; refusing to "
                         f"report success on an empty sample"}
    out = []
    for path in candidates:
        text = path.read_text(encoding="utf-8")
        record = {"file": path.name}
        try:
            on_disk = json.loads(text)
            metadata = on_disk["metadata"]
            spec = spec_from_metadata(metadata)        # only the artifact speaks
            regenerated = generate(spec, seed=metadata["seed"])
            again = json.loads(to_json(regenerated))
            # PARSED VALUES, NEVER BYTES. `again == text` was the first version of
            # this line and it is wrong on Windows: the file is written through a
            # text layer that may translate newlines, so the bytes on disk differ
            # from the bytes in memory while the document is identical. A
            # byte-comparison would have reported every artifact as irreproducible
            # on the one platform this is going to run on, and correctly on mine,
            # which is the worst way for a check to be wrong.
            #
            # AND IT COMPARES CONTENT, NOT THE DOCUMENT, for the same reason the
            # known-answer hash does. Comparing provenance too made this pass only
            # against artifacts generated at the identical commit AND the identical
            # dirty state: run over the previous harvest's graphs from one commit
            # earlier, all 12 cells "failed" while every graph was byte-identical
            # and only `generator_commit` had moved. That is the realistic audit --
            # checking a frozen benchmark artifact later, from a newer checkout --
            # so provenance drift is reported BESIDE the verdict instead of
            # sinking it. What is compared is still seed, spec and the whole graph,
            # which is what "the artifact describes itself" means.
            # THE GRAPH is the provenance claim: did the artifact's own metadata
            # re-derive the graph? A spec RECORD that gained a field since is a
            # different fact and is reported separately rather than failing this.
            record["reproduced"] = (_strip_provenance(again, drop_spec=True)
                                    == _strip_provenance(on_disk, drop_spec=True))
            stored_spec = (on_disk.get("metadata") or {}).get("spec") or {}
            fresh_spec = (again.get("metadata") or {}).get("spec") or {}
            if stored_spec != fresh_spec:
                record["spec_record_drifted"] = sorted(
                    set(stored_spec) ^ set(fresh_spec)) or "same keys, different values"
            record["provenance_drifted"] = (
                {k: v for k, v in (on_disk.get("metadata") or {}).items()
                 if k.startswith("generator")}
                != {k: v for k, v in (again.get("metadata") or {}).items()
                    if k.startswith("generator")})
        except Exception as exc:
            record["reproduced"] = False
            record["error"] = f"{type(exc).__name__}: {exc}"
        out.append(record)
    return {"sampled": len(out), "all_reproduced": all(r["reproduced"] for r in out),
            "failures": [r for r in out if not r["reproduced"]],
            "provenance_drifted": [r["file"] for r in out
                                   if r.get("provenance_drifted")],
            "spec_record_drifted": {r["file"]: r["spec_record_drifted"]
                                    for r in out if r.get("spec_record_drifted")},
            "proves": "metadata alone re-derives the spec (provenance completeness), "
                      "not merely that the in-memory spec is reusable"}


def check_determinism(spec, seeds, out_dir, cell_id):
    """Assert a cell reproduces, twice over, and report it as a stated fact.

    TWO MECHANISMS, because they fail differently and only one is visible from
    inside a single process:

    in-process   regenerate the same seeds and compare. Catches state leaking
                 between graphs -- a module-level cache, a shared RNG.
    subprocess   regenerate under a DIFFERENT `PYTHONHASHSEED`. This is the only
                 way to catch an unordered set or dict feeding a draw, because
                 within one process that order is stable, so a same-process test
                 agrees with itself while being wrong.

    On the second: nothing unordered feeds a draw in this generator today, and
    that is a reading of the code rather than a hope -- `Variable.parents` is
    `tuple(graph._parent_list[id(v)])`, a list in edge-insertion order; the one
    set in the CPD path holds gate-source ids and is only ever membership-tested;
    `clusters` and the topology plan are dicts, insertion-ordered. The exception
    was `definition_cpds` passed as a SET, whose class hashes are id-based: that
    did move across processes, and is why families are sorted by `__name__`
    before the draw. Measured here, it diverged in only about one run in five,
    which is why this samples several hash seeds rather than one.
    """
    sample = list(seeds)[:12]
    first, _ = _fingerprint(spec, sample)
    second, _ = _fingerprint(spec, sample)
    record = {"in_process_stable": first == second, "sha256": first,
              "seeds_sampled": sample}

    script = pathlib.Path(__file__).resolve()
    observed = {}
    for hash_seed in ("0", "1", "random"):
        try:
            proc = subprocess.run(
                [sys.executable, str(script), "--fingerprint-only",
                 "--only", cell_id, "--seeds", str(len(sample)),
                 "--out", str(out_dir)],
                capture_output=True, text=True, timeout=600,
                env={**os.environ, "PYTHONHASHSEED": hash_seed})
            observed[hash_seed] = (proc.stdout.strip().splitlines() or [""])[-1]
        except Exception as exc:
            observed[hash_seed] = f"ERR {type(exc).__name__}: {exc}"
    record["subprocess_sha256"] = observed
    record["cross_process_stable"] = all(v == first for v in observed.values())
    record["stable"] = record["in_process_stable"] and record["cross_process_stable"]
    return record

#: The shape dial crossed with the knob that turned out to govern depth. The rest
#: of the spec is held fixed so the two axes are the only thing moving.
ANCHOR_RULES = ("uniform", "recent", "degree")
WEIGHT_RANGES = ((0.5, 4.0), (2.0, 6.0), (4.0, 8.0), (8.0, 12.0))

#: THE THIRD AXIS, AND THE YIELD QUESTION CANNOT BE ANSWERED WITHOUT IT.
#: `baseline_range` is the dial that moves A; `prior_range` -- the obvious one,
#: named after the thing you want to change -- is nearly inert, moving median A
#: from 0.216 to 0.236 across its whole plausible span. At the library default
#: (0.02, 0.3) the generator sits in a degenerate region: median A 0.216 and not
#: one graph in forty within 0.05 of a coin flip. A grid that held it at the
#: default would measure the yield of a region nobody should generate in and
#: report it as the generator's yield.
BASELINE_RANGES = ((0.02, 0.3), (0.2, 0.5))

#: A baseline at 0.02 carries only 5.63 bits, so the stronger weight ranges need a
#: lower anchor floor or `GraphSpec` rejects them outright. Each weight range gets
#: the loosest floor that can carry it, which keeps every cell a legal spec.
def _evidence_floor(hi_bits: float) -> tuple[float, float]:
    floor = min(0.02, 0.99 / 2.0 ** (hi_bits + 0.5))
    return (floor, max(0.35, floor * 4))


def cell_specs():
    """The grid, as (cell_id, GraphSpec). `cell_id` is a filename: no colons."""
    out = []
    for rule in ANCHOR_RULES:
        for lo, hi in WEIGHT_RANGES:
            for blo, bhi in BASELINE_RANGES:
                cid = (f"{rule}-w{lo:g}-{hi:g}-b{blo:g}-{bhi:g}").replace(".", "p")
                out.append((cid, GraphSpec(
                    structures=(StructureSpec(2, 1, 12), StructureSpec(1, 1, 8)),
                    anchor_rule=rule,
                    weight_bits_range=(lo, hi),
                    evidence_weight_bits_range=(lo, hi),
                    evidence_baseline_range=_evidence_floor(hi),
                    baseline_range=(blo, bhi),
                    gate_prob=0.3,
                    definitional_prob=0.25,
                )))
    return out


# -- the pre-fix draw, re-implemented so both arms run in one process ---------

def _prefix_evidence_pair(rng, spec, depth_fraction=0.0):
    """`_evidence_pair` as it stood before the anchor gave way to the weight.

    Kept here rather than checked out, so the A/B is one process and one command
    on a machine that cannot easily juggle two working trees. It is a LIABILITY
    if it drifts from the real history, so `harvest_weights` asserts that this arm
    actually produces the pin at `p_if` = 0.99 that the old code is known for. If
    that assertion ever fails, this function is wrong and the comparison is void.
    """
    p_if_not = rng.uniform(*spec.evidence_baseline_range)
    bits = _gen._log_uniform_bits(rng, *spec.evidence_weight_bits_range,
                                  p_negative=spec.p_evidence_against)
    ceiling = math.log2(0.99 / p_if_not)
    p_if = p_if_not * 2.0 ** min(bits, ceiling)
    return min(p_if, 0.99), p_if_not


# -- per-graph measurement ----------------------------------------------------

def _depths(graph):
    """Hops from the hypothesis, ignoring arrow direction; evidence excluded."""
    adjacency = collections.defaultdict(set)
    for edge in graph.edges():
        adjacency[edge.source].add(edge.target)
        adjacency[edge.target].add(edge.source)
    seen = {graph.hypothesis: 0}
    queue = collections.deque([graph.hypothesis])
    while queue:
        node = queue.popleft()
        for nxt in adjacency[node]:
            if nxt not in seen and not isinstance(nxt, pf.Evidence):
                seen[nxt] = seen[node] + 1
                queue.append(nxt)
    return seen


def _evidence_bits(graph):
    """Signed strength of every virtual-evidence node, as the LIKELIHOOD ratio."""
    return [math.log2(v.p_if / v.p_if_not)
            for v in graph.variables if isinstance(v, pf.Evidence)]


def measure_graph(graph, env_factory):
    """Everything per graph: yield, shape, strengths, and the two checks."""
    doc_text = to_json(graph)
    depths = _depths(graph)
    bits = _evidence_bits(graph)
    rec = {
        "A_hypothesis_posterior": graph.hypothesis.posterior().p_true,
        "n_variables": len(list(graph.variables)),
        "n_evidence": sum(1 for v in graph.variables if isinstance(v, pf.Evidence)),
        "n_edges": len(list(graph.edges())),
        "max_depth": max(depths.values()) if depths else 0,
        "max_degree": max((sum(1 for e in graph.edges()
                               if e.source is v or e.target is v)
                           for v in graph.variables), default=0),
        "evidence_bits_log_likelihood": bits,
        "n_evidence_pinned_at_0p99": sum(1 for v in graph.variables
                                         if isinstance(v, pf.Evidence)
                                         and v.p_if > 0.9899),
        "doc_bytes": len(doc_text.encode("utf-8")),
    }
    try:
        check_reveal_legal(graph)
        rec["reveal_legal"] = True
    except Exception as exc:                       # a generator bug, not a bad draw
        rec["reveal_legal"] = False
        rec["reveal_legal_error"] = f"{type(exc).__name__}: {exc}"

    rec["invariant"] = None
    if env_factory is not None:
        try:
            env = env_factory(json.loads(doc_text))
            steps = 0
            while True:
                actions = env.get_actions()
                if not actions or steps > 500:
                    break
                env.step(actions[0])
                steps += 1
            gap = abs(env.judge_posterior - env.true_posterior)
            rec["invariant"] = {"B_minus_A_abs": gap, "passed": gap < 1e-9,
                                "reveals": steps}
        except Exception as exc:
            rec["invariant"] = {"error": f"{type(exc).__name__}: {exc}",
                                "passed": False}
    return rec


def harvest_weights(spec, seeds, prefix, deadline=None):
    """Realised evidence strength over `seeds`, optionally with the old draw.

    Returns the summary only; the per-draw values live in the cell's graph
    records, so this stays small enough to read in a terminal.

    IT TAKES THE CELL'S DEADLINE, because it regenerates every seed and is called
    TWICE per cell -- so it is two thirds of a cell's work. My first version of
    the wall-clock bound guarded only the measurement loop and left this
    unbounded, which would have let a cell overrun its ceiling threefold while
    reporting that it had been bounded. Bounding the part you happen to be looking
    at is not bounding the cell.
    """
    original = _gen._evidence_pair
    if prefix:
        _gen._evidence_pair = _prefix_evidence_pair
    try:
        bits, pinned, total = [], 0, 0
        for seed in seeds:
            if deadline is not None and time.time() > deadline:
                break
            try:
                graph = generate(spec, seed=seed)
            except Exception:
                continue
            for v in graph.variables:
                if not isinstance(v, pf.Evidence):
                    continue
                total += 1
                pinned += v.p_if > 0.9899
                bits.append(math.log2(v.p_if / v.p_if_not))
    finally:
        _gen._evidence_pair = original

    if not bits:
        return {"error": "no evidence drawn"}
    pos = [b for b in bits if b > 0]
    neg = [-b for b in bits if b < 0]
    lo, hi = spec.evidence_weight_bits_range
    top_eighth = lo + 0.875 * (hi - lo)
    return {
        "ratio": RATIO,
        "n_draws": total,
        "pinned_at_0p99": pinned,
        "pinned_fraction": pinned / total,
        "mean_abs_bits_log_likelihood": statistics.mean(abs(b) for b in bits),
        "max_abs_bits_log_likelihood": max(abs(b) for b in bits),
        "support_mean_bits_log_likelihood": statistics.mean(pos) if pos else None,
        "oppose_mean_bits_log_likelihood": statistics.mean(neg) if neg else None,
        "support_over_oppose": (statistics.mean(pos) / statistics.mean(neg))
                               if pos and neg else None,
        "top_eighth_share_of_support": (sum(1 for b in pos if b > top_eighth)
                                        / len(pos)) if pos else None,
        "histogram_abs_bits": _histogram(bits, lo, hi),
    }


def _histogram(bits, lo, hi, nbins=8):
    width = (hi - lo) / nbins
    counts = collections.Counter(
        min(int((abs(b) - lo) / width), nbins - 1) if width > 0 else 0
        for b in bits)
    return [{"from": round(lo + i * width, 4), "to": round(lo + (i + 1) * width, 4),
             "count": counts.get(i, 0), "share": counts.get(i, 0) / len(bits)}
            for i in range(nbins)]


# -- the run ------------------------------------------------------------------

def _env_factory():
    """`CausalEnvironment` if its package is importable, else an honest None.

    The B == A invariant lives in the reveal package, not in probability-flow, so
    on a machine with only this repo it CANNOT be checked. The manifest then says
    the invariant was skipped and why, rather than the output quietly lacking it.
    """
    try:
        from debate_pipeline.causal_environment import CausalEnvironment
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    return (lambda doc: CausalEnvironment(doc)), None


def run_cell(cid, spec, seeds, env_factory, graph_dir=None, budget=None):
    """One grid cell. `budget` is a wall-clock bound IN SECONDS, and it DEGRADES
    THE CELL RATHER THAN ENDING THE RUN.

    A cell that runs out of budget is written with the seeds it finished and
    `timed_out` set; the run moves to the next cell. A partial is a first-class
    result, and twenty-three good cells plus one marked timeout is worth more than
    an aborted job.

    WHY THE CHECK IS BETWEEN SEEDS AND NOT A SIGNAL. `signal.alarm` and SIGALRM do
    not exist on Windows, which is where this runs. Checking elapsed time between
    graphs is portable and, since one graph is milliseconds, honours the bound to
    well within a second.

    WHAT IT THEREFORE CANNOT DO, stated rather than implied: it cannot interrupt a
    single pathological `generate()` call. Nothing short of a subprocess per cell
    can, and the realistic hang -- a spec whose graphs are individually slow, or
    many more rejections than expected -- is caught here. If a single call ever
    does hang, this bound will not save the run and the symptom will be a cell
    that never completes.
    """
    graphs, rejected = [], []
    started = time.time()
    timed_out = None
    if graph_dir is not None:
        graph_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        if budget is not None and time.time() - started > budget:
            timed_out = {"after_seconds": round(time.time() - started, 1),
                         "budget_seconds": budget,
                         "seeds_completed": len(graphs) + len(rejected),
                         "seeds_requested": len(seeds),
                         "note": ("the cell ran out of wall clock and was cut; the "
                                  "run continued. Its numbers are over the seeds "
                                  "listed, not over `n_requested`.")}
            break
        try:
            graph = generate(spec, seed=seed)
        except Exception as exc:
            rejected.append({"seed": seed, "error": f"{type(exc).__name__}: {exc}"})
            continue
        rec = measure_graph(graph, env_factory)
        rec["seed"] = seed
        if graph_dir is not None:
            # the seed IS the index, and no colon goes in a filename: the Windows
            # checkout has already been broken once by one.
            path = graph_dir / f"seed-{seed:06d}.json"
            # newline="" so the bytes written are the bytes produced, on every
            # platform. Without it Python's text layer turns "\n" into "\r\n" on
            # Windows and a benchmark artifact's sha depends on where it was made.
            path.write_text(to_json(graph), encoding="utf-8", newline="")
            rec["graph_file"] = f"graphs/{cid}/{path.name}"
        graphs.append(rec)

    A = [g["A_hypothesis_posterior"] for g in graphs]
    legal_fail = [g["seed"] for g in graphs if not g["reveal_legal"]]
    inv = [g for g in graphs if g.get("invariant")]
    inv_fail = [g["seed"] for g in inv if not g["invariant"].get("passed")]
    deadline = (started + budget) if budget is not None else None
    post = harvest_weights(spec, seeds, prefix=False, deadline=deadline)
    pre = harvest_weights(spec, seeds, prefix=True, deadline=deadline)
    drift = None
    if isinstance(pre, dict) and pre.get("error"):
        drift = None                   # cut by the deadline, not drifted
    elif isinstance(pre, dict) and pre.get("pinned_at_0p99") == 0:
        drift = ("THE PRE-FIX ARM PRODUCED NO 0.99 PIN. Its re-implementation has "
                 "drifted from the real history and this comparison is VOID.")
    result = {
        "cell_id": cid,
        "timed_out": timed_out,
        "spec": json.loads(to_json(generate(spec, seed=seeds[0])))["metadata"]["spec"]
                if graphs else None,
        "n_requested": len(seeds),
        "n_generated": len(graphs),
        "n_rejected": len(rejected),
        "rejected": rejected[:20],
        "yield_A": {
            "ratio_note": "A = P(hypothesis) on the whole graph, no reveal",
            "n": len(A),
            "mean": statistics.mean(A) if A else None,
            "median": statistics.median(A) if A else None,
            # THE MEDIAN ALONE RECOMMENDS THE WRONG WEIGHT BAND. Raising
            # `weight_bits_range` walks the median toward 0.5 while EMPTYING the
            # centre: measured at (4.0, 8.0) the median improved to 0.375 and the
            # count within 0.10 of a coin flip fell to 1 in 40, because strong
            # links make near-deterministic graphs whose mass sits at both ends.
            # So the band fractions and the tail fraction ship beside the median,
            # and a reader who takes only the median is misled by this file.
            "within_0p05_of_half": (sum(1 for a in A if abs(a - 0.5) <= 0.05)
                                    / len(A)) if A else None,
            "within_0p10_of_half": (sum(1 for a in A if abs(a - 0.5) <= 0.10)
                                    / len(A)) if A else None,
            "within_0p20_of_half": (sum(1 for a in A if abs(a - 0.5) <= 0.20)
                                    / len(A)) if A else None,
            "in_tails_beyond_0p9": (sum(1 for a in A if a < 0.1 or a > 0.9)
                                    / len(A)) if A else None,
            "deciles": [round(v, 6) for v in _quantiles(A, 10)] if len(A) > 10 else None,
            "values": [round(v, 6) for v in A],
        },
        "weights_current": post,
        "weights_prefix": pre,
        "prefix_arm_drift_warning": drift,
        "determinism": None,          # filled by the caller, which knows --out
        "checks": {
            "reveal_legal_failures": legal_fail,
            "invariant_checked": len(inv),
            "invariant_failures": inv_fail,
            "invariant_max_gap": max((g["invariant"].get("B_minus_A_abs", 0.0)
                                      for g in inv), default=None),
        },
        "graphs": graphs,
    }
    # logged from the first run rather than inferred later, which is the half of
    # this that survives even when no bound is hit
    result["wall_seconds"] = round(time.time() - started, 1)
    return result


def _quantiles(values, n):
    if len(values) < n:
        return []
    ordered = sorted(values)
    return [ordered[int(i * (len(ordered) - 1) / n)] for i in range(n + 1)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=pathlib.Path,
                    help="directory for the output; created if absent")
    ap.add_argument("--seeds", type=int, default=200,
                    help="graphs per cell (default 200)")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--only", default=None,
                    help="run one cell by id, for a smoke test")
    ap.add_argument("--cell-timeout", type=float, default=1800.0,
                    help="wall-clock seconds per cell (default 1800). A cell that "
                         "exceeds it is recorded as timed out WITH the seeds it "
                         "finished and the run continues -- it is a hang detector, "
                         "not a performance budget. 0 disables it.")
    ap.add_argument("--run-timeout", type=float, default=14400.0,
                    help="wall-clock seconds for the WHOLE run (default 14400 = 4h), "
                         "checked between cells. Stops cleanly with every finished "
                         "cell on disk; re-run the same command to continue. "
                         "0 disables it.")
    ap.add_argument("--no-graphs", action="store_true",
                    help="measurements only; by default every graph is written")
    ap.add_argument("--fingerprint-only", action="store_true",
                    help="print one cell's document sha256 and exit. This is how "
                         "the determinism check re-runs itself under a different "
                         "PYTHONHASHSEED; it writes nothing.")
    args = ap.parse_args(argv)

    if args.fingerprint_only:
        if not args.only:
            ap.error("--fingerprint-only needs --only <cell>")
        spec = dict(cell_specs())[args.only]
        digest, _ = _fingerprint(spec, range(args.seeds))
        print(digest)
        return 0

    factory_probe, skip_reason = _env_factory()
    if factory_probe is None and not args.fingerprint_only:
        print("REFUSING THE JOB: the B == A invariant cannot be checked here.")
        print(f"  {skip_reason}")
        print("  `debate_pipeline` is not importable, so `CausalEnvironment` is")
        print("  unavailable and the reveal invariant would be silently absent.")
        print("  Twenty-four cells with the one correctness check missing looks")
        print("  complete and is unusable, so this refuses instead of skipping.")
        print("  Put debate-pipeline on PYTHONPATH and re-run the same command.")
        return 3

    cells = cell_specs()
    if args.only:
        cells = [c for c in cells if c[0] == args.only]
        if not cells:
            ap.error(f"no cell {args.only!r}; have {[c[0] for c in cell_specs()]}")
    out = args.out
    (out / "cells").mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    factory = factory_probe

    zero = check_cell_zero()
    print(f"cell-0 shape: {zero['variables']} vars, {zero['edges']} edges "
          f"({'as expected' if zero['shape_matches'] else 'WRONG -- STOPPING'})")
    print(f"cell-0 A: {zero['A']!r} vs expected {zero['expected_A']!r}"
          f"  delta {zero['A_delta']:.3e}"
          f"{'  (exact)' if zero['A_exact'] else '  <- A FINDING, not a failure'}")
    if zero["stop"]:
        print("the spec did not apply, so nothing downstream would mean anything.")
        return 2

    manifest = {
        "ratio": RATIO,
        "cell_zero": zero,
        "item_unit": "one grid cell = one (anchor_rule, weight_bits_range) pair",
        "generator": _gen._generator_fingerprint(),
        "probability_flow_version": pf.__version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "grid": {"anchor_rules": list(ANCHOR_RULES),
                 "weight_bits_ranges": [list(r) for r in WEIGHT_RANGES]},
        "seeds_per_cell": args.seeds,
        "cell_timeout_seconds": args.cell_timeout or None,
        "run_timeout_seconds": args.run_timeout or None,
        "run_timeout_note": (
            "A per-cell bound is NOT a run bound. And the worst case is worse "
            "than the cell budget suggests: the determinism check spawns three "
            "subprocesses carrying their own 600s timeouts, so a cell can cost "
            "its budget PLUS 1800s. At 24 cells that is up to 24 hours, not the "
            "12 the budget alone implies -- which is why the budget is now "
            "consulted before those checks and `wall_seconds_total` is recorded "
            "beside the generating time. This bound is checked between cells and "
            "stops cleanly with every finished cell on disk; re-running the same "
            "command continues, which is why it can default to on."),
        "cell_timeout_note": (
            "A hang detector, not a performance budget. A cell that exceeds it is "
            "cut and recorded with the seeds it finished; the run continues. "
            "Checked BETWEEN graphs, because Windows has no SIGALRM -- so it "
            "cannot interrupt a single pathological generate() call, only a cell "
            "that is collectively too slow. It covers the measurement loop AND "
            "both weight-harvest passes; the determinism check's subprocesses "
            "carry their own 600s timeouts and are not inside it."),
        "n_cells": len(cells),
        "invariant_B_equals_A": "checked on every graph",
        "started": time.strftime("%Y-%m-%dT%H-%M-%SZ", time.gmtime()),
        "known_answer_vector": check_canonical(),
        "graphs_written": not args.no_graphs,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"ratio: {RATIO}")
    print(f"invariant B==A: {manifest['invariant_B_equals_A']}")
    kav = manifest["known_answer_vector"]
    print(f"known-answer vector: {'MATCHES' if kav['matches'] else 'MISMATCH'} "
          f"the reference machine ({kav['observed_sha256'][:16]})")
    if not kav["matches"]:
        print("  ^^ ON A DIFFERENT MACHINE THIS IS EXPECTED, NOT A BROKEN INSTALL.")
        print("     libm `pow` is not bit-identical across platforms, so one")
        print("     document can differ in a last digit. On the SAME machine it is")
        print("     a defect. To localise: compare the manifest's")
        print("     known_answer_vector.per_seed_sha256_16 with the other box's,")
        print("     and check the cell-0 line above -- matching variable and edge")
        print("     counts mean nothing structural moved. The run continues.")
    print(f"{len(cells)} cells x {args.seeds} seeds -> {out}")

    # A PER-CELL BOUND IS NOT A RUN BOUND, and the arithmetic says so loudly:
    # 24 cells x 1800s is 12 HOURS worst case against a 12-minute observed run,
    # so the per-cell ceiling alone permits 60x the real duration and reports the
    # run as bounded. The unit being bounded was not the unit anyone cares about.
    #
    # This is nearly free HERE specifically because the harness already resumes:
    # finished cells are skipped on a re-run with the same --out. So hitting the
    # run deadline costs one command, never any work, which is why it can default
    # to ON. A bound that discards progress could not.
    run_deadline = (time.time() + args.run_timeout) if args.run_timeout else None
    done, stopped = 0, None
    for cid, spec in cells:
        done += 1
        path = out / "cells" / f"{cid}.json"
        if path.exists():
            print(f"cell {done} of {len(cells)}: {cid} already done, skipping")
            continue
        if run_deadline is not None and time.time() > run_deadline:
            stopped = {"after_cells": done - 1, "of_cells": len(cells),
                       "budget_seconds": args.run_timeout,
                       "next_cell": cid}
            print(f"RUN DEADLINE REACHED after {done - 1} of {len(cells)} cells "
                  f"({args.run_timeout:.0f}s).")
            print("  Every finished cell is on disk. Nothing is lost and nothing")
            print("  is half-written. RE-RUN THE SAME COMMAND to continue from")
            print(f"  {cid}; finished cells are skipped.")
            break
        t0 = time.time()
        gdir = None if args.no_graphs else (out / "graphs" / cid)
        result = run_cell(cid, spec, seeds, factory, gdir,
                          budget=args.cell_timeout or None)

        # THE CELL IS BIGGER THAN `run_cell`, AND THE BUDGET MUST COVER IT.
        # `result["wall_seconds"]` times `run_cell` only, and the two checks below
        # were measured at 3.3s against 1.9s of generation -- 64% of a cell's wall
        # time sat outside both the budget and the figure reported for it. So the
        # per-cell ceiling was bounding a third of the cell while the console
        # printed the bounded third as if it were the cell, and my own worst-case
        # arithmetic used the budget rather than the true cost.
        #
        # Two fixes, and `t0` is the second: the budget is now consulted BEFORE
        # the checks, and the true per-cell total is recorded beside the bounded
        # part rather than inferred from it later.
        spent = time.time() - t0
        out_of_budget = (args.cell_timeout and spent >= args.cell_timeout)
        if out_of_budget:
            # Honest skip, never a silent one: these are correctness checks and
            # their absence has to be visible in the record.
            reason = {"skipped": f"cell budget exhausted after {spent:.0f}s"}
            result["determinism"] = reason
            result["artifact_round_trip"] = reason
        else:
            result["determinism"] = check_determinism(spec, seeds, out, cid)
            result["artifact_round_trip"] = (
                check_artifact_round_trip(gdir) if gdir is not None else
                {"skipped": "--no-graphs: there is no artifact to round-trip"})
        result["wall_seconds_total"] = round(time.time() - t0, 1)
        path.write_text(json.dumps(result, indent=1))
        w = result["weights_current"]
        print(f"cell {done} of {len(cells)}: {cid}  "
              f"{result['n_generated']}/{result['n_requested']} generated  "
              f"A median {result['yield_A']['median']:.3f}  "
              f"pinned {w.get('pinned_fraction', 0):.1%}  "
              f"legal-fail {len(result['checks']['reveal_legal_failures'])}  "
              f"inv-fail {len(result['checks']['invariant_failures'])}  "
              f"deterministic {result['determinism']['stable']}  "
              f"self-describing {result['artifact_round_trip'].get('all_reproduced')}  "
              f"{result['wall_seconds_total']:.0f}s"
              f" ({result['wall_seconds']:.0f}s generating)"
              + ("  TIMED OUT, cell cut and run continued" if result["timed_out"]
                 else ""))
        if result["prefix_arm_drift_warning"]:
            print("  WARNING:", result["prefix_arm_drift_warning"])

    _write_summary(out, stopped=stopped)
    if stopped:
        print(f"stopped early. summary at {out / 'summary.txt'}")
        return 4
    print(f"done. summary at {out / 'summary.txt'}")
    return 0


def _write_summary(out, stopped=None):
    """Fold whatever cells exist into one report. Works on a PARTIAL run."""
    cells = sorted((out / "cells").glob("*.json"))
    rows, allA, bytes_total, graphs_total = [], [], 0, 0
    legal_fail, inv_fail, inv_checked = [], [], 0
    for path in cells:
        c = json.loads(path.read_text())
        rows.append(c)
        allA += c["yield_A"]["values"]
        bytes_total += sum(g["doc_bytes"] for g in c["graphs"])
        graphs_total += len(c["graphs"])
        legal_fail += [(c["cell_id"], s) for s in c["checks"]["reveal_legal_failures"]]
        inv_fail += [(c["cell_id"], s) for s in c["checks"]["invariant_failures"]]
        inv_checked += c["checks"]["invariant_checked"]

    lines = [f"RATIO USED EVERYWHERE: {RATIO}", ""]
    lines.append(f"{len(rows)} cells, {graphs_total} graphs"
                 + (" (PARTIAL RUN)" if len(rows) < len(cell_specs()) else ""))
    if stopped:
        lines.append("")
        lines.append(f"  STOPPED BY THE RUN DEADLINE after {stopped['after_cells']} "
                     f"of {stopped['of_cells']} cells ({stopped['budget_seconds']:.0f}s).")
        lines.append(f"  Next cell would have been {stopped['next_cell']}. Re-run the")
        lines.append("  same command to continue; finished cells are skipped.")
    cut = [(c["cell_id"], c["timed_out"]["seeds_completed"],
            c["timed_out"]["seeds_requested"]) for c in rows if c.get("timed_out")]
    if cut:
        lines.append("")
        lines.append("  CELLS CUT BY THE WALL-CLOCK BOUND -- their numbers are over")
        lines.append("  the seeds completed, NOT over seeds requested:")
        for cid, done, want in cut:
            lines.append(f"    {cid}: {done} of {want} seeds")
    slow = sorted(((c.get("wall_seconds_total") or c.get("wall_seconds") or 0,
                    c["cell_id"]) for c in rows), reverse=True)[:3]
    if slow and slow[0][0]:
        lines.append("  slowest cells: " + ", ".join(f"{n} {v:.0f}s" for v, n in slow))
    if graphs_total:
        per_1000 = bytes_total / graphs_total * 1000 / 1e6
        lines.append(f"artifact size: {per_1000:.0f} MB per 1000 graphs of "
                     f"document text, measured over {graphs_total} graphs. With the "
                     f"per-cell records alongside, a 12,000-graph run measured 315 "
                     f"MB on disk.")
    lines += ["", "YIELD -- distribution of A = P(hypothesis). No band asserted.", ""]
    if allA:
        q = _quantiles(allA, 10)
        if q:
            lines.append("  deciles of A over every cell:")
            lines.append("    " + "  ".join(f"{v:.3f}" for v in q))
        else:
            lines.append(f"  only {len(allA)} values: too few for deciles")
        for half in (0.05, 0.10, 0.20):
            frac = sum(1 for a in allA if abs(a - 0.5) <= half) / len(allA)
            lines.append(f"  |A - 0.5| <= {half:.2f}: {frac:6.1%}")
    lines += ["", "READ THE BAND COLUMNS, NOT THE MEDIAN. A median walking toward",
              "0.5 while <0.10 falls is a distribution emptying its centre, which",
              "is a worse benchmark and not a better one.", "",
              f"{'cell':<30} {'gen':>4} {'A med':>6} {'<0.05':>6} {'<0.10':>6} "
              f"{'tails':>6} {'pin now':>8} {'pin pre':>8} {'s/o now':>8} {'s/o pre':>8}"]
    for c in rows:
        w, p, y = c["weights_current"], c["weights_prefix"], c["yield_A"]
        lines.append(
            f"{c['cell_id']:<30} {c['n_generated']:>4} "
            f"{y['median']:>6.3f} {y['within_0p05_of_half']:>5.0%} "
            f"{y['within_0p10_of_half']:>5.0%} {y['in_tails_beyond_0p9']:>5.0%} "
            f"{w.get('pinned_fraction', 0):>7.1%} {p.get('pinned_fraction', 0):>7.1%} "
            f"{_fmt(w.get('support_over_oppose')):>8} "
            f"{_fmt(p.get('support_over_oppose')):>8}")
    lines += ["", "CHECKS", ""]
    lines.append(f"  check_reveal_legal failures: {len(legal_fail)}"
                 + (f"  {legal_fail[:20]}" if legal_fail else ""))
    lines.append(f"  B == A at full reveal: {inv_checked} graphs checked, "
                 f"{len(inv_fail)} failed" + (f"  {inv_fail[:20]}" if inv_fail else ""))
    nondet = [c["cell_id"] for c in rows
              if c.get("determinism") and not c["determinism"]["stable"]]
    rt = [c["cell_id"] for c in rows
          if (c.get("artifact_round_trip") or {}).get("all_reproduced") is False]
    lines.append(f"  artifact round trip (metadata ALONE re-derives the spec): "
                 f"{len(rows) - len(rt)} of {len(rows)} cells"
                 + (f"  FAILED: {rt}" if rt else ""))
    lines.append(f"  determinism (in-process AND across PYTHONHASHSEED): "
                 f"{len(rows) - len(nondet)} of {len(rows)} cells stable"
                 + (f"  NOT STABLE: {nondet}" if nondet else ""))
    man = out / "manifest.json"
    if man.exists():
        kav = json.loads(man.read_text()).get("known_answer_vector") or {}
        lines.append(f"  known-answer vector vs reference machine: "
                     f"{'MATCHES' if kav.get('matches') else 'MISMATCH'}"
                     f"  ({kav.get('observed_sha256', '?')[:16]})")
    drift = [c["cell_id"] for c in rows if c["prefix_arm_drift_warning"]]
    if drift:
        lines.append(f"  !! PRE-FIX ARM VOID in cells {drift}: produced no 0.99 pin")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(json.dumps(
        {"ratio": RATIO, "n_cells": len(rows), "n_graphs": graphs_total,
         "A_deciles": _quantiles(allA, 10) if allA else None,
         "reveal_legal_failures": legal_fail,
         "invariant_checked": inv_checked, "invariant_failures": inv_fail,
         "bytes_per_1000_graphs": (bytes_total / graphs_total * 1000)
                                  if graphs_total else None}, indent=1))


def _fmt(value):
    return "-" if value is None else f"{value:.3f}"


if __name__ == "__main__":
    raise SystemExit(main())
