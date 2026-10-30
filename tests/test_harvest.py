"""`harvest/harvest.py` gates a benchmark run, and nothing tested it.

488 lines deciding what a long unattended job reports, with a suite that never
imported them. The headline test here is
`test_the_shipped_constant_matches_what_the_code_produces`: the known-answer
constant went stale THREE TIMES OUT OF THREE before this file existed, always the
same way -- computed from a working state that differed from what got committed.
One call asserts it, at commit time, for free.

`harvest/` is not a package and is deliberately not importable as one: it is a
research instrument that must not ship in the wheel. It is loaded here by path.
"""

import importlib.util
import json
import pathlib
import subprocess
import sys

import pytest

import probability_flow as pf

HARVEST_PATH = pathlib.Path(__file__).resolve().parent.parent / "harvest" / "harvest.py"


def _load():
    spec = importlib.util.spec_from_file_location("_harvest_under_test", HARVEST_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


h = _load()


def _requires_invariant():
    """Skip when `debate_pipeline` is absent.

    These tests drive `main()`, which REFUSES the job (exit 3) when the B == A
    invariant cannot be checked -- by design. So without that package every
    assertion about an exit code or a written manifest fails, and the failure is
    the refusal working rather than the thing under test breaking.

    I shipped them red on main because I ran them with PYTHONPATH pointing at
    debate-pipeline and never once without it. Every other seat's full-suite run
    went red, which is the same cost as a lint error on main.
    """
    factory, reason = h._env_factory()
    if factory is None:
        pytest.skip(f"needs debate_pipeline for the B==A invariant: {reason}")


# -- the one that would have caught all three -------------------------------


def test_the_shipped_constant_matches_what_the_code_produces():
    """THE DELIVERABLE. A known-answer gate whose constant nothing verifies
    reports on its own bookkeeping as often as on the world.

    Every previous staleness had an innocent cause -- a commit landing between
    computing and committing, a field deleted afterwards, a format change -- and
    that is exactly why a human checking carefully does not catch it.
    """
    got, made = h._fingerprint(h.canonical_spec(), range(h.CANONICAL_SEEDS))
    assert got == h.CANONICAL_SHA256, (
        f"CANONICAL_SHA256 is {h.CANONICAL_SHA256} but this code produces {got}. "
        "Recompute and commit it IN THE SAME CHANGE as whatever moved it."
    )
    assert made == h.CANONICAL_SEEDS, (
        f"{made} of {h.CANONICAL_SEEDS} canonical seeds generated; the docstring's "
        "count is part of the record and must be updated with it"
    )


def test_cell_zero_expectations_match_the_accessor_they_name():
    """The same failure in the other gate: its A came from `marginals()`, which
    disagrees with `posterior()` by 2 ULPs, so it reported a finding forever."""
    record = h.check_cell_zero()
    assert record["accessor"] == "hypothesis.posterior().p_true"
    assert record["shape_matches"], (record["variables"], record["edges"])
    assert record["A_exact"], (
        f"cell-0 A is {record['A']!r} against an expected {record['expected_A']!r}; "
        "on the machine the constant was computed on this must be exact, or the "
        "gate fires on every run and people learn to skip the line"
    )
    assert record["stop"] is False


# -- the hash must cover content and nothing else ----------------------------


def test_content_json_strips_every_provenance_field():
    graph = pf.generation.generate(
        pf.generation.GraphSpec(
            structures=(pf.generation.StructureSpec(2, 1, 10),)), seed=3)
    content = json.loads(h.content_json(graph))
    assert "generator" not in json.dumps(content), (
        "a provenance field survived into the hashed content; the gate becomes "
        "unpassable on any other commit, dirty state or install mode"
    )
    # ... and keeps what determines the graph
    assert content["metadata"]["seed"] == 3
    assert content["metadata"]["spec"]["structures"] == [{"n": 2, "m": 1, "size": 10}]


def test_the_recorded_spec_is_hashed_so_a_field_change_moves_the_digest():
    """Not a defect -- the reason instance 3 happened, asserted so it is a known
    property rather than a surprise. Deleting a GraphSpec field changes the
    recorded spec, and the recorded spec is content."""
    graph = pf.generation.generate(
        pf.generation.GraphSpec(
            structures=(pf.generation.StructureSpec(1, 1, 8),)), seed=1)
    recorded = json.loads(h.content_json(graph))["metadata"]["spec"]
    import dataclasses
    assert set(recorded) == {f.name for f in
                             dataclasses.fields(pf.generation.GraphSpec)}


def test_a_fingerprint_is_stable_within_a_process():
    spec = h.canonical_spec()
    first, _ = h._fingerprint(spec, range(6))
    second, _ = h._fingerprint(spec, range(6))
    assert first == second


# -- the grid ---------------------------------------------------------------


def test_the_grid_is_the_declared_size_and_every_cell_is_legal():
    cells = h.cell_specs()
    assert len(cells) == len(h.ANCHOR_RULES) * len(h.WEIGHT_RANGES) * len(
        h.BASELINE_RANGES) == 24
    for cid, spec in cells:
        assert spec.evidence_weight_bits_range[1] < 5.63 or (
            spec.evidence_baseline_range[0] < 0.99 / 2 ** spec.evidence_weight_bits_range[1]
        ), f"{cid} would be rejected by GraphSpec's feasibility check"


def test_cell_ids_are_unique_and_safe_as_filenames():
    """They become filenames on a Windows box, where a colon aborted a checkout
    once already."""
    ids = [cid for cid, _ in h.cell_specs()]
    assert len(set(ids)) == len(ids)
    for cid in ids:
        assert not set(cid) & set(':*?"<>|/\\'), cid


# -- the round trip must be able to fail ------------------------------------


def test_the_round_trip_rejects_an_artifact_that_cannot_describe_itself(tmp_path):
    """A spec-less artifact is the shape of every benchmark graph we hold."""
    graph = pf.generation.generate(
        pf.generation.GraphSpec(
            structures=(pf.generation.StructureSpec(1, 1, 8),)), seed=2)
    doc = json.loads(pf.to_json(graph))

    good = tmp_path / "good"
    good.mkdir()
    (good / "seed-000002.json").write_text(pf.to_json(graph), newline="")
    assert h.check_artifact_round_trip(good, sample=1)["all_reproduced"]

    stripped = tmp_path / "stripped"
    stripped.mkdir()
    doc["metadata"].pop("spec")
    (stripped / "seed-000002.json").write_text(json.dumps(doc), newline="")
    result = h.check_artifact_round_trip(stripped, sample=1)
    assert not result["all_reproduced"]
    assert "records no spec" in result["failures"][0]["error"]


def test_the_round_trip_tolerates_provenance_drift_but_not_content_drift(tmp_path):
    """Checking a frozen artifact later, from a newer checkout, is the realistic
    audit. Comparing provenance made it fail 12 of 12 cells while every graph was
    byte-identical and only `generator_commit` had moved."""
    graph = pf.generation.generate(
        pf.generation.GraphSpec(
            structures=(pf.generation.StructureSpec(1, 1, 8),)), seed=4)
    doc = json.loads(pf.to_json(graph))
    doc["metadata"]["generator_commit"] = "0" * 40
    doc["metadata"]["generator_remote"] = "https://example.invalid/elsewhere.git"

    where = tmp_path / "drifted"
    where.mkdir()
    (where / "seed-000004.json").write_text(json.dumps(doc), newline="")
    result = h.check_artifact_round_trip(where, sample=1)
    assert result["all_reproduced"], "provenance drift must not sink the verdict"
    assert result["provenance_drifted"] == ["seed-000004.json"], "...but must be reported"


# -- the entry point ---------------------------------------------------------


def test_it_refuses_rather_than_skipping_when_the_invariant_cannot_run(tmp_path):
    """24 cells with the one correctness check silently absent looks complete and
    is unusable."""
    out = subprocess.run(
        [sys.executable, str(HARVEST_PATH), "--out", str(tmp_path / "o"),
         "--seeds", "2", "--only", h.cell_specs()[0][0]],
        capture_output=True, text=True,
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(HARVEST_PATH.parent.parent)})
    if "REFUSING" not in out.stdout:
        pytest.skip("debate_pipeline is importable in the subprocess; nothing to refuse")
    assert out.returncode == 3
    assert not (tmp_path / "o" / "cells").exists(), "a refusal must write nothing"


# -- the hash must be invariant to everything that is not the graph ----------


def test_bumping_the_schema_version_does_not_move_the_fingerprint():
    """THE ONE THAT MAKES THE TREADMILL IMPOSSIBLE RATHER THAN VISIBLE.

    The top-level `version` is the SCHEMA version. It sat outside the
    `generator*` filter and so moved the digest on every release: 1.4.4 -> 1.4.5
    changed it with no generator change at all.

    Why that mattered more than one stale constant. Keep the version in the hash
    and a red gate means "the generator changed, OR somebody cut a release" --
    and since the release is nine times in ten the cause, the habitual response
    is to recompute the constant. **The habitual fix silently discards the case
    the gate exists to catch.** `test_the_shipped_constant_matches...` catches a
    constant that has ALREADY gone stale; this one stops it being introduced.
    """
    import probability_flow.serialize as serialize

    real = serialize.VERSION
    try:
        before, _ = h._fingerprint(h.canonical_spec(), range(8))
        serialize.VERSION = "99.99.99"
        after, _ = h._fingerprint(h.canonical_spec(), range(8))
    finally:
        serialize.VERSION = real
    assert before == after, (
        "a release bump moved the known-answer digest, so every release will "
        "make the constant stale and train everyone to recompute instead of to "
        "read the gate"
    )


def test_the_document_has_no_key_this_file_has_not_considered():
    """The structural fix for how the version got missed.

    The filter was `startswith("generator")` -- a SYNTACTIC rule standing in for
    the semantic category "stamps the environment, not the graph". The schema
    version is a member of that category that does not match the prefix, so it
    was never excluded and nobody reading the filter could tell.

    So the key sets are pinned. A NEW top-level or metadata field now FAILS here
    and forces someone to decide which side it belongs on, instead of landing on
    whichever side a prefix match happens to put it.
    """
    graph = pf.generation.generate(
        pf.generation.GraphSpec(
            structures=(pf.generation.StructureSpec(2, 1, 10),)), seed=1)
    doc = json.loads(pf.to_json(graph))

    assert set(doc) == {"cpds", "edges", "format", "hypothesis", "metadata",
                        "name", "produced_by", "variables", "version"}, (
        f"document top-level keys changed to {sorted(doc)}; decide whether the "
        "new one describes the GRAPH (hash it) or stamps the ENVIRONMENT (add it "
        "to ENVIRONMENT_STAMPS), then update this test"
    )
    assert set(doc["metadata"]) <= {"seed", "spec", "generator",
                                    "generator_version", "generator_commit",
                                    "generator_remote", "generator_dirty"}, (
        f"new metadata key in {sorted(doc['metadata'])}; same decision"
    )
    # and the stamps really are excluded, by category rather than by spelling
    content = json.loads(h.content_json(graph))
    for key in h.ENVIRONMENT_STAMPS["top_level"]:
        assert key not in content, f"{key} survived into the hashed content"
    assert not [k for k in content.get("metadata", {})
                if k.startswith(h.ENVIRONMENT_STAMPS["metadata_prefix"])]
    # ... while everything that describes the graph survived
    assert {"cpds", "edges", "variables", "hypothesis"} <= set(content)
    assert {"seed", "spec"} <= set(content["metadata"])


# -- the wall-clock bound must be watched firing ----------------------------


def test_a_cell_that_runs_out_of_budget_is_CUT_not_an_abort(tmp_path):
    """A hang detector nobody has watched fire is this week's own lesson.

    The manager settled a 30-minute per-cell ceiling as a protocol requirement
    and I shipped the harness without it: `t0 = time.time()` MEASURED elapsed
    time and printed it while bounding nothing. Invisible because the dispatched
    run took 12 minutes in total and never approached it.

    A partial is a first-class result, so the bound must DEGRADE the cell and let
    the run continue -- twenty-three good cells plus one marked timeout beats an
    aborted job.
    """
    cid, spec = h.cell_specs()[0]
    seeds = list(range(60))
    result = h.run_cell(cid, spec, seeds, None, graph_dir=tmp_path, budget=0.25)

    assert result["timed_out"], "the bound did not fire on a 0.25s budget"
    assert result["timed_out"]["seeds_requested"] == 60
    assert 0 < result["timed_out"]["seeds_completed"] < 60, (
        "a cut cell must keep the seeds it finished, not none and not all"
    )
    # the run would continue: this returned normally rather than raising
    assert result["n_generated"] == len(result["graphs"])
    assert result["wall_seconds"] is not None


def test_the_budget_covers_the_whole_cell_not_only_the_measurement_loop():
    """My first version guarded the measurement loop and left both weight-harvest
    passes unbounded -- and each regenerates every seed, so they are two thirds of
    a cell's work. A cell could have overrun its ceiling threefold while
    reporting that it had been bounded. Bounding the part you are looking at is
    not bounding the cell."""
    import inspect

    source = inspect.getsource(h.harvest_weights)
    assert "deadline" in inspect.signature(h.harvest_weights).parameters, (
        "harvest_weights must take the cell's deadline; it regenerates every seed "
        "and is called twice per cell"
    )
    assert "time.time() > deadline" in source

    # and run_cell must actually pass it
    assert "deadline=deadline" in inspect.getsource(h.run_cell)


def test_a_cut_prefix_arm_is_not_reported_as_drift(tmp_path):
    """The pre-fix arm's self-check asserts it still produces the 0.99 pin, and
    declares the comparison VOID if it does not. A cell cut before that arm drew
    anything would otherwise report a drift that never happened -- a timeout
    wearing a correctness failure's name."""
    cid, spec = h.cell_specs()[0]
    result = h.run_cell(cid, spec, list(range(60)), None, graph_dir=tmp_path,
                        budget=0.25)
    assert result["timed_out"]
    assert result["prefix_arm_drift_warning"] is None


def test_the_bound_is_off_the_critical_path_by_default():
    """1800s is a hang detector, not a performance budget: a normal cell must not
    come near it. Measured cells run 2-5s at these seed counts."""
    cid, spec = h.cell_specs()[0]
    import time as _t

    start = _t.time()
    result = h.run_cell(cid, spec, list(range(8)), None, budget=1800.0)
    assert result["timed_out"] is None
    assert _t.time() - start < 60, "a normal cell is nowhere near the ceiling"


def test_the_run_deadline_fires_and_stops_cleanly_with_work_on_disk(tmp_path):
    """A PER-ITEM BOUND IS NOT A RUN BOUND. 24 cells x 1800s is 12 HOURS worst
    case against a 12-minute observed run -- so the per-cell ceiling alone permits
    60x the real duration and reports the run as bounded. The unit being bounded
    was not the unit anyone cares about.

    Made to fire and asserted, because a bound can be present but INERT -- the
    constant read, the comparison written, and still never effective. That rung is
    invisible to a grep, since every artefact a working bound would produce is
    there.
    """
    _requires_invariant()
    out = tmp_path / "o"
    code = h.main(["--out", str(out), "--seeds", "2", "--run-timeout", "0.001"])

    assert code == 4, "a run stopped by its deadline must not report success"
    summary = (out / "summary.txt").read_text()
    assert "STOPPED BY THE RUN DEADLINE" in summary
    assert "Re-run the" in summary, "it must say how to continue"
    # nothing half-written: the manifest exists and no cell is corrupt
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["run_timeout_seconds"] == 0.001
    for cell in (out / "cells").glob("*.json"):
        json.loads(cell.read_text())          # parses, so it was written whole


def test_the_run_is_resumable_which_is_what_makes_the_deadline_free(tmp_path):
    """The deadline can default to ON only because stopping costs one command and
    never any work. If finished cells were not skipped, a run bound would discard
    progress and would be the wrong design."""
    _requires_invariant()
    out = tmp_path / "o"
    one = h.cell_specs()[0][0]
    assert h.main(["--out", str(out), "--seeds", "2", "--only", one]) == 0
    first = (out / "cells" / f"{one}.json").read_text()

    # second pass over the same --out must skip, not redo
    assert h.main(["--out", str(out), "--seeds", "2", "--only", one]) == 0
    assert (out / "cells" / f"{one}.json").read_text() == first


def test_both_bounds_are_recorded_so_a_reader_can_tell_what_was_enforced(tmp_path):
    """An artifact must say which bounds were in force. A manifest LACKING the
    field means the run predates the bound, which is the honest signal for the two
    runs already completed without one."""
    _requires_invariant()
    out = tmp_path / "o"
    h.main(["--out", str(out), "--seeds", "2", "--only", h.cell_specs()[0][0]])
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["cell_timeout_seconds"] == 1800.0
    assert manifest["run_timeout_seconds"] == 14400.0
    assert "NOT a run bound" in manifest["run_timeout_note"]


def test_the_round_trip_refuses_to_report_success_on_an_empty_sample(tmp_path):
    """`all([])` is True, and that made this check unable to fail.

    It globbed `seed-*.json`, which is how the harvest names its files and is NOT
    how every artifact is named. Pointed at a directory of `<family>-<seed>.json`
    it matched nothing, `out` stayed empty, and it reported all_reproduced over
    ZERO FILES -- for fifty artifacts that genuinely did not reproduce, which is
    how a real regression stayed invisible.

    A success case that includes "I examined nothing" is not a success case.
    """
    empty = tmp_path / "empty"
    empty.mkdir()
    result = h.check_artifact_round_trip(empty, sample=10)
    assert result["sampled"] == 0
    assert result["all_reproduced"] is False, "an empty sample must not pass"
    assert "refusing" in result["error"]


def test_the_round_trip_finds_artifacts_whatever_they_are_named(tmp_path):
    """The bug was the FILENAME PATTERN, so the fix has to be tested on a name
    the harvest would never produce."""
    from probability_flow import to_json

    graph = pf.generation.generate(
        pf.generation.GraphSpec(
            structures=(pf.generation.StructureSpec(1, 1, 8),)), seed=2)
    for name in ("seed-000002.json", "some-family-1234.json"):
        where = tmp_path / name.replace(".json", "")
        where.mkdir()
        (where / name).write_text(to_json(graph), newline="")
        result = h.check_artifact_round_trip(where, sample=1)
        assert result["sampled"] == 1, f"{name} was not found"
        assert result["all_reproduced"], name
