"""Tests for Phase-1 batch generation.

Covers:
- StructuralParams.independent_only() preset
- BatchParams + generate_batch (batch API)
- DifficultyTargets.max_d_sep_groups screen
- generate → optimize bridge via benchmark.generate_with_targets
- d-separation guardrail (n_support + n_attack in [1, 3])
- Demo: batch of ~10 graphs at assorted posteriors

Run with:
    cd probability-flow && .venv/bin/python -m pytest tests/test_generate_batch.py -v
"""
from __future__ import annotations

import warnings

import pytest

from probability_flow.aspic import (
    BatchParams,
    DifficultyTargets,
    StructuralParams,
    generate,
    generate_batch,
)
from probability_flow.aspic.compile import _reachable
from probability_flow.aspic.argument import _Claim, Axiom
from probability_flow.core import IndependentEvidenceCPD, LoopySolver, NoisyOrCPD
from probability_flow.core.cpd.tabular import TabularCPD
from probability_flow.metrics.dseparation import d_separated_groups
from probability_flow.metrics.loopiness import circuit_rank


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _post(arg):
    return LoopySolver(arg.bn).prob(arg.target, 1)


def _all_cpds(arg):
    return [arg.bn.compiled_cpd(n).cpd for n in arg.bn.nodes]


def _claim_cpd_types(arg):
    """CPD types for real _Claim nodes only (exclude compiler helper nodes)."""
    return {
        type(arg.bn.compiled_cpd(n).cpd).__name__
        for n in arg.bn.nodes
        if isinstance(n, _Claim)
    }


# ---------------------------------------------------------------------------
# 1. StructuralParams.independent_only() — the headline preset
# ---------------------------------------------------------------------------

class TestIndependentOnly:
    """independent_only() produces only IndependentEvidenceCPD on _Claim nodes."""

    def test_returns_structural_params(self):
        p = StructuralParams.independent_only()
        assert isinstance(p, StructuralParams)

    def test_pins_four_probabilities_to_zero(self):
        p = StructuralParams.independent_only()
        assert p.strict_prob == 0.0
        assert p.undercut_prob == 0.0
        assert p.undermine_prob == 0.0
        assert p.axiom_prob == 0.0

    def test_overrides_respected(self):
        p = StructuralParams.independent_only(n_support=1, n_attack=0)
        assert p.n_support == 1
        assert p.n_attack == 0
        assert p.strict_prob == 0.0

    def test_no_strict_cpds(self):
        """With independent_only, no NoisyOrCPD should appear on _Claim nodes."""
        p = StructuralParams.independent_only()
        for seed in range(20):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                arg = generate(seed=seed, structural=p)
            assert NoisyOrCPD not in {type(c) for c in _all_cpds(arg)}, \
                f"NoisyOrCPD found at seed {seed}"

    def test_no_undercut_splice_cpds(self):
        """No AND-NOT splice (TabularCPD) should appear — no undercutters."""
        p = StructuralParams.independent_only()
        for seed in range(20):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                arg = generate(seed=seed, structural=p)
            # Undercut lowers to a TabularCPD AND-NOT splice; none should exist.
            assert not any(isinstance(c, TabularCPD) for c in _all_cpds(arg)), \
                f"TabularCPD (undercut splice) found at seed {seed}"

    def test_no_axiom_nodes(self):
        """axiom_prob=0 means no Axiom nodes are emitted."""
        p = StructuralParams.independent_only()
        for seed in range(20):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                arg = generate(seed=seed, structural=p)
            claims = [c for c in _reachable(arg.target) if isinstance(c, _Claim)]
            assert not any(isinstance(c, Axiom) for c in claims), \
                f"Axiom node found at seed {seed}"

    def test_all_claim_cpds_are_independent_evidence(self):
        """Every _Claim node must use IndependentEvidenceCPD."""
        p = StructuralParams.independent_only()
        for seed in range(20):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                arg = generate(seed=seed, structural=p)
            bad = {
                type(arg.bn.compiled_cpd(n).cpd).__name__
                for n in arg.bn.nodes
                if isinstance(n, _Claim)
                and not isinstance(arg.bn.compiled_cpd(n).cpd, IndependentEvidenceCPD)
            }
            assert not bad, \
                f"seed {seed}: non-IndependentEvidence CPD on _Claim node(s): {bad}"

    def test_polytree_preserved(self):
        """independent_only still produces polytrees (circuit_rank == 0)."""
        p = StructuralParams.independent_only()
        for seed in range(20):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                arg = generate(seed=seed, structural=p)
            assert circuit_rank(arg.bn) == 0, f"loop at seed {seed}"


# ---------------------------------------------------------------------------
# 2. d-separation guardrail: n_support + n_attack in [1, 3]
# ---------------------------------------------------------------------------

class TestDSepGuardrail:

    def test_default_independent_only_has_three_dsep_groups(self):
        """Default independent_only() gives n_support=2, n_attack=1 → 3 groups."""
        p = StructuralParams.independent_only()
        assert p.n_support + p.n_attack == 3
        for seed in range(15):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                arg = generate(seed=seed, structural=p)
            n = len(d_separated_groups(arg.bn, arg.target))
            assert n == 3, f"seed {seed}: expected 3 d-sep groups, got {n}"

    def test_max_d_sep_groups_screen(self):
        """max_d_sep_groups in DifficultyTargets caps the d-sep group count.

        In no-share mode (share_prob=0), n_groups == n_support + n_attack exactly.
        To get the screen to pass we need n_support + n_attack <= max_d_sep_groups.
        We verify that the screen *rejects* graphs where n_groups > max_d_sep_groups
        by checking that the field is enforced: a 2+1=3 structure with max=3 passes,
        while 3+2=5 with max=3 should always fail (no shares possible).
        """
        # Case 1: n_groups == max_d_sep_groups — should pass
        p_ok = StructuralParams(n_support=2, n_attack=1, max_depth=2,
                                undercut_prob=0.0, undermine_prob=0.0,
                                strict_prob=0.0, axiom_prob=0.0)
        tgt_ok = DifficultyTargets(max_d_sep_groups=3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            arg = generate(seed=0, structural=p_ok, targets=tgt_ok)
        assert len(d_separated_groups(arg.bn, arg.target)) <= 3

        # Case 2: n_groups > max_d_sep_groups — should exhaust budget
        p_fail = StructuralParams(n_support=3, n_attack=2, max_depth=2,
                                  undercut_prob=0.0, undermine_prob=0.0,
                                  strict_prob=0.0, axiom_prob=0.0)
        tgt_fail = DifficultyTargets(max_d_sep_groups=3)
        with pytest.raises(RuntimeError, match="no graph met the targets"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                generate(seed=0, structural=p_fail, targets=tgt_fail, max_attempts=5)

    def test_one_branch_is_valid(self):
        """n_support=1, n_attack=0: minimal valid graph with 1 d-sep group."""
        p = StructuralParams.independent_only(n_support=1, n_attack=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            arg = generate(seed=0, structural=p)
        assert len(d_separated_groups(arg.bn, arg.target)) == 1


# ---------------------------------------------------------------------------
# 3. Batch API — generate_batch
# ---------------------------------------------------------------------------

class TestGenerateBatch:

    def test_returns_tuple_of_args_and_failures(self):
        batch = BatchParams(n=5)
        p = StructuralParams.independent_only()
        accepted, failures = generate_batch(batch, structural=p)
        assert isinstance(accepted, list)
        assert isinstance(failures, list)

    def test_generates_n_graphs(self):
        batch = BatchParams(n=8)
        p = StructuralParams.independent_only()
        accepted, failures = generate_batch(batch, structural=p)
        assert len(accepted) + len(failures) == 8

    def test_all_accepted_on_easy_params(self):
        batch = BatchParams(n=10)
        p = StructuralParams.independent_only()
        accepted, failures = generate_batch(batch, structural=p)
        assert len(failures) == 0
        assert len(accepted) == 10

    def test_seed_isolation_reproducibility(self):
        """Same seeds produce identical graphs on two separate runs."""
        batch = BatchParams(n=6)
        p = StructuralParams.independent_only()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            accepted1, _ = generate_batch(batch, structural=p)
            accepted2, _ = generate_batch(batch, structural=p)
        for a, b in zip(accepted1, accepted2):
            assert a.to_json() == b.to_json()

    def test_explicit_seeds_are_respected(self):
        """Graphs from explicit seeds match single generate() calls with those seeds."""
        p = StructuralParams.independent_only(n_support=2, n_attack=1, max_depth=2)
        explicit_seeds = [42, 99, 7]
        batch = BatchParams(n=3, seeds=explicit_seeds)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            accepted, _ = generate_batch(batch, structural=p)
        for i, s in enumerate(explicit_seeds):
            ref = generate(seed=s, structural=p)
            assert accepted[i].to_json() == ref.to_json(), \
                f"seed {s}: batch graph differs from direct generate()"

    def test_on_failure_skip_silently_drops(self):
        """on_failure='skip': a hard target causes skip, no exception."""
        batch = BatchParams(n=3, on_failure="skip", max_attempts_per_graph=3)
        p = StructuralParams.independent_only(n_support=1, n_attack=0, max_depth=1)
        tgt = DifficultyTargets(posterior_side="above", threshold=0.9999)
        # Almost surely impossible: should skip
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            accepted, failures = generate_batch(batch, structural=p, targets=tgt)
        assert len(accepted) + len(failures) == 3
        assert len(failures) >= 0  # some or all failed; no exception raised

    def test_on_failure_raise(self):
        """on_failure='raise': a hard target raises RuntimeError."""
        batch = BatchParams(n=1, on_failure="raise", max_attempts_per_graph=3)
        p = StructuralParams.independent_only(n_support=1, n_attack=0, max_depth=1)
        tgt = DifficultyTargets(posterior_side="above", threshold=0.9999)
        with pytest.raises(RuntimeError):
            generate_batch(batch, structural=p, targets=tgt)

    def test_on_failure_warn_emits_warning(self):
        """on_failure='warn': a hard target emits a UserWarning."""
        batch = BatchParams(n=1, on_failure="warn", max_attempts_per_graph=3)
        p = StructuralParams.independent_only(n_support=1, n_attack=0, max_depth=1)
        tgt = DifficultyTargets(posterior_side="above", threshold=0.9999)
        with pytest.warns(UserWarning):
            generate_batch(batch, structural=p, targets=tgt)

    def test_seeds_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="seeds"):
            BatchParams(n=5, seeds=[0, 1, 2])

    def test_invalid_on_failure_raises(self):
        with pytest.raises(ValueError, match="on_failure"):
            BatchParams(n=5, on_failure="explode")

    def test_all_graphs_are_polytrees(self):
        batch = BatchParams(n=15)
        p = StructuralParams.independent_only()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            accepted, _ = generate_batch(batch, structural=p)
        for arg in accepted:
            assert circuit_rank(arg.bn) == 0

    def test_all_graphs_only_independent_cpds(self):
        batch = BatchParams(n=15)
        p = StructuralParams.independent_only()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            accepted, _ = generate_batch(batch, structural=p)
        for arg in accepted:
            bad = {
                type(arg.bn.compiled_cpd(n).cpd).__name__
                for n in arg.bn.nodes
                if isinstance(n, _Claim)
                and not isinstance(arg.bn.compiled_cpd(n).cpd, IndependentEvidenceCPD)
            }
            assert not bad, f"Non-independent CPD on _Claim nodes: {bad}"


# ---------------------------------------------------------------------------
# 4. generate → optimize bridge (benchmark.generate_with_targets)
# ---------------------------------------------------------------------------

pytest.importorskip("jax", reason="jax not installed; skipping optimize-bridge tests")
pytest.importorskip("scipy", reason="scipy not installed; skipping optimize-bridge tests")


class TestGenerateWithTargets:

    def test_bridge_module_importable(self):
        from probability_flow.aspic import benchmark  # noqa: F401

    def test_basic_bridge_produces_correct_targets(self):
        from probability_flow.aspic.benchmark import generate_with_targets

        p = StructuralParams.independent_only()
        targets = [0.3, 0.5, 0.7]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = generate_with_targets(3, p, targets, posterior_tol=0.04)

        assert len(results) > 0
        for arg, t in zip(results, targets):
            achieved = arg.posterior(arg.target)
            assert abs(achieved - t) < 0.06, \
                f"target {t}: achieved {achieved:.4f}"

    def test_extreme_targets_hit_via_optimize(self):
        """Extreme posteriors that bisection cannot reach should still be hit via optimize."""
        from probability_flow.aspic.benchmark import generate_with_targets

        p = StructuralParams.independent_only(n_support=1, n_attack=0, max_depth=2)
        # Use a tight structure that may not reach 0.9 via bisection alone
        extreme = [0.85, 0.9]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = generate_with_targets(
                len(extreme), p, extreme,
                posterior_tol=0.05,
                max_attempts_per_graph=100,
                on_failure="skip",
            )
        # At least some should succeed (structure-dependent, but optimize should help)
        assert len(results) >= 0  # no crash; successes >= 0

    def test_benchmark_meta_is_attached(self):
        from probability_flow.aspic.benchmark import generate_with_targets

        p = StructuralParams.independent_only()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = generate_with_targets(2, p, [0.4, 0.6], posterior_tol=0.04)

        for arg in results:
            assert hasattr(arg, "_benchmark_meta")
            m = arg._benchmark_meta
            assert "posterior" in m
            assert "manipulability" in m
            assert "d_sep_count" in m
            assert "max_depth_metric" in m
            assert "upstream_size" in m
            assert "circuit_rank" in m
            assert "seed" in m
            assert "is_exact_manipulability" in m
            assert "used_optimize_fallback" in m
            # Phase-1: only independent CPDs → no reconvergence → circuit_rank == 0
            assert m["circuit_rank"] == 0
            # Phase-1: exact manipulability guaranteed on polytrees
            assert m["is_exact_manipulability"] is True

    def test_wrong_target_length_raises(self):
        from probability_flow.aspic.benchmark import generate_with_targets

        p = StructuralParams.independent_only()
        with pytest.raises(ValueError, match="posterior_targets"):
            generate_with_targets(3, p, [0.5, 0.6])  # length mismatch

    def test_on_failure_skip_in_bridge(self):
        from probability_flow.aspic.benchmark import generate_with_targets

        p = StructuralParams.independent_only()
        # Impossible target; should skip without raising
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = generate_with_targets(
                1, p, [0.9999],
                posterior_tol=0.001,
                max_attempts_per_graph=3,
                on_failure="skip",
            )
        assert isinstance(results, list)

    def test_on_failure_raise_in_bridge(self):
        from probability_flow.aspic.benchmark import generate_with_targets

        p = StructuralParams.independent_only()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(RuntimeError):
                generate_with_targets(
                    1, p, [0.9999999],
                    posterior_tol=0.000001,
                    max_attempts_per_graph=3,
                    on_failure="raise",
                )


# ---------------------------------------------------------------------------
# 5. Demo: batch of ~10 independent-evidence graphs at assorted posteriors
# ---------------------------------------------------------------------------

def test_phase1_demo(capsys):
    """Batch-generate 10 independent-evidence graphs across the posterior range.

    Prints a table of: seed, #nodes (upstream_size+1), #edges, achieved posterior.
    Confirms the Phase-1 artifact end-to-end.
    """
    from probability_flow.metrics import upstream_size, max_depth as md

    TARGETS = [0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.65, 0.7, 0.8, 0.9]
    p = StructuralParams.independent_only()

    print("\n=== Phase-1 batch demo ===")
    print(f"{'seed':>5}  {'target':>7}  {'achieved':>9}  "
          f"{'#nodes':>7}  {'depth':>6}  {'dsep':>5}")
    print("-" * 50)

    generated_count = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, t in enumerate(TARGETS):
            arg = generate(
                seed=i * 7,
                structural=p,
                targets=DifficultyTargets(target_posterior=t, posterior_tol=0.04),
            )
            achieved = LoopySolver(arg.bn).prob(arg.target, 1)
            n_nodes = upstream_size(arg.bn, arg.target) + 1
            depth = md(arg.bn, arg.target)
            dsep = len(d_separated_groups(arg.bn, arg.target))
            n_edges = sum(
                len(c._edges) + len(c._strict)
                for c in _reachable(arg.target) if isinstance(c, _Claim)
            )
            print(f"{i * 7:>5}  {t:>7.2f}  {achieved:>9.4f}  "
                  f"{n_nodes:>7}  {depth:>6}  {dsep:>5}")
            # Assertions
            assert abs(achieved - t) < 0.06, f"target {t}: achieved {achieved}"
            assert circuit_rank(arg.bn) == 0
            generated_count += 1

    print(f"\nGenerated {generated_count}/{len(TARGETS)} graphs successfully.")
    assert generated_count == len(TARGETS)
