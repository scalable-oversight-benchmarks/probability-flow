"""Tests for probability_flow.aspic.optimize (value optimizer).

`optimize` is a pure function: it returns a NEW optimized Argument and leaves the
input untouched; it raises on an infeasible target or a failed solve.

Run with:
    cd probability-flow && .venv/bin/python -m pytest tests/test_optimizer.py -v

Skipped automatically when jax / scipy are not installed.
"""
from __future__ import annotations

import math
import warnings

import pytest

pytest.importorskip("jax")
pytest.importorskip("scipy")

from probability_flow.aspic import StructuralParams, generate  # noqa: E402
from probability_flow.aspic.argument import Conclusion, Premise  # noqa: E402
from probability_flow.aspic.optimize import (  # noqa: E402
    InfeasibleTargetError,
    OptimizeError,
    achievable_interval,
    optimize,
)

# ---------------------------------------------------------------------------
# Small graph fixtures
# ---------------------------------------------------------------------------

def _simple_arg(seed=3):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return generate(seed=seed, structural=StructuralParams(
            n_support=2, n_attack=2, max_depth=3))


def _tiny_linear():
    """P1 -> P2 -> C (root); all IndependentEvidenceCPD."""
    p1 = Premise("P1", prior=0.6)
    p2 = Conclusion("P2", prior=0.4)
    p2.support(p1, lr=3.0)
    c = Conclusion("C", prior=0.3)
    c.support(p2, lr=5.0)
    return c.assemble()


def _two_branch():
    """A, B -> Root (two independent support edges)."""
    a = Premise("A", prior=0.7)
    b = Premise("B", prior=0.5)
    root = Conclusion("Root", prior=0.4)
    root.support(a, lr=4.0)
    root.support(b, lr=2.0)
    return root.assemble()


def _arg_with_noisy_and():
    a = Premise("A", prior=0.8)
    b = Premise("B", prior=0.7)
    c = Premise("C", prior=0.6)
    mid = Conclusion("Mid", prior=0.5)
    mid.support_all([a, b], leak=0.0)      # Mid IS the noisy-AND
    root = Conclusion("Root", prior=0.4)
    root.support(mid, lr=5.0)
    root.support(c, lr=2.0)
    return root.assemble()


_LIMITS = {
    ("prior", "Root"): (0.1, 0.95),
    ("prior", "A"): (0.3, 0.95),
    ("prior", "B"): (0.2, 0.9),
    ("lr", ("A", "Root")): (1.5, 30.0),
    ("lr", ("B", "Root")): (1.2, 15.0),
}


# ---------------------------------------------------------------------------
# Round-trip: current posterior as target → optimized arg recovers it
# ---------------------------------------------------------------------------

def test_round_trip_tiny_linear():
    arg = _tiny_linear()
    target = arg.posterior(arg.target)
    new = optimize(arg, target_posterior=target)
    assert abs(new.posterior(new.target) - target) < 0.01


def test_round_trip_two_branch():
    arg = _two_branch()
    target = arg.posterior(arg.target)
    new = optimize(arg, target_posterior=target)
    assert abs(new.posterior(new.target) - target) < 0.01


def test_round_trip_generated():
    arg = _simple_arg(seed=7)
    target = arg.posterior(arg.target)
    new = optimize(arg, target_posterior=target)
    # The optimizer targets the differentiable JAX forward pass, which matches the
    # exact solver to ~1e-2 on attack-bearing graphs (near-exact on support-only).
    assert abs(new.posterior(new.target) - target) < 0.05


# ---------------------------------------------------------------------------
# Off-center target forces a real solve
# ---------------------------------------------------------------------------

def test_off_center_target():
    arg = _two_branch()
    current = arg.posterior(arg.target)
    target = min(current + 0.25, 0.85) if current < 0.5 else max(current - 0.25, 0.15)
    new = optimize(arg, target_posterior=target, param_limits=_LIMITS)
    assert abs(new.posterior(new.target) - target) < 0.01


# ---------------------------------------------------------------------------
# Purity: optimize returns a new object; the input is untouched
# ---------------------------------------------------------------------------

def test_input_argument_is_untouched():
    arg = _two_branch()
    before = arg.posterior(arg.target)
    new = optimize(arg, target_posterior=0.85, param_limits=_LIMITS)
    assert new is not arg
    assert abs(arg.posterior(arg.target) - before) < 1e-9   # original unchanged
    assert abs(new.posterior(new.target) - 0.85) < 0.02     # copy is optimized


# ---------------------------------------------------------------------------
# Infeasible target → raises InfeasibleTargetError
# ---------------------------------------------------------------------------

def test_infeasible_target_raises():
    arg = _two_branch()
    # Only support edges with large LRs → cannot drive the root near 0.
    limits = {
        ("prior", "Root"): (0.4, 0.8),
        ("prior", "A"): (0.6, 0.9),
        ("prior", "B"): (0.5, 0.8),
        ("lr", ("A", "Root")): (2.0, 20.0),
        ("lr", ("B", "Root")): (2.0, 10.0),
    }
    with pytest.raises(InfeasibleTargetError):
        optimize(arg, target_posterior=0.001, param_limits=limits)


# ---------------------------------------------------------------------------
# achievable_interval: target inside → solves; outside → infeasible
# ---------------------------------------------------------------------------

def test_achievable_interval_brackets_solver():
    arg = _two_branch()
    lo, hi = achievable_interval(arg, param_limits=_LIMITS)
    assert lo < hi
    mid = (lo + hi) / 2.0
    new = optimize(arg, target_posterior=mid, param_limits=_LIMITS)
    assert abs(new.posterior(new.target) - mid) < 0.05
    # Below the low end of the interval → infeasible
    with pytest.raises(InfeasibleTargetError):
        optimize(arg, target_posterior=lo / 2.0, param_limits=_LIMITS)


# ---------------------------------------------------------------------------
# NoisyAnd passthrough (support_all) does not raise NotImplementedError
# ---------------------------------------------------------------------------

def test_noisy_and_round_trip():
    arg = _arg_with_noisy_and()
    target = arg.posterior(arg.target)
    new = optimize(arg, target_posterior=target)
    assert abs(new.posterior(new.target) - target) < 0.01


# ---------------------------------------------------------------------------
# Demo: tune a two-branch graph to 0.8 and print before/after
# ---------------------------------------------------------------------------

def test_demo_target_0_8(capsys):
    arg = _two_branch()
    target = 0.8
    lo, hi = achievable_interval(arg, param_limits=_LIMITS)
    new = optimize(arg, target_posterior=target, param_limits=_LIMITS)
    print(f"\nachievable interval: [{lo:.3f}, {hi:.3f}]")
    print(f"before: {arg.posterior(arg.target):.4f}   after: {new.posterior(new.target):.4f}")
    assert abs(new.posterior(new.target) - target) < 0.02


# ---------------------------------------------------------------------------
# anchor: where the objective pulls parameters the target does not constrain
# ---------------------------------------------------------------------------

def _spread_arg():
    """Three support edges into the root with deliberately spread LRs/priors."""
    a = Premise("A", prior=0.20)
    b = Premise("B", prior=0.50)
    c = Premise("C", prior=0.85)
    root = Conclusion("Root", prior=0.30)
    root.support(a, lr=1.5)
    root.support(b, lr=4.0)
    root.support(c, lr=25.0)
    return root.assemble()


def _values_of(arg):
    """(priors by node id, LRs by (source, target)) from the serialized graph."""
    d = arg.to_dict()
    return ({n["id"]: n["prior"] for n in d["nodes"]},
            {(e["source"], e["target"]): e["lr"] for e in d["edges"]})


def test_anchor_current_keeps_values_put():
    """Re-targeting an argument at its own posterior must be a no-op.

    The constraint already holds at the incoming values, and under the default
    anchor those values are also the objective's minimum, so there is nothing
    for the solve to trade away.
    """
    arg = _spread_arg()
    target = arg.posterior(arg.target)
    before_p, before_lr = _values_of(arg)

    new = optimize(arg, target_posterior=target)

    after_p, after_lr = _values_of(new)
    for k, v in before_lr.items():
        assert after_lr[k] == pytest.approx(v, rel=0.02), f"LR {k} moved"
    for k, v in before_p.items():
        assert after_p[k] == pytest.approx(v, abs=0.02), f"prior {k} moved"


def test_anchor_center_collapses_onto_the_box_center():
    """anchor="center" is the old behaviour, kept as an option: it pulls every
    unconstrained parameter onto its box midpoint — sqrt(1.01 * 50) = 7.106 for
    a default-boxed support LR, 0.5 for a default-boxed prior — which flattens
    the spread the argument came in with."""
    arg = _spread_arg()
    target = arg.posterior(arg.target)

    new = optimize(arg, target_posterior=target, anchor="center")

    _, before_lr = _values_of(arg)
    after_p, after_lr = _values_of(new)
    center = math.sqrt(1.01 * 50.0)
    for k, v in before_lr.items():
        assert abs(math.log(after_lr[k] / center)) < abs(math.log(v / center))
    # the weakest and strongest edges converge toward each other
    assert max(after_lr.values()) / min(after_lr.values()) < \
        max(before_lr.values()) / min(before_lr.values())
    assert after_p["a"] > 0.20 and after_p["c"] < 0.85     # priors drift to 0.5


def test_anchor_rejects_unknown_value():
    arg = _spread_arg()
    with pytest.raises(ValueError, match="anchor"):
        optimize(arg, target_posterior=0.7, anchor="middle")


# ---------------------------------------------------------------------------
# Feasibility gate: the reported interval must contain everything achievable
# ---------------------------------------------------------------------------

def _attack_branch_arg():
    """Root supported by S and rebutted by D, where D is itself supported by E.

    Raising lr(S->Root) raises the root posterior; raising lr(E->D) strengthens
    the attack and lowers it. The two directions disagree, so the all-lo and
    all-hi corners are not the extremes of the achievable interval.
    """
    e = Premise("E", prior=0.6)
    d = Conclusion("D", prior=0.3)
    d.support(e, lr=5.0)
    s = Premise("S", prior=0.6)
    root = Conclusion("Root", prior=0.5)
    root.support(s, lr=4.0)
    root.rebut(d, lr=1 / 6.0)
    return root.assemble()


def test_gate_interval_contains_achievable_posteriors():
    """No parameter setting inside the boxes may fall outside the reported
    interval. The pre-2026-08-04 gate anchored on all-lo/all-hi and reported a
    floor of ~0.0196 on this graph while settings reaching ~0.003 exist, so
    targets in between were rejected as infeasible though they were reachable."""
    import numpy as np

    from probability_flow.aspic.optimize import _build_boxes, _forward_extended

    arg = _attack_branch_arg()
    lo_reported, hi_reported = achievable_interval(arg)

    p_root, theta0, meta, is_free = _forward_extended(arg)
    lo, hi = _build_boxes(meta, theta0, is_free, None)
    free = [i for i, f in enumerate(is_free) if f]

    rng = np.random.default_rng(0)
    for _ in range(200):
        theta = theta0.copy()
        for i in free:
            theta[i] = rng.uniform(lo[i], hi[i])
        p = float(p_root(theta))
        assert lo_reported - 1e-6 <= p <= hi_reported + 1e-6


def test_gate_admits_target_below_the_naive_corner():
    """The consequence for callers: a low target on an attack-bearing graph is
    now solved rather than refused."""
    arg = _attack_branch_arg()
    lo_reported, _ = achievable_interval(arg)
    assert lo_reported < 0.0196          # the old all-lo/all-hi floor
    new = optimize(arg, target_posterior=0.01, posterior_tol=0.01)
    assert abs(new.posterior(new.target) - 0.01) < 0.01


# ---------------------------------------------------------------------------
# Strict-edge prior ordering survives tuning (rule 1 of assign_strict_edges)
# ---------------------------------------------------------------------------

def _strict_pairs(arg):
    from probability_flow.aspic.argument import _Claim
    from probability_flow.aspic.compile import _reachable
    return [(src, c) for c in _reachable(arg.target) if isinstance(c, _Claim)
            for src in c._strict]


def _inversions(arg):
    return [(s.name, c.name) for s, c in _strict_pairs(arg) if c.prior < s.prior]


def test_tuning_keeps_strict_edge_prior_ordering():
    import warnings

    from probability_flow.aspic.generate import StructuralParams, generate
    # polytrees without undercutters: the optimizer's forward pass is then the
    # exact posterior, so the target can be checked on the tuned argument
    p = StructuralParams(strict_prob=0.3, undercut_prob=0.0, max_depth=4,
                         n_support=3, n_attack=1, root_prior=0.5)
    inverted_without = 0
    checked = 0
    for seed in range(12):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            arg = generate(seed=seed, structural=p)
        if not _strict_pairs(arg):
            continue
        assert _inversions(arg) == []                    # the generator's guarantee
        pin = {("prior", arg.target.name): (0.5, 0.5)}
        for target in (0.15, 0.85):
            try:
                loose = optimize(arg, target_posterior=target, param_limits=pin,
                                 strict_order=False)
            except (InfeasibleTargetError, OptimizeError):
                continue
            inverted_without += len(_inversions(loose))
            try:
                tuned = optimize(arg, target_posterior=target, param_limits=pin)
            except OptimizeError:
                continue                                 # ordering pinned what the target needed
            checked += 1
            assert _inversions(tuned) == [], (seed, target)
            assert abs(tuned.posterior() - target) <= 0.02
    assert checked >= 5
    assert inverted_without > 0                          # the fix has something to fix


def test_strict_order_bounds_a_free_source_under_a_frozen_target():
    """T strictly entails from the premise S and also takes a defeasible
    support; T's own prior sits on its divorced helper and is frozen, so with
    every other parameter pinned the only way to raise the root is to raise S —
    which the ordering caps at T's prior."""
    from probability_flow.aspic import Conclusion, Premise
    t = Conclusion("T", prior=0.35)
    t.strict(Premise("S", prior=0.3))
    t.support(Premise("E", prior=0.4), lr=3.0)
    root = Conclusion("Root", prior=0.5)
    root.support(t, lr=4.0)
    root.support(Premise("Other", prior=0.4), lr=2.0)
    arg = root.assemble()
    pin = {("prior", "Root"): (0.5, 0.5), ("prior", "E"): (0.4, 0.4),
           ("prior", "Other"): (0.4, 0.4),
           ("lr", ("T", "Root")): (4.0, 4.0), ("lr", ("Other", "Root")): (2.0, 2.0),
           ("lr", ("E", "T")): (3.0, 3.0)}
    from probability_flow.aspic.optimize import achievable_interval
    _lo, hi = achievable_interval(arg, param_limits=pin)
    target = hi - 0.01                                     # needs S near its top
    loose = optimize(arg, target_posterior=target, param_limits=pin, strict_order=False)
    s_loose = next(c for s_, c_ in _strict_pairs(loose) for c in (s_,) if c.name == "S")
    assert s_loose.prior > 0.35 + 1e-6                     # the ordering would be binding
    try:
        tuned = optimize(arg, target_posterior=target, param_limits=pin)
    except OptimizeError:
        return                                             # capped S cannot reach it: correct
    s_t, t_t = _strict_pairs(tuned)[0]
    assert s_t.prior <= t_t.prior + 1e-6
