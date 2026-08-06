"""Tests for probability_flow.aspic.optimize (value optimizer).

`optimize` is a pure function: it returns a NEW optimized Argument and leaves the
input untouched; it raises on an infeasible target or a failed solve.

Run with:
    cd probability-flow && .venv/bin/python -m pytest tests/test_optimizer.py -v

Skipped automatically when jax / scipy are not installed.
"""
from __future__ import annotations

import warnings

import pytest

pytest.importorskip("jax")
pytest.importorskip("scipy")

from probability_flow.aspic import StructuralParams, generate  # noqa: E402
from probability_flow.aspic.argument import Conclusion, Premise  # noqa: E402
from probability_flow.aspic.optimize import (  # noqa: E402
    InfeasibleTargetError,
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
