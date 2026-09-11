"""Benchmark helpers: generate → optimize bridge for large-batch posterior targeting.

This module isolates the JAX/scipy dependency (via ``optimize``) from the pure-Python
``generate.py``.  The primary entry point is ``generate_with_targets``, which produces
N argument graphs each tuned to a requested root posterior.

Strategy
--------
For each (seed, target_posterior) pair:

1. Try ``generate(seed, structural, DifficultyTargets(target_posterior=t))`` — this
   bisects the root prior to hit *t* cheaply (no JAX needed).
2. If the bisection cannot reach *t* for the drawn structure (``RuntimeError`` from
   the rejection loop), fall back to:
   a. Generate an *unconstrained* graph from the same seed.
   b. Check whether *t* is inside ``achievable_interval(arg)``.
   c. If yes, call ``optimize(arg, target_posterior=t)`` to tune LRs.
3. If neither path succeeds, record the failure (skip / warn / raise per
   ``on_failure``).

Both paths return an ``Argument`` with identical public interface.  The ``optimize``
fallback is more expensive (JAX JIT + SLSQP) but reaches extreme posteriors that
bisection cannot.

Batch labeling
--------------
Each accepted argument is annotated with a ``_benchmark_meta`` attribute (a plain
dict) carrying the difficulty scalars the benchmark consumer (``debate-eval``) needs:

    posterior, manipulability, d_sep_count, max_depth_metric,
    upstream_size, circuit_rank, seed, is_exact_manipulability,
    used_optimize_fallback

These come entirely from existing metrics — no new computation.

JAX/scipy availability
----------------------
Both are required for the ``optimize`` fallback path.  When they are absent the
module still imports cleanly; ``generate_with_targets`` will error only if an
optimize fallback is actually needed.  Use ``generate_batch`` (no JAX) when you only
need bisection-reachable posteriors.
"""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from .handle import Argument

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _label(arg: "Argument", seed: int, used_optimize: bool) -> None:
    """Attach ``_benchmark_meta`` to *arg* in-place."""
    from ..metrics import (
        circuit_rank,
        d_separated_groups,
        effect_groups,
        max_depth,
        posterior_range,
        upstream_size,
    )

    bn = arg.bn
    p = arg.posterior(arg.target)

    # posterior_range: exact=True on polytrees, outer bound on shared graphs.
    # Report manipulability as the [min, max] achievable root posterior — far more
    # informative than the width alone, since it shows *where* on [0,1] the judge can
    # be pushed (e.g. a one-sided graph is pinned to one side of the 0.5 threshold).
    pr = posterior_range(bn, arg.target, exact=True)

    arg._benchmark_meta = {
        "posterior": float(p),
        "manipulability": [round(float(pr.lo), 4), round(float(pr.hi), 4)],
        "manipulability_width": round(float(pr.hi - pr.lo), 4),
        "d_sep_count": len(d_separated_groups(bn, arg.target)),
        # independent lines of consequence below the target (0 for a sink)
        "effect_group_count": len(effect_groups(bn, arg.target)),
        "max_depth_metric": max_depth(bn, arg.target),
        "upstream_size": upstream_size(bn, arg.target),
        "circuit_rank": circuit_rank(bn),
        "seed": seed,
        "is_exact_manipulability": bool(pr.is_exact),
        "used_optimize_fallback": used_optimize,
    }


def _try_optimize(
    arg: "Argument",
    target: float,
    posterior_tol: float,
    param_limits: Optional[dict],
) -> "Optional[Argument]":
    """Try to hit *target* via ``optimize``; return the new arg or None on failure."""
    try:
        from .optimize import (
            InfeasibleTargetError,
            OptimizeError,
            achievable_interval,
            optimize,
        )
    except ImportError:
        return None

    try:
        lo, hi = achievable_interval(arg, param_limits=param_limits)
    except Exception:
        return None

    if not (lo - 1e-4 <= target <= hi + 1e-4):
        return None  # infeasible for this structure

    try:
        return optimize(arg, target_posterior=target,
                        posterior_tol=posterior_tol,
                        param_limits=param_limits)
    except (InfeasibleTargetError, OptimizeError):
        return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_with_targets(
    n: int,
    structural,
    posterior_targets: "list[float]",
    posterior_tol: float = 0.02,
    param_limits: "Optional[dict]" = None,
    seeds: "Optional[list[int]]" = None,
    max_attempts_per_graph: int = 200,
    n_jobs: int = 1,
    on_failure: str = "skip",
    verbose: bool = False,
) -> "list[Argument]":
    """Generate *n* graphs, each tuned to a target root posterior.

    Parameters
    ----------
    n : int
        Number of graphs to produce.
    structural : StructuralParams
        Structural shape shared across all graphs.
    posterior_targets : list[float]
        Desired root posterior for each graph.  Must have length *n*.
    posterior_tol : float
        Accepted absolute deviation from each target posterior (default 0.02).
    param_limits : dict or None
        Passed to ``optimize`` on the fallback path.  None uses default boxes.
    seeds : list[int] or None
        Per-graph seeds.  Defaults to ``list(range(n))``.
    max_attempts_per_graph : int
        Rejection budget for the primary ``generate`` path.
    n_jobs : int
        Worker count.  Currently only 1 is fully supported for the optimize
        fallback (JAX / fork safety, OQ3 in spec); n_jobs > 1 on the primary
        path only is safe.
    on_failure : str
        ``"skip"`` (default) | ``"warn"`` | ``"raise"``.
    verbose : bool
        Print progress per graph.

    Returns
    -------
    list[Argument]
        Accepted and tuned arguments.  Each carries ``._benchmark_meta``.
        Length <= *n* when ``on_failure != 'raise'``.

    Notes
    -----
    The fallback threshold (when to call ``optimize`` instead of resampling) is:
    whenever the bisection-only ``generate`` raises ``RuntimeError`` (budget
    exhausted).  ``optimize`` is then tried on an *unconstrained* graph from the
    same seed; if the target is achievable in the parameter box, it succeeds.
    """
    from .generate import DifficultyTargets, generate

    if len(posterior_targets) != n:
        raise ValueError(
            f"posterior_targets has {len(posterior_targets)} entries but n={n}"
        )
    if seeds is None:
        seeds = list(range(n))
    if len(seeds) != n:
        raise ValueError(f"seeds has {len(seeds)} entries but n={n}")

    accepted: list[Argument] = []

    for i, (seed, t) in enumerate(zip(seeds, posterior_targets)):
        if verbose:
            print(f"[{i + 1}/{n}] seed={seed} target={t:.3f}", end=" ... ")

        # --- primary path: bisection inside generate() -----------------------
        arg: Optional[Argument] = None
        used_optimize = False
        try:
            arg = generate(
                seed=seed,
                structural=structural,
                targets=DifficultyTargets(
                    target_posterior=t,
                    posterior_tol=posterior_tol,
                ),
                max_attempts=max_attempts_per_graph,
                verbose=False,
            )
        except RuntimeError:
            pass  # bisection budget exhausted — try the optimize fallback

        # --- fallback: generate unconstrained then optimize ------------------
        if arg is None:
            try:
                base_arg = generate(
                    seed=seed,
                    structural=structural,
                    max_attempts=max_attempts_per_graph,
                    verbose=False,
                )
                opt_arg = _try_optimize(base_arg, t, posterior_tol, param_limits)
                if opt_arg is not None:
                    arg = opt_arg
                    used_optimize = True
            except RuntimeError:
                pass

        # --- failure handling ------------------------------------------------
        if arg is None:
            msg = (
                f"generate_with_targets: seed {seed} could not reach "
                f"target {t:.4f} via bisection or optimize."
            )
            if on_failure == "raise":
                raise RuntimeError(msg)
            if on_failure == "warn":
                warnings.warn(msg, stacklevel=2)
            if verbose:
                print("FAILED")
            continue

        # --- label and collect -----------------------------------------------
        _label(arg, seed=seed, used_optimize=used_optimize)
        accepted.append(arg)
        if verbose:
            m = arg._benchmark_meta
            print(
                f"ok  P={m['posterior']:.3f}  manip={m['manipulability']:.3f}  "
                f"nodes={m['upstream_size'] + 1}  "
                f"{'[opt]' if used_optimize else '[bisect]'}"
            )

    return accepted
