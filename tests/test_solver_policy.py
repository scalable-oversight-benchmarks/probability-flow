"""The tiered solver policy: exact where it's cheap, approximate where it isn't,
and always say which you got.

Two things are pinned here:

1. **Screening equals reporting.** `generate()` screens candidates with the cheap
   solver (calibration bisects up to 60x per candidate, so it cannot afford the
   exact one) and then confirms the single accepted candidate against the value
   it will actually report. Before that confirmation existed, accepted loopy
   graphs shipped advertising a posterior they were never screened on — measured
   5/47 outside their own +-0.02 `target_posterior` band, worst 0.0506.
2. **`is_exact` is machine-readable.** A suppressed warning is not a signal;
   batch paths suppress warnings as a matter of course.
"""
import time
import warnings

import pytest

from probability_flow import Node
from probability_flow.aspic import DifficultyTargets, StructuralParams, generate
from probability_flow.core import ExactSolver, LoopySolver
from probability_flow.metrics import is_polytree
from probability_flow.metrics.solver_policy import (
    EXACT_MAX_NODES,
    screening_solver,
    select_solver,
)

# Dense within-branch sharing + wide LRs: the regime where loopy BP's fixed
# point departs most from the exact marginal, so screen/report can disagree.
STRESS = dict(n_support=2, n_attack=1, max_depth=3, min_depth=2, max_fanin=3,
              fanin_prob=0.9, share_prob=1.0, undercut_prob=0.0,
              axiom_prob=0.0, strict_prob=0.0,
              support_lr_range=(8.0, 50.0), internal_lr_range=(8.0, 50.0),
              attack_lr_range=(1 / 50, 1 / 8))


def _gen(seed, targets=None, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return generate(seed=seed, structural=StructuralParams(**kw),
                        targets=targets, max_attempts=40)


def _loopy_bn(min_nodes=0, max_nodes=10_000, seeds=range(40), **over):
    for seed in seeds:
        arg = _gen(seed, **dict(STRESS, **over))
        bn = arg.bn
        if not is_polytree(bn) and min_nodes <= len(bn.nodes) <= max_nodes:
            return arg
    return None


# --- the policy itself ------------------------------------------------------

def test_polytrees_are_exact_via_bp():
    arg = _gen(0, n_support=2, n_attack=1, max_depth=3)
    solver, exact = select_solver(arg.bn)
    assert isinstance(solver, LoopySolver) and exact is True


def test_small_loops_are_exact_large_loops_are_flagged():
    small = _loopy_bn(max_nodes=EXACT_MAX_NODES)
    if small is not None:
        solver, exact = select_solver(small.bn)
        assert isinstance(solver, ExactSolver) and exact is True

    big = _loopy_bn(min_nodes=EXACT_MAX_NODES + 1,
                    **dict(max_depth=6, min_depth=5, n_support=3, n_attack=2))
    assert big is not None, "no large loopy graph produced"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver, exact = select_solver(big.bn)
    assert isinstance(solver, LoopySolver) and exact is False
    with pytest.warns(UserWarning, match="APPROXIMATE"):
        select_solver(big.bn)


def test_threshold_keeps_the_exact_tier_cheap():
    """The tier exists so exactness is affordable; 2**n at the boundary must
    stay well under a second, or the threshold is mis-set."""
    target = Node("T", prior=0.5)
    a = Node("A", prior=0.5)
    b = Node("B", prior=0.5)
    b.add_input(a, lr=3.0)
    target.add_input(a, lr=3.0)
    target.add_input(b, lr=3.0)                     # a diamond: loopy
    chain = b
    while len(target.compile().nodes) < EXACT_MAX_NODES:
        nxt = Node(f"C{len(target.compile().nodes)}", prior=0.5)
        nxt.add_input(chain, lr=2.0)
        target.add_input(nxt, lr=2.0)
        chain = nxt
    bn = target.compile()
    assert not is_polytree(bn) and len(bn.nodes) <= EXACT_MAX_NODES
    t0 = time.perf_counter()
    ExactSolver(bn).prob(target, 1)
    assert time.perf_counter() - t0 < 1.0


# --- screening equals reporting --------------------------------------------

def test_screening_solver_is_the_cheap_one():
    arg = _loopy_bn() or _gen(0, n_support=2, n_attack=1, max_depth=3)
    assert isinstance(screening_solver(arg.bn), LoopySolver)


def test_accepted_graphs_report_the_posterior_they_were_screened_on():
    """The regression: an accepted graph must satisfy its own target band when
    re-measured through its OWN reporting path."""
    tol = 0.02
    checked = 0
    for seed in range(150):
        try:
            arg = _gen(seed, targets=DifficultyTargets(target_posterior=0.7,
                                                       posterior_tol=tol),
                       **STRESS)
        except RuntimeError:
            continue
        if is_polytree(arg.bn):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reported = arg.posterior()
        assert abs(reported - 0.7) <= tol, (
            f"seed={seed} n={len(arg.bn.nodes)} ships at {reported:.4f}, outside "
            f"the +-{tol} band it was screened to")
        checked += 1
        if checked >= 12:
            return
    assert checked, "no loopy graph with a posterior target was produced"


def test_generation_stays_fast_with_sharing_on():
    """Screening must not regress to the exact solver: an exact screen costs
    ~76 s per candidate (0.077 s for BP)."""
    t0 = time.perf_counter()
    _gen(3, targets=DifficultyTargets(target_posterior=0.7), **STRESS)
    assert time.perf_counter() - t0 < 20.0


# --- the flag ---------------------------------------------------------------

def test_flag_is_exposed_and_serialized():
    arg = _gen(0, n_support=2, n_attack=1, max_depth=3)
    assert arg.posterior_is_exact is True
    assert arg.to_dict()["posteriors_exact"] is True
    assert arg.to_dict(compute="none")["posteriors_exact"] is None


def test_large_loopy_posterior_is_flagged_not_merely_warned():
    """A suppressed warning must not be the only signal."""
    big = _loopy_bn(min_nodes=EXACT_MAX_NODES + 1,
                    **dict(max_depth=6, min_depth=5, n_support=3, n_attack=2))
    assert big is not None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # exactly what batch paths do
        big.posterior()
        assert big.posterior_is_exact is False
        assert big.to_dict(compute="posteriors")["posteriors_exact"] is False
