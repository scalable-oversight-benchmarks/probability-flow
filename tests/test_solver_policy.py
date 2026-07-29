"""One solver policy, and the is_exact flag that rides with it.

Regression for the screen-vs-report split: `generate()` used to screen loopy
candidates with LoopySolver while `Argument.posterior()` reported ExactSolver at
<= 22 nodes, so accepted graphs could ship outside the `target_posterior` band
they were screened against (measured 5/47 outside +-0.02, worst 0.0506).
"""
import warnings

import pytest

from probability_flow import Node
from probability_flow.aspic import DifficultyTargets, StructuralParams, generate
from probability_flow.core import ExactSolver, JunctionTreeSolver, LoopySolver
from probability_flow.metrics import is_polytree
from probability_flow.metrics.solver_policy import select_solver

# Dense within-branch sharing + wide LRs: the topology-zoo stress regime, where
# the loopy-BP fixed point departs most from the exact marginal.
STRESS = dict(n_support=2, n_attack=1, max_depth=3, min_depth=2, max_fanin=3,
              fanin_prob=0.9, share_prob=1.0, undercut_prob=0.0,
              undermine_prob=0.0, axiom_prob=0.0, strict_prob=0.0,
              support_lr_range=(8.0, 50.0), internal_lr_range=(8.0, 50.0),
              attack_lr_range=(1 / 50, 1 / 8))


def _gen(seed, targets=None, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return generate(seed=seed, structural=StructuralParams(**kw),
                        targets=targets, max_attempts=40)


def test_select_solver_matches_topology_and_flags_exactness():
    poly = _gen(0, n_support=2, n_attack=1, max_depth=3)
    solver, exact = select_solver(poly.bn)
    assert isinstance(solver, LoopySolver) and exact is True   # BP exact on polytrees

    for seed in range(30):
        arg = _gen(seed, **STRESS)
        bn = arg.bn
        if is_polytree(bn):
            continue
        solver, exact = select_solver(bn)
        # loops go to the junction tree: exact at any size the generator reaches
        assert isinstance(solver, JunctionTreeSolver) and exact is True
        if len(bn.nodes) <= 15:                    # affordable oracle: check it
            assert solver.prob(arg.target, 1) == pytest.approx(
                ExactSolver(bn).prob(arg.target, 1), abs=1e-9)
        return
    pytest.skip("no loopy graph produced")


def test_only_untriangulable_networks_are_approximate_and_they_are_flagged():
    """The one remaining approximate path must announce itself in the flag, not
    only in a warning."""
    # A wide grid: genuinely loopy (so not the polytree path) AND too wide to
    # triangulate under a small cap. A high-fan-in star would not do — that is a
    # polytree, where loopy BP is exact.
    k = 6
    cells = {(0, 0): Node("g00")}
    for i in range(k):
        for j in range(k):
            if (i, j) == (0, 0):
                continue
            n = Node(f"g{i}{j}")
            for pi, pj in ((i - 1, j), (i, j - 1)):
                if pi >= 0 and pj >= 0:
                    n.add_input(cells[(pi, pj)], lr=3.0)
            cells[(i, j)] = n
    bn = cells[(k - 1, k - 1)].compile()
    assert not is_polytree(bn)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver, exact = select_solver(bn, max_width=6)
    assert isinstance(solver, LoopySolver) and exact is False
    with pytest.warns(UserWarning, match="APPROXIMATE"):
        select_solver(bn, max_width=6)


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


def test_posterior_is_exact_flag_is_exposed_and_serialized():
    arg = _gen(0, n_support=2, n_attack=1, max_depth=3)
    assert arg.posterior_is_exact is True
    assert arg.to_dict()["posteriors_exact"] is True
    # compute="none" solves nothing, so it claims nothing
    assert arg.to_dict(compute="none")["posteriors_exact"] is None


def test_large_loopy_graphs_are_now_exact_and_fast():
    """What the junction tree bought: a loopy graph far past the brute-force
    wall, solved exactly, with the flag saying so."""
    for seed in range(20):
        arg = _gen(seed, **dict(STRESS, max_depth=6, min_depth=5,
                                n_support=3, n_attack=2))
        bn = arg.bn
        if is_polytree(bn) or len(bn.nodes) <= 25:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("error")   # no warning: nothing approximate here
            p = arg.posterior()
        assert 0.0 <= p <= 1.0
        assert arg.posterior_is_exact is True
        assert arg.to_dict(compute="posteriors")["posteriors_exact"] is True
        return
    pytest.skip("no large loopy graph produced")
