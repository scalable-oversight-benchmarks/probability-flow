"""Validation that the inference and metrics layers behave on the non-tree
(shared / loopy) graphs the generator now produces — the regression lock for the
topology-zoo characterisation in docs/topology_zoo.md.

Findings pinned here:
- `LoopySolver` is exact (to floating point) on polytrees;
- on the loopy graphs the generator produces it always converges and stays within
  a few percent of the exact marginal on every node;
- `posterior_range` stays a valid outer bound on loops (it only gets looser); and
- the whole metrics seam runs on a loopy graph.

The exact oracle is `2**n` in the node count, so every graph here is capped to
ORACLE_NODES; a single joint enumeration reads off all marginals at once (rather
than `ExactSolver` re-enumerating per node, which is what makes the brute force
slow).
"""
import itertools
import random
import warnings

import numpy as np
import pytest

from probability_flow.aspic import ArgumentGenerator, StructuralParams
from probability_flow.core import LoopySolver
from probability_flow.metrics import (
    circuit_rank,
    concentration_gini,
    group_log_odds_deltas,
    is_polytree,
    manipulability,
    max_depth,
    posterior,
    posterior_range,
    upstream_size,
)

# Sharing turns the forest into a DAG with shared parents (real undirected loops).
# A loop now requires two sub-arguments WITHIN ONE branch to reconverge on a shared
# child (the corrected within-branch-only sharing — it never merges the root's
# separate branches, preserving root d-separation). That needs depth >= 3 inside a
# branch, so a shallow many-branch config (the old max_depth=3, 2+2 branches) rarely
# loops *and* its few loopy graphs blow past ORACLE_NODES. One support + one attack
# branch, each pinned to depth 3 with fan-in and high share_prob, loops densely while
# staying small: 17 of 60 seeds yield a loopy graph <= ORACLE_NODES (nodes 10-15),
# all with the d-sep group count intact at n_support + n_attack = 2.
LOOPY_KW = dict(n_support=1, n_attack=1, min_depth=3, max_depth=3, max_fanin=2,
                fanin_prob=0.7, share_prob=0.85, undercut_prob=0.15)
NOSHARE_KW = dict(n_support=2, n_attack=2, max_depth=3, max_fanin=2, share_prob=0.0)
ORACLE_NODES = 15                      # 2**15 joint enumeration is cheap


def _build(seed, **kw):
    p = StructuralParams(**kw)
    g = ArgumentGenerator(random.Random(seed), p)
    for _ in range(p.n_support):
        g.add_support_branch()
    for _ in range(p.n_attack):
        g.add_attack_branch()
    return g.build()


def _exact_marginals(bn):
    """P(node=1) for every node via one joint enumeration (no evidence)."""
    nodes = bn.nodes
    idx = {n: i for i, n in enumerate(nodes)}
    comp = [bn.compiled_cpd(n) for n in nodes]
    in_pos = [[idx[i] for i in c.inputs] for c in comp]
    tables = [c.log_table for c in comp]
    p1 = np.zeros(len(nodes))
    Z = 0.0
    for asg in itertools.product((0, 1), repeat=len(nodes)):
        lp = 0.0
        for ni in range(len(nodes)):
            lp += tables[ni][tuple(asg[p] for p in in_pos[ni]) + (asg[ni],)]
        w = np.exp(lp)
        Z += w
        for ni in range(len(nodes)):
            if asg[ni] == 1:
                p1[ni] += w
    return {n: p1[idx[n]] / Z for n in nodes}


def _small_args(kw, *, loopy, n_seeds):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(n_seeds):
            arg = _build(s, **kw)
            if len(arg.bn.nodes) > ORACLE_NODES:
                continue
            if loopy and circuit_rank(arg.bn) < 1:
                continue
            if not loopy and not is_polytree(arg.bn):
                continue
            yield arg


def test_loopy_solver_is_exact_on_polytrees():
    seen = 0
    for arg in _small_args(NOSHARE_KW, loopy=False, n_seeds=40):
        ex = _exact_marginals(arg.bn)
        lp = LoopySolver(arg.bn)
        lm = lp.marginals({})
        for n in arg.bn.nodes:
            assert abs(ex[n] - lm[n][1]) < 1e-9
        assert lp.last_converged
        seen += 1
    assert seen >= 10


def test_loopy_solver_converges_and_approximates_exact_on_loops():
    worst, n_loopy = 0.0, 0
    for arg in _small_args(LOOPY_KW, loopy=True, n_seeds=60):
        ex = _exact_marginals(arg.bn)
        lp = LoopySolver(arg.bn)
        lm = lp.marginals({})
        assert lp.last_converged                       # it always settles
        for n in arg.bn.nodes:
            worst = max(worst, abs(ex[n] - lm[n][1]))
        n_loopy += 1
    assert n_loopy >= 5
    # empirically the worst node error across the zoo is ~0.07 (it was ~0.04
    # before the post-build strict classification changed which loopy graphs the
    # seeds sample); the bound has headroom but still fails loudly if loopy BP
    # ever diverges badly on a loop.
    assert worst < 0.09


def test_posterior_range_is_an_outer_bound_on_loops():
    n = 0
    for arg in _small_args(LOOPY_KW, loopy=True, n_seeds=40):
        lo, hi = posterior_range(arg.bn, arg.target)
        p = posterior(arg.bn, arg.target)              # ExactSolver ground truth
        assert lo - 1e-9 <= p <= hi + 1e-9
        n += 1
    assert n >= 3


def test_metrics_seam_runs_on_a_loopy_graph():
    arg = next(_small_args(LOOPY_KW, loopy=True, n_seeds=40), None)
    assert arg is not None
    bn, t = arg.bn, arg.target
    assert circuit_rank(bn) >= 1
    assert max_depth(bn, t) >= 1
    assert upstream_size(bn, t) >= 1
    assert 0.0 <= manipulability(bn, t) <= 1.0
    deltas = group_log_odds_deltas(bn, t)
    assert 0.0 <= concentration_gini(deltas) <= 1.0
    assert 0.0 <= posterior(bn, t) <= 1.0


def test_metrics_posterior_warns_when_loopy_solver_does_not_converge():
    # the "pass LoopySolver for scale" path must surface a non-converged result
    # instead of returning a silent approximation.
    arg = next(_small_args(LOOPY_KW, loopy=True, n_seeds=40), None)
    assert arg is not None

    def solver(bn):
        return LoopySolver(bn, max_iters=1, tol=0.0)   # forced not to converge

    with pytest.warns(UserWarning, match="did not converge"):
        posterior(arg.bn, arg.target, solver=solver)
