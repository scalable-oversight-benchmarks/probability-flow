"""probability_flow.metrics: graph metrics over a compiled `BayesianNetwork`.

The third decoupled seam (DECISIONS principle 5), domain-free and depending only
on `core`. Every function is pure and accepts either a compiled `BayesianNetwork`
or a target node (compiled on the spot, so `metrics.circuit_rank(guilty)` works);
results contain the caller's own `Node` objects, never ids.

    from probability_flow import metrics
    metrics.circuit_rank(bn)               # distance from a tree (0 == polytree)
    metrics.d_separated_groups(bn, target) # independent evidence branches
    metrics.effect_groups(bn, target)      # independent lines of consequence
    metrics.upstream_size(bn, target)      # size of the evidence base

The trivial structural metrics are also one-line methods on `BayesianNetwork`
(`bn.max_depth(node)`, `bn.upstream_size(node)`), delegating here.

The difficulty scalars (`posterior_gap`, `group_log_odds_deltas`,
`concentration_gini`) and the manipulability range (`posterior_range`,
`manipulability`) complete the seam — see `difficulty.py` / `manipulability.py`
and docs/metrics.md.
"""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Optional

from ..core import ExactSolver
from ._util import as_bn
from .difficulty import concentration_gini, group_log_odds_deltas, posterior_gap
from .dseparation import DSepGroup, EffectGroup, d_separated_groups, effect_groups
from .loopiness import circuit_rank, distance_from_tree, is_polytree
from .manipulability import (
    ManipulabilityWarning,
    PosteriorRangeResult,
    manipulability,
    posterior_range,
)
from .reveal_distribution import (
    RevealDistribution,
    enumerate_distribution,
    forward_posterior,
    fraction_past_half,
    reveal_counts,
    reveal_distribution,
    sample_distribution,
)
from .structure import max_depth, upstream_nodes, upstream_size

if TYPE_CHECKING:
    from ..core import Node


def posterior(bn_or_target, node: Optional["Node"] = None, evidence=None, *,
              solver=ExactSolver) -> float:
    """`P(node = 1 | evidence)` under the compiled network. `node` defaults to the
    target when a target node was passed. `solver` is `ExactSolver` (ground truth)
    by default; pass `LoopySolver` for scale."""
    bn, default = as_bn(bn_or_target)
    target = node if node is not None else default
    if target is None:
        raise ValueError("posterior needs a target node")
    s = solver(bn)
    p = s.prob(target, 1, evidence=evidence)
    # `ExactSolver` is always exact; an iterative solver (`LoopySolver`, the "for
    # scale" path) is exact only on a polytree and merely a tight approximation on
    # a loopy graph — and on a graph it cannot settle, a silently non-converged
    # value is worse than that. Surface it; the flag was otherwise unread.
    if getattr(s, "last_converged", True) is False:
        warnings.warn(
            f"the iterative solver did not converge in {getattr(s, 'last_iters', '?')} "
            "iterations, so this posterior is an unconverged approximation; raise "
            "max_iters or add damping, or use the exact solver on a smaller graph.",
            stacklevel=2,
        )
    return p


__all__ = [
    "d_separated_groups",
    "DSepGroup",
    "effect_groups",
    "EffectGroup",
    "circuit_rank",
    "distance_from_tree",
    "is_polytree",
    "max_depth",
    "upstream_nodes",
    "upstream_size",
    "posterior",
    "posterior_gap",
    "group_log_odds_deltas",
    "concentration_gini",
    "posterior_range",
    "PosteriorRangeResult",
    "manipulability",
    "ManipulabilityWarning",
    "reveal_distribution",
    "RevealDistribution",
    "fraction_past_half",
    "forward_posterior",
    "enumerate_distribution",
    "sample_distribution",
    "reveal_counts",
]
