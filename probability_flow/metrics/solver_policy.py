"""One place that decides which solver answers for a network, and whether that
answer is **exact**.

Before this existed the rule was spelled out separately in `Argument.solver`, in
`generate()`'s accept filter, and in `_calibrate_root_prior`. They drifted: the
generator screened candidates with one solver while the argument reported with
another, so loopy graphs could ship advertising a posterior they were never
screened on (measured: 5/47 accepted graphs outside their own ±0.02
`target_posterior` band, worst 0.0506). Every caller now goes through
:func:`select_solver`, so screening and reporting agree by construction.

The second return value is the ``is_exact`` flag. The package's discipline is
that an approximate number is **never** presented as ground truth without a
machine-readable marker (`posterior_range` and `reveal_distribution` both carry
one); a `warnings.warn` is not enough, because every batch path suppresses
warnings.

The policy itself:

- **Polytree** → `LoopySolver`. Provably exact there, linear, and one
  propagation answers every node.
- **Loop** → `JunctionTreeSolver`. Exact, and exponential only in *treewidth*,
  which on argument graphs stays tiny however large they grow (per-branch width
  ≤ 6 at `share_prob` 1.0 on 800-node graphs). This replaced the old
  `ExactSolver` fallback, which was `2**n` and hung past ~22 nodes — the reason
  loopy graphs used to force a choice between an exact answer and a tractable
  one.
- **Loop too dense to triangulate** (width past the cap — not reachable from the
  generator, but possible for a hand-built or externally-sourced graph) →
  `LoopySolver` with ``is_exact=False``. The only approximate path left, and it
  is flagged.
"""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

from .loopiness import is_polytree

if TYPE_CHECKING:
    from ..core import BayesianNetwork

# Widest clique the junction tree will build: 2**20 ~ 1M entries. Argument
# graphs measure in the single digits, so this only trips on a pathologically
# dense network.
MAX_JT_WIDTH = 20


def select_solver(bn: "BayesianNetwork", *, warn: bool = True,
                  max_width: int = MAX_JT_WIDTH):
    """``(solver, is_exact)`` — the ground-truth solver for `bn`.

    ``is_exact`` is ``True`` for both the polytree and junction-tree paths (each
    returns the true marginal to floating point) and ``False`` only when the
    network is too dense to triangulate within `max_width` and loopy BP takes
    over. Callers that publish a posterior should record the flag; pass
    ``warn=False`` in bulk paths that report it instead.
    """
    from ..core import LoopySolver
    from ..core.junction_tree import JunctionTreeSolver, TreewidthError

    if is_polytree(bn):
        return LoopySolver(bn), True
    try:
        return JunctionTreeSolver(bn, max_width=max_width), True
    except TreewidthError as exc:
        if warn:
            warnings.warn(
                f"{exc} Falling back to loopy BP, so this network's posterior is "
                "APPROXIMATE — check the is_exact flag rather than relying on "
                "this warning.",
                stacklevel=3,
            )
        return LoopySolver(bn), False
