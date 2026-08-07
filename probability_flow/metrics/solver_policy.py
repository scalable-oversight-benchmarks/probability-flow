"""One place that decides which solver answers for a network, and whether that
answer is **exact**.

The policy is tiered: **exact where exactness is cheap, approximate where it is
not, and always say which you got.**

| topology | solver | `is_exact` |
|---|---|---|
| polytree | `LoopySolver` | `True` — BP is provably exact on a singly-connected graph, and linear |
| loop, ≤ `EXACT_MAX_NODES` | `ExactSolver` | `True` |
| loop, larger | `LoopySolver` | `False` |

Why a threshold at all: small graphs are usually *illustrative* — a walkthrough,
a demo, a hand-built example — and an answer that is off in the fourth decimal
is confusing there for no benefit. Large loopy graphs are the opposite: brute
force is `2**n`, so an exact answer is not slow, it is absent (11 s at 21 nodes,
doubling per node). A default that never returns is worse than one that is off
by a few percent, so past the threshold we take loopy BP's fixed point — which
the topology zoo puts at 3–5% worst case on these graphs, not growing with size
or circuit rank.

Why **16**: that is where a single exact solve is still sub-second (~0.35 s;
18 nodes is 1.4 s and 21 is 11 s). Illustrative graphs are 5–15 nodes and sit
comfortably inside it. The old threshold of 22 was charging 11 seconds for
precision nobody had asked for.

Why the flag matters: the threshold is then a documented *performance* decision
rather than a hidden *semantic* one. `posterior_range` and `reveal_distribution`
already carry `is_exact`; a `warnings.warn` is not enough on its own, because
every batch path suppresses warnings. Callers that publish a posterior should
record the flag beside it.

One rule for callers, and the reason this module exists at all: **screen with
the solver you will report with.** `generate()` used to screen candidates with
one solver while `Argument.posterior()` reported with another, so accepted loopy
graphs could ship advertising a posterior they had never been screened against
(measured: 5/47 outside their own ±0.02 `target_posterior` band, worst 0.0506).
Everything now routes through `select_solver`, so the two agree by construction.
"""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

from .loopiness import is_polytree

if TYPE_CHECKING:
    from ..core import BayesianNetwork

# Largest loopy network still solved exactly by brute force. Chosen so a single
# solve stays sub-second; cost doubles per node past it. See the module docstring.
EXACT_MAX_NODES = 16


def select_solver(bn: "BayesianNetwork", *, warn: bool = True):
    """``(solver, is_exact)`` — the ground-truth solver for `bn`, per the tiered
    policy in the module docstring.

    ``is_exact`` is ``True`` on every polytree (BP is exact there) and on a loop
    small enough for brute force; ``False`` only when the network is a loop past
    ``EXACT_MAX_NODES`` and loopy BP's approximate fixed point takes over. Pass
    ``warn=False`` in bulk paths that report the flag instead of relying on the
    warning.
    """
    from ..core import ExactSolver, LoopySolver

    if is_polytree(bn):
        return LoopySolver(bn), True
    n = len(bn.nodes)
    if n <= EXACT_MAX_NODES:
        return ExactSolver(bn), True
    if warn:
        warnings.warn(
            f"non-polytree network with {n} nodes: brute-force enumeration is "
            f"2**{n} and only viable up to {EXACT_MAX_NODES} nodes, so this "
            "posterior comes from loopy BP and is APPROXIMATE (a few percent on "
            "argument-shaped graphs). Check the is_exact flag rather than relying "
            "on this warning, or solve explicitly with ExactSolver if you need "
            "exactness and can afford it.",
            stacklevel=3,
        )
    return LoopySolver(bn), False


def screening_solver(bn: "BayesianNetwork"):
    """The **cheap** solver used to screen generator candidates: always
    `LoopySolver`, exact on polytrees and a fast approximation on loops.

    Screening cannot use :func:`select_solver` directly. Calibration bisects up
    to 60 times *per candidate*, inside a rejection loop of up to 200 attempts,
    so an exact screen costs ~76 s per candidate and can reach hours per graph
    (versus 0.077 s for BP — a 987× per-solve gap at 21 nodes). Instead the
    generator screens cheaply and then **confirms the single accepted candidate**
    with :func:`select_solver`, re-checking it against the posterior targets. One
    exact solve per accepted graph, rather than 60 per candidate, and the
    reported value is the one that was checked.
    """
    from ..core import LoopySolver

    return LoopySolver(bn)
