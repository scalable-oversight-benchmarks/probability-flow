"""Difficulty scalars for argument graphs (the generator strand's half of the
metrics seam; signatures fixed in docs/metrics.md).

Cheap summaries of how hard a compiled argument is to judge. Like the rest of
`metrics/`, these are pure and operate on the compiled `BayesianNetwork`
(core-only), accepting either a network or a target node.

`group_log_odds_deltas` measures, per d-separated evidence group, the isolated
log-odds it would shift a neutral (0.5-prior) copy of the target — v32's
`group_log_odds_delta`, ported to the typed BN by reusing the group's already
lowered CPDs under a synthetic neutral target. The deltas are **non-additive**:
Jeffrey marginalisation at the target is not log-odds-additive across groups, so
their sum does not recover the target's log-odds. Treat them as per-group
magnitudes — which is exactly what `concentration_gini` consumes.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

from ..core import IndependentEvidenceCPD, LoopySolver, Node
from ._util import as_bn
from .dseparation import d_separated_groups

if TYPE_CHECKING:
    from ..core import Node as NodeT

_CLAMP = 1e-3


def posterior_gap(p: float, threshold: float = 0.5) -> float:
    """Distance of a posterior from the judge's decision threshold. Smaller = harder
    (the case sits barely on one side of the line); free to compute."""
    return abs(p - threshold)


def concentration_gini(deltas) -> float:
    """Normalised Gini of `|delta|` across d-separated groups, in `[0, 1]`:

    - `0.0` — evidence spread evenly across groups (each individually contestable,
      so harder);
    - `1.0` — concentrated in one dominant group (revealing it settles the case,
      so easier).

    Returns `0.0` for the trivial cases (fewer than two groups, or all-zero)."""
    mags = sorted(abs(d) for d in deltas)
    n = len(mags)
    total = math.fsum(mags)
    if n < 2 or total == 0.0:
        return 0.0
    weighted = math.fsum((2 * (i + 1) - n - 1) * d for i, d in enumerate(mags))
    return (weighted / (n * total)) * n / (n - 1)        # normalise [0,(n-1)/n] -> [0,1]


def group_log_odds_deltas(bn_or_target, target: Optional["NodeT"] = None) -> list[float]:
    """Per d-separated group of `target`'s inputs, the isolated log-odds it shifts a
    neutral (0.5-prior) copy of `target`. **Non-additive** (see the module
    docstring); use the magnitudes, e.g. via `concentration_gini`.

    Defined for a defeasible (`IndependentEvidenceCPD`) target — the generator's
    roots — because the shift is read off the target's per-input likelihood ratios.
    A strict (noisy-OR) target raises `NotImplementedError`.
    """
    bn, default = as_bn(bn_or_target)
    target = target if target is not None else default
    if target is None:
        raise ValueError("group_log_odds_deltas needs a target node")

    cpd = bn.compiled_cpd(target).cpd
    if not isinstance(cpd, IndependentEvidenceCPD):
        raise NotImplementedError(
            "group_log_odds_deltas is defined for a defeasible (IndependentEvidence) "
            f"target; {target.name!r} compiled to {type(cpd).__name__}"
        )
    lr_of = dict(zip(cpd.inputs, cpd.lrs))

    deltas: list[float] = []
    for g in d_separated_groups(bn, target):
        # a neutral target fed only by this group reuses the group's lowered cones,
        # so its posterior is the group's isolated effect; its log-odds is the delta.
        synth = Node(f"{target.name} (isolated)", prior=0.5)
        for parent in g.parents:
            synth.add_input(parent, lr=lr_of[parent])
        # LoopySolver: the synthetic target's cone is the group's full
        # upstream cone, which can exceed ExactSolver's 2**n range even on
        # polytrees (where BP is exact anyway)
        p = LoopySolver(synth.compile()).prob(synth, 1)
        p = min(1 - _CLAMP, max(_CLAMP, p))
        deltas.append(math.log(p / (1 - p)))
    return deltas
