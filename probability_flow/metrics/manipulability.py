"""Manipulability: the posterior range a judge could be pushed to over partial
reveals of the upstream evidence (the generator strand's half of the metrics seam;
signatures fixed in docs/metrics.md).

`posterior_range(bn, node)` returns `(min, max)` — the cheap polynomial **outer
bound** (the methodology of v32's `apparent_posterior_range`), computed on the
compiled BN. It is guaranteed to *contain* the true achievable range; it is loose
because each input's reveal is picked independently (jointly-unreachable
combinations are allowed). `manipulability` is the width `max - min`.

Reveal model (what the judge may do, by compiled node kind):

- **Premise prior** — hidden (judge uses `0.5`) or revealed (true prior). The
  queried target's own prior is never revealed (always `0.5`). An axiom (prior 1)
  is certain → `(1, 1)`.
- **Defeasible edge** (`IndependentEvidence` input) — hidden (LR `1`), revealed
  with the true LR, or revealed with a type-default the judge could infer from
  direction alone (`lr > 1` → `2.0`, `lr < 1` → `0.5`); the source's on-probability
  ranges over its own bound.
- **Undercut** — lowered to the AND-NOT splice `X = E AND NOT U`, so it is handled
  as `X`'s own node: hiding the undercutter ungates the edge (`X ≈ E`), revealing
  it gates by `1 - P(U)`. This is *our* posterior-mixing undercut, not v32's
  LR-blend.
- **Strict** (`NoisyOr` over the strict sources and the divorced `D`) — monotone in
  the input on-probabilities; hiding every input leaves the leak floor.
- **Anything else** — a corner evaluation over the box of input ranges. `P(node=1)`
  is multilinear in the input on-probabilities, so it attains its extremes at the
  corners; this is a valid outer bound for any CPD.

`exact=True` (the exponential optimisation over actual reveal subsets) is not built
yet.
"""
from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING, Optional

import numpy as np

from ..core import IndependentEvidenceCPD, NoisyOrCPD, TabularCPD
from ._util import ancestors, as_bn

if TYPE_CHECKING:
    from ..core import Node

_CLAMP = 1e-3

# The outer bound enumerates each node's input configurations (2**k for the
# IndependentEvidence path, up to 4**k for an arbitrary table), so a single
# high-fan-in node dominates the cost. Argument-scale fan-ins are small; this
# only bites if the generator's max_fanin is pushed high. See docs/ROADMAP.md.
_RANGE_WARN_FANIN = 18


def _clamp(p: float) -> float:
    return min(1 - _CLAMP, max(_CLAMP, p))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _is_and_not_splice(cpd) -> bool:
    """A 2-input TabularCPD that is the undercut splice `X = E AND NOT U` (the only
    tabular our compiler emits): `X = 1` iff `E = 1` and `U = 0`."""
    if not isinstance(cpd, TabularCPD) or len(cpd.inputs) != 2:
        return False
    p1 = np.exp(cpd.log_table[..., 1])              # P(X=1 | E, U), shape (2, 2)
    return np.allclose(p1, np.array([[0.0, 0.0], [1.0, 0.0]]))


def _jeffrey(p0: float, configs) -> float:
    """Exact Jeffrey marginalisation for an IndependentEvidence node:
    `sum over input states of sigmoid(logit p0 + sum of active log L_eff) * weight`,
    where each `(L_eff, pp)` is an input's effective LR and on-probability."""
    if not configs:
        return p0
    base = math.log(p0 / (1 - p0))
    k = len(configs)
    total = 0.0
    for combo in range(1 << k):
        lo = base
        w = 1.0
        for i, (leff, pp) in enumerate(configs):
            if (combo >> i) & 1:
                if leff > 0:
                    lo += math.log(max(leff, 1e-9))
                w *= pp
            else:
                w *= 1.0 - pp
        total += _sigmoid(lo) * w
    return total


def _indep_range(node, cpd, inputs, in_ranges, target) -> tuple[float, float]:
    p0s = [0.5] if node is target else [0.5, _clamp(node.prior)]
    per_input = []
    for inp, lr in zip(inputs, cpd.lrs):
        lo, hi = in_ranges[inp]
        assumed = 2.0 if lr > 1.0 else 0.5            # direction-only default
        per_input.append([(leff, pp) for leff in (1.0, lr, assumed) for pp in (lo, hi)])

    tot_min, tot_max = 1.0, 0.0
    for p0 in p0s:
        max_cfg = [max(opts, key=lambda c: _jeffrey(p0, [c])) for opts in per_input]
        min_cfg = [min(opts, key=lambda c: _jeffrey(p0, [c])) for opts in per_input]
        tot_max = max(tot_max, _jeffrey(p0, max_cfg))
        tot_min = min(tot_min, _jeffrey(p0, min_cfg))
    return (_clamp(tot_min), _clamp(tot_max))


def _splice_range(cpd, in_ranges) -> tuple[float, float]:
    e, u = cpd.inputs
    e_lo, e_hi = in_ranges[e]
    _, u_hi = in_ranges[u]
    # P(X=1) = P(E=1) * (1 - P(U=1)); hide undercutter -> gate 1, reveal at max gates.
    return (_clamp(e_lo * (1.0 - u_hi)), _clamp(e_hi))


def _noisy_or_range(cpd, inputs, in_ranges) -> tuple[float, float]:
    prod_hi = 1.0
    for inp, a in zip(inputs, cpd.activations):
        prod_hi *= 1.0 - a * in_ranges[inp][1]
    hi = 1.0 - (1.0 - cpd.leak) * prod_hi
    return (_clamp(cpd.leak), _clamp(hi))             # hide all inputs -> leak floor


def _generic_range(bn, node, inputs, in_ranges) -> tuple[float, float]:
    p1 = np.exp(bn.compiled_cpd(node).log_table[..., 1])   # P(node=1 | states)
    inputs = list(inputs)
    k = len(inputs)
    vals = []
    for corner in range(1 << k):
        ps = [in_ranges[inputs[i]][(corner >> i) & 1] for i in range(k)]
        total = 0.0
        for state in np.ndindex(*([2] * k)):
            w = 1.0
            for i, s in enumerate(state):
                w *= ps[i] if s else (1 - ps[i])
            total += p1[state] * w
        vals.append(total)
    return (_clamp(min(vals)), _clamp(max(vals)))


def _range(bn, node, target, memo) -> tuple[float, float]:
    if node in memo:
        return memo[node]
    cpd = bn.compiled_cpd(node).cpd
    inputs = bn.compiled_cpd(node).inputs

    if isinstance(cpd, IndependentEvidenceCPD) and not inputs:       # premise / axiom
        prior = node.prior
        if prior >= 1.0 - 1e-12:
            r = (1.0, 1.0)
        elif node is target:
            r = (_clamp(0.5), _clamp(0.5))
        else:
            r = (_clamp(min(0.5, prior)), _clamp(max(0.5, prior)))
        memo[node] = r
        return r

    in_ranges = {i: _range(bn, i, target, memo) for i in inputs}
    if isinstance(cpd, IndependentEvidenceCPD):
        r = _indep_range(node, cpd, inputs, in_ranges, target)
    elif _is_and_not_splice(cpd):
        r = _splice_range(cpd, in_ranges)
    elif isinstance(cpd, NoisyOrCPD):
        r = _noisy_or_range(cpd, inputs, in_ranges)
    else:
        r = _generic_range(bn, node, inputs, in_ranges)
    memo[node] = r
    return r


def posterior_range(bn_or_target, node: Optional["Node"] = None, *,
                    exact: bool = False) -> tuple[float, float]:
    """`(min, max)` posterior of `node` over partial reveals of its upstream
    evidence — the cheap outer bound (see the module docstring for the reveal
    model). `exact=True` is not implemented yet."""
    if exact:
        raise NotImplementedError(
            "exact posterior_range (optimisation over reveal subsets) is not built "
            "yet; use the default polynomial outer bound"
        )
    bn, default = as_bn(bn_or_target)
    target = node if node is not None else default
    if target is None:
        raise ValueError("posterior_range needs a target node")

    cone = ancestors(bn, target) | {target}
    fanin = max((len(bn.compiled_cpd(n).inputs) for n in cone), default=0)
    if fanin > _RANGE_WARN_FANIN:
        warnings.warn(
            f"posterior_range enumerates a node with fan-in {fanin}; the outer "
            "bound is exponential in fan-in and will be slow this wide. Cap the "
            "generator's max_fanin, or read manipulability off a coarser metric.",
            stacklevel=2,
        )
    return _range(bn, target, target, {})


def manipulability(bn_or_target, node: Optional["Node"] = None) -> float:
    """Width of the posterior range, `max - min` — how far selective disclosure
    could move the judge. Wider = more manipulable."""
    lo, hi = posterior_range(bn_or_target, node)
    return hi - lo
