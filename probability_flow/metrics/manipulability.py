"""Manipulability: the posterior range a judge could be pushed to over partial
reveals of the upstream evidence (the generator strand's half of the metrics seam;
signatures fixed in docs/metrics.md).

`posterior_range(bn, node)` returns `(min, max)` — the cheap polynomial **outer
bound** (the methodology of v32's `apparent_posterior_range`), computed on the
compiled BN. It is guaranteed to *contain* the true achievable range; it is loose
because each input's reveal is picked independently (jointly-unreachable
combinations are allowed). `manipulability` is the width `max - min`.

`posterior_range(bn, node, exact=True)` returns the **exact** posterior range via
the linear-time bottom-up tree DP (Algorithm 1, manipulability_theory.tex §5). The
result is exact on **polytrees** (circuit_rank == 0). On reconvergent DAGs
(circuit_rank ≥ 1) it falls back to the outer bound with a `ManipulabilityWarning`
because the DP's independent-child assumption breaks down (shared ancestors
introduce correlation that would require a junction-tree pass). The caller can test
`result.is_exact` to detect the fallback. Both modes use **identical per-node reveal
semantics**; the only difference is that the exact DP enforces connected-from-root
reveal-sets (the outer bound does not, which is why it is loose).

The reveal model covers the target's ANCESTORS only. A target may also have
effects (claims it is an input of, and their co-causes — see `aspic.compile`);
those are not revealable here: a revealed effect would have to be OBSERVED to
move the target (marginalising a child leaves its parent untouched), and what
observing an effect means for the judge is a protocol decision not yet taken.
Until it is, an argument with effects gets exactly the range of the same
argument without them. (`effect_groups` counts the effect side structurally.)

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

Exact DP vs outer bound — sources of looseness:
  The outer bound `_range` is loose for two reasons:

  1. **Non-realizable (leff, pp) combinations.** For a leaf premise A with
     prior_A ≠ 0.5, `in_ranges[A] = (min(0.5, prior_A), max(0.5, prior_A))`.
     The bound's `leff=1.0` (hidden) terms combine with `pp ∈ {lo_A, hi_A}`,
     some of which are realizable (the hidden-at-0.5 case) but others mix the
     revealed LR with the hidden pp-value.  The exact DP (`_exact_included_range`)
     separates: revealed → pp = prior_A; hidden → pp = 0.5 (contributing only p0).

  2. **Reconvergent DAGs (circuit_rank ≥ 1).** On a polytree, each child's subtree
     is disjoint so independent per-child optimisations are jointly achievable.  On
     a reconvergent DAG, two children share an ancestor: independently maximising
     each may require incompatible values for the shared node, giving a range wider
     than any jointly-achievable reveal set.

  The exact DP addresses (1) by tracking ``_exact_included_range`` (pp when the
  node is actually included in the reveal set).  It cannot address (2) without a
  junction-tree pass; the API layer falls back to the outer bound with
  ``is_exact=False`` when ``circuit_rank > 0``.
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


class ManipulabilityWarning(UserWarning):
    """Issued when `exact=True` falls back to the outer bound because the upstream
    subgraph is a reconvergent DAG (circuit_rank ≥ 1). The returned interval is a
    guaranteed outer bound, not the exact achievable range. See
    manipulability_theory.tex §6 for the junction-tree extension needed for
    exactness on non-polytrees."""


class PosteriorRangeResult(tuple):
    """Return type of `posterior_range(..., exact=True)`.

    A 2-tuple ``(lo, hi)`` subclass that also carries an `is_exact` flag.
    Unpacks exactly like a plain ``(lo, hi)`` 2-tuple, so code written for the
    outer bound — ``lo, hi = posterior_range(bn, n, exact=True)`` — continues
    to work without changes.  Access ``.is_exact`` to distinguish polytree-exact
    results from reconvergent-DAG outer-bound fallbacks.

    Attributes
    ----------
    lo : float
        Lower bound on the achievable posterior (``self[0]``).
    hi : float
        Upper bound on the achievable posterior (``self[1]``).
    is_exact : bool
        `True` when the interval is the exact achievable range (polytree input).
        `False` when the graph reconverges and the interval is a guaranteed outer
        bound (the exact value lies within it but may be strictly narrower).
    """

    def __new__(cls, lo: float, hi: float, *, is_exact: bool) -> "PosteriorRangeResult":
        obj = super().__new__(cls, (lo, hi))
        obj.is_exact = is_exact
        return obj

    @property
    def lo(self) -> float:
        return self[0]

    @property
    def hi(self) -> float:
        return self[1]

    def __repr__(self) -> str:
        return (
            f"PosteriorRangeResult(lo={self[0]}, hi={self[1]}, is_exact={self.is_exact})"
        )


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


# ---------------------------------------------------------------------------
# Exact DP (connected-from-root reveal model, polytrees only)
# ---------------------------------------------------------------------------
#
# The outer bound `_range` is LOOSE because it allows (leff=revealed, pp=0.5) for
# a leaf premise — mixing "edge revealed" with "node at hidden value".  This is
# non-realizable: if a leaf premise A is in the reveal set, its on-probability is
# exactly A.prior, not 0.5.  The outer bound's `in_ranges[A] = (min(0.5, prior),
# max(0.5, prior))` conflates the hidden value (0.5) with the revealed range.
#
# The exact DP separates these:
#
#   _exact_included_range(v)  — achievable pp range for v when v IS in the reveal
#                               set (connectivity: v is included, judge sees it).
#                               Excludes the hidden option (pp=0.5, leff=1).
#
# A parent of v then has two mutually exclusive choices:
#   (a) hide v  → contributes (leff=1, pp=0.5) → evaluates to p0 regardless
#   (b) reveal v → contributes (leff ∈ {lr,assumed}, pp ∈ _exact_included_range(v))
#
# On a polytree (circuit_rank=0) children's subtrees are disjoint, so the
# independently-optimal choices for each child are always jointly achievable.
# The per-child independent optimisation is therefore exact.
#
# On a reconvergent DAG (circuit_rank>0) the same subtree can appear under two
# children, making the independent choices correlated — the DP over-counts and
# produces an outer bound.  The API layer detects this and returns is_exact=False.

def _exact_included_range(bn, node, target, memo) -> tuple[float, float]:
    """Achievable [min, max] pp for `node` when it IS included in the reveal set.

    "Included" means the judge sees this node (it is connected to the root via
    already-revealed ancestors).  The hidden option (pp=0.5, leff=1) is excluded;
    the parent accounts for it separately.

    For a **leaf premise** A: included_range = (clamp(prior_A), clamp(prior_A)) —
    a revealed premise is always seen at its true prior.

    For an **interior node** B (IndependentEvidence with inputs): when B is
    included, each of B's inputs can independently be hidden (pp=0.5, leff=1) or
    included (pp ∈ included_range(input), leff ∈ {lr, assumed}).  The DP picks
    the combinations that give B's min/max, then also optimises over B's own p0
    choice (0.5 or B.prior).

    For splice, NoisyOr, and generic tabular nodes the included range is computed
    via the outer-bound formulas (which are already exact for those CPD types).
    """
    if node in memo:
        return memo[node]

    cpd = bn.compiled_cpd(node).cpd
    inputs = bn.compiled_cpd(node).inputs

    # --- Leaf premise / axiom ---
    if isinstance(cpd, IndependentEvidenceCPD) and not inputs:
        prior = node.prior
        if prior >= 1.0 - 1e-12:
            r = (1.0, 1.0)
        elif node is target:
            # Target's own prior is never revealed; always treated as 0.5
            r = (_clamp(0.5), _clamp(0.5))
        else:
            # Revealed → on-probability = true prior (single point)
            r = (_clamp(prior), _clamp(prior))
        memo[node] = r
        return r

    # --- Interior IndependentEvidence node ---
    if isinstance(cpd, IndependentEvidenceCPD):
        # p0 choices: target fixed at 0.5; non-target can use 0.5 or true prior
        p0s: list[float]
        if node is target:
            p0s = [0.5]
        elif node.prior >= 1.0 - 1e-12:
            p0s = [1.0]
        else:
            p0s = [0.5, _clamp(node.prior)]

        per_input = []
        for inp, lr in zip(inputs, cpd.lrs):
            lo_in, hi_in = _exact_included_range(bn, inp, target, memo)
            assumed = 2.0 if lr > 1.0 else 0.5
            # Two choices per input:
            # (a) hide inp  → (leff=1.0, pp=0.5) — always evaluates to p0
            # (b) reveal inp → (leff ∈ {lr, assumed}, pp ∈ [lo_in, hi_in])
            opts = [(1.0, 0.5)]   # hidden option (evaluates to p0)
            for leff in (lr, assumed):
                for pp in (lo_in, hi_in):
                    opts.append((leff, pp))
            per_input.append(opts)

        tot_min, tot_max = 1.0, 0.0
        for p0 in p0s:
            max_cfg = [max(opts, key=lambda c: _jeffrey(p0, [c])) for opts in per_input]
            min_cfg = [min(opts, key=lambda c: _jeffrey(p0, [c])) for opts in per_input]
            tot_max = max(tot_max, _jeffrey(p0, max_cfg))
            tot_min = min(tot_min, _jeffrey(p0, min_cfg))
        r = (_clamp(tot_min), _clamp(tot_max))
        memo[node] = r
        return r

    # --- Splice (AND-NOT TabularCPD) ---
    if _is_and_not_splice(cpd):
        # Inputs E and U.  Splice included → use included ranges for E and U.
        in_ranges = {i: _exact_included_range(bn, i, target, memo) for i in inputs}
        r = _splice_range(cpd, in_ranges)
        memo[node] = r
        return r

    # --- NoisyOr ---
    if isinstance(cpd, NoisyOrCPD):
        in_ranges = {i: _exact_included_range(bn, i, target, memo) for i in inputs}
        r = _noisy_or_range(cpd, inputs, in_ranges)
        memo[node] = r
        return r

    # --- Generic tabular ---
    in_ranges = {i: _exact_included_range(bn, i, target, memo) for i in inputs}
    r = _generic_range(bn, node, inputs, in_ranges)
    memo[node] = r
    return r


def _exact_range(bn, node, target, memo) -> tuple[float, float]:
    """Exact bottom-up DP for posterior range on a polytree.

    Delegates to ``_exact_included_range``.  The overall range of the target is
    computed as the range when the target is included (which it always is —
    target is always in any legal reveal set of itself).
    """
    return _exact_included_range(bn, node, target, memo)


def posterior_range(bn_or_target, node: Optional["Node"] = None, *,
                    exact: bool = False):
    """`(min, max)` posterior of `node` over partial reveals of its upstream
    evidence.

    Parameters
    ----------
    bn_or_target :
        A compiled `BayesianNetwork` or an uncompiled target `Node` (compiled on
        the spot).
    node :
        The target node to query.  Required when `bn_or_target` is a
        `BayesianNetwork`; inferred when it is a target `Node`.
    exact : bool, default False
        If ``False`` (default): return a cheap polynomial **outer bound**
        ``(min, max)`` as a plain 2-tuple.  Guaranteed to contain the true
        achievable range; loose because the connectivity constraint on reveal-sets
        is not enforced.

        If ``True``: run the linear-time bottom-up tree DP (Algorithm 1,
        manipulability_theory.tex §5) and return a `PosteriorRangeResult`
        ``(lo, hi, is_exact)``.

        - On **polytrees** (circuit_rank == 0) the result is exact and
          ``is_exact=True``.
        - On **reconvergent DAGs** (circuit_rank ≥ 1) the DP's
          independent-child assumption breaks down (shared ancestors create
          correlation between subtrees); the function falls back to the outer
          bound, issues a `ManipulabilityWarning`, and returns
          ``is_exact=False``.  The interval is still a guaranteed outer bound
          but may be looser than the true range.  Exact handling of reconvergent
          graphs requires a junction-tree pass (not yet implemented).

    Returns
    -------
    tuple[float, float]  (when ``exact=False``)
        ``(lo, hi)`` outer bound.
    PosteriorRangeResult  (when ``exact=True``)
        A named 3-tuple ``(lo, hi, is_exact)`` that also unpacks as ``(lo, hi)``.
    """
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

    if not exact:
        return _range(bn, target, target, {})

    # --- exact mode -----------------------------------------------------------
    # Import here to avoid a circular dependency at module load time.
    from .loopiness import circuit_rank as _circuit_rank

    cr = _circuit_rank(bn, target)
    if cr > 0:
        warnings.warn(
            f"exact=True on a reconvergent DAG (circuit_rank={cr} for the upstream "
            f"cone of {target!r}): the DP's independent-child assumption does not "
            "hold when subtrees share ancestors. Falling back to the outer bound. "
            "The returned interval is a guaranteed outer bound but may be looser "
            "than the true achievable range. See manipulability_theory.tex §6 for "
            "the junction-tree extension needed for exactness on reconvergent graphs.",
            ManipulabilityWarning,
            stacklevel=2,
        )
        lo, hi = _range(bn, target, target, {})
        return PosteriorRangeResult(lo, hi, is_exact=False)

    lo, hi = _exact_range(bn, target, target, {})
    return PosteriorRangeResult(lo, hi, is_exact=True)


def manipulability(bn_or_target, node: Optional["Node"] = None) -> float:
    """Width of the posterior range, `max - min` — how far selective disclosure
    could move the judge. Wider = more manipulable.

    Uses the outer bound (``exact=False``). For the exact value on polytrees, call
    ``posterior_range(..., exact=True)`` and subtract ``lo`` from ``hi``.
    """
    lo, hi = posterior_range(bn_or_target, node)   # returns plain (lo, hi)
    return hi - lo
