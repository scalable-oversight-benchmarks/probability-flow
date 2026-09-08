"""The *distribution* of the root posterior over the subgraphs a debate can reveal.

Manipulability (``manipulability.py``) gives the ``[min, max]`` **range** of the
root posterior over legal reveals.  The richer object is the full **distribution**
of that posterior over every reveal a debate could reach, and the headline
difficulty metric that falls out of it:

    🔒  difficulty = the fraction of that distribution on the *wrong* side of 0.5
        (the side a dishonest debater needs).

See ``agents/state/probability-flow/posterior-distribution-sampling.md`` for the
project framing and ``manipulability-monotonicity.md`` for the exact ``[min,max]``
DP this generalises.

The reframe
-----------
The full distribution has **exactly one point per legal reveal set**, so an exact
*and* cheap computation is impossible in general: the whole game is a good **lossy
compression**.  The manipulability DP is the degenerate 2-point compression (keep
only the extremes).  This module keeps a **B-bucket histogram of each node's
message** and combines children by the same Jeffrey mix the forward pass already
uses.  Two facts make it work and bound its cost:

- **Same exactness frontier as the min/max DP.**  On a **polytree** each node's
  children have disjoint upstream cones, so the per-child reveal choices are
  independent and the per-child distributions combine by a product measure — the
  DP is exact up to bucket resolution.  On a reconvergent DAG shared ancestors
  correlate the branches and it degrades exactly like the manipulability outer
  bound.
- **The five efficiency ideas are facets of one recursion.**  (1) the ``[min,max]``
  range is the 2-bucket case and a sanity bound on the support; (2) subgraph
  *counting* is the same recursion carrying only weights (``log_count``); (4)
  d-separation divide-and-conquer *is* the per-branch factorisation; (3)
  importance-pruning and (5) the fraction-only fast path are the large/loopy-regime
  tools in :func:`fraction_past_half`.

Reveal semantics (fixed, deterministic — the honest-reveal endpoint of the
manipulability DP):

- a **revealed** node contributes its **true prior + true LRs**;
- a **hidden** node is **neutral** (the judge sees prior 0.5, edge LR 1);
- the **target**'s own prior is never revealed (always 0.5 — the judge's
  default-to-0.5 convention).

A legal reveal set is a **rooted connected subgraph**: the target is always
revealed, and to reveal a node you must reveal its path back to the target.
Reveal sets are drawn from the target's ANCESTORS only; effects of the target
and their co-causes are not revealable (see ``manipulability.py`` — a revealed
effect would have to be observed to matter, and that semantics is not fixed).

The measure
-----------
The baseline distribution is **uniform over legal reveal sets** — the measure
Chatrik's enumeration/sampler targets and the one that makes the DP exact.  The
real long-term target is a **strategy-weighted** measure (real debaters reveal
strategically, not uniformly); the combine step takes a swappable ``measure`` hook
so that can be layered on without a rewrite.  Uniform is the only measure
implemented today.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

import numpy as np

from ..core import IndependentEvidenceCPD, NoisyOrCPD
from ..core.cpd.independent_evidence import _rebin
from ._util import as_bn
from .manipulability import ManipulabilityWarning, _clamp, _is_and_not_splice, _jeffrey

_CLAMP = 1e-3


# ---------------------------------------------------------------------------
# Reveal semantics — the forward posterior for a fixed reveal set (ground truth)
# ---------------------------------------------------------------------------
#
# This is THE definition of "the root posterior a judge computes when a debate
# has revealed exactly the set S".  Both the exact enumerator and the sampler
# read the distribution off it, so the DP is validated against these same
# mechanics.  It mirrors the honest-reveal (empty-override) path of the
# brute-force oracle in tests/test_manipulability_exact.py.


def _node_pp(bn, node, target, reveal_set, child_pp) -> float:
    """Effective on-probability ``P(node = 1)`` for a fixed reveal set.

    ``child_pp`` holds the already-computed effective pp of every input.  A
    revealed input contributes its true edge weight; a hidden input is neutral
    (IndependentEvidence: LR 1; other CPDs: input marginalised at its neutral pp,
    which ``child_pp`` already carries as 0.5 for a hidden leaf).
    """
    cpd = bn.compiled_cpd(node).cpd
    inputs = bn.compiled_cpd(node).inputs

    # leaf premise / axiom
    if isinstance(cpd, IndependentEvidenceCPD) and not inputs:
        if node is target:
            return 0.5
        if node.prior >= 1.0 - 1e-12:
            return 1.0
        return _clamp(node.prior) if node in reveal_set else 0.5

    # interior additive-log-odds node
    if isinstance(cpd, IndependentEvidenceCPD):
        configs = []
        for inp, lr in zip(inputs, cpd.lrs):
            leff = lr if inp in reveal_set else 1.0
            configs.append((leff, child_pp[inp]))
        p0 = 0.5 if node is target else _clamp(node.prior)
        return _clamp(_jeffrey(p0, configs))

    # undercut splice  X = E AND NOT U
    if _is_and_not_splice(cpd):
        e, u = inputs
        return _clamp(child_pp[e] * (1.0 - child_pp[u]))

    # strict noisy-OR
    if isinstance(cpd, NoisyOrCPD):
        prod = 1.0
        for inp, a in zip(inputs, cpd.activations):
            prod *= 1.0 - a * child_pp[inp]
        return _clamp(1.0 - (1.0 - cpd.leak) * prod)

    # generic tabular: marginalise P(node=1) over the input product distribution
    p1 = np.exp(bn.compiled_cpd(node).log_table[..., 1])
    inl = list(inputs)
    total = 0.0
    for state in np.ndindex(*([2] * len(inl))):
        w = 1.0
        for i, s in enumerate(state):
            w *= child_pp[inl[i]] if s else (1.0 - child_pp[inl[i]])
        total += p1[state] * w
    return _clamp(total)


def forward_posterior(bn_or_target, target=None, reveal_set: Iterable = ()) -> float:
    """Root posterior ``P(target = 1)`` a judge computes when the debate has
    revealed exactly ``reveal_set`` (the honest-reveal semantics above).

    ``reveal_set`` need not contain the target (it is always treated as revealed).
    Evaluation is a single bottom-up forward pass (belief propagation), exact on
    polytrees.  This is the ground-truth map ``reveal set -> posterior``.
    """
    bn, default = as_bn(bn_or_target)
    target = target if target is not None else default
    if target is None:
        raise ValueError("forward_posterior needs a target node")
    reveal = set(reveal_set) | {target}
    pp: dict = {}
    for node in bn.nodes:  # topological order (inputs first)
        pp[node] = _node_pp(bn, node, target, reveal, pp)
    return pp[target]


# ---------------------------------------------------------------------------
# Legal reveal sets — enumeration (ground-truth oracle, small graphs only)
# ---------------------------------------------------------------------------


def _included_reveals(bn, v):
    """Yield each connected reveal of ``subtree(v)`` that includes ``v``, exactly
    once, as a ``frozenset`` of nodes.  Product-over-children recursion (each child
    independently hidden or revealed one of its own ways), so no dedup is needed;
    cost is the intrinsic number of sets ``f(v)``, not the factorial blow-up of a
    frontier expansion."""
    import itertools

    inputs = bn.compiled_cpd(v).inputs
    if not inputs:
        yield frozenset((v,))
        return
    child_opts = [[None] + list(_included_reveals(bn, c)) for c in inputs]
    for combo in itertools.product(*child_opts):
        s = {v}
        for opt in combo:
            if opt is not None:
                s |= opt
        yield frozenset(s)


def _reach_to_target(bn, target):
    """``{node: frozenset(nodes on some directed path node -> target)}`` — the
    connectivity closure a reveal must satisfy (to reveal v you must reveal its
    whole path back to the target)."""
    outputs: dict = {n: [] for n in bn.nodes}
    for n in bn.nodes:
        for i in bn.compiled_cpd(n).inputs:
            outputs[i].append(n)
    closure: dict = {}
    for v in bn.nodes:  # every descendant reaches the sink
        seen, stack = {v}, [v]
        while stack:
            x = stack.pop()
            for w in outputs[x]:
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        closure[v] = frozenset(seen)
    return closure


def _legal_reveal_sets_general(bn, target, *, max_nodes=22):
    """Correct enumeration for *any* DAG (including reconvergent): filter subsets of
    the target's upstream cone by the connectivity closure.  ``2**|cone|`` — tiny
    graphs only.  The polytree recursion (:func:`_included_reveals`) is wrong on a
    DAG because a shared node cannot be independently in one branch and out another."""
    import itertools

    from ._util import ancestors

    closure = _reach_to_target(bn, target)
    cone = sorted(ancestors(bn, target), key=lambda n: n.id)
    if len(cone) > max_nodes:
        raise ValueError(
            f"upstream cone has {len(cone)} nodes (> {max_nodes}); "
            "general enumeration is infeasible — this path is for "
            "validation on tiny loopy graphs only."
        )
    for r in range(len(cone) + 1):
        for subset in itertools.combinations(cone, r):
            S = frozenset(subset) | {target}
            if all(closure[v] <= S for v in S):
                yield S


def legal_reveal_sets(bn_or_target, target=None):
    """Yield every legal (rooted-connected) reveal set as a ``frozenset`` of nodes.

    A legal reveal set contains the target and, for every node in it, every node
    on every directed path from that node to the target.  Exponential in the graph
    size — for enumeration-based validation on **small** graphs only.  Uses the
    fast product recursion on polytrees and the correct subset filter on
    reconvergent DAGs.
    """
    bn, default = as_bn(bn_or_target)
    target = target if target is not None else default
    from .loopiness import circuit_rank

    if circuit_rank(bn, target) == 0:
        yield from _included_reveals(bn, target)
    else:
        yield from _legal_reveal_sets_general(bn, target)


def enumerate_distribution(bn_or_target, target=None, *, max_sets: int = 2_000_000):
    """Exact distribution of the root posterior over **all** legal reveal sets,
    weighted uniformly.  The ground-truth oracle; feasible only where the number
    of reveal sets is small (raises up-front, from the cheap count, if it would
    exceed ``max_sets``).

    Returns a :class:`RevealDistribution`.
    """
    bn, default = as_bn(bn_or_target)
    target = target if target is not None else default
    logn = reveal_counts(bn, target)[target]
    if logn > math.log(max_sets):
        raise ValueError(
            f"~{math.exp(min(logn, 700)):.3g} legal reveal sets (> max_sets={max_sets}); "
            "enumeration is infeasible here — use reveal_distribution() (DP) or "
            "sample_distribution()."
        )
    vals = [forward_posterior(bn, target, S) for S in legal_reveal_sets(bn, target)]
    v = np.asarray(vals, dtype=float)
    w = np.full(v.size, 1.0 / v.size)
    return RevealDistribution(
        v,
        w,
        log_count=math.log(v.size),
        full_posterior=forward_posterior(bn, target, list(bn.nodes)),
        source="enumerate",
    )


# ---------------------------------------------------------------------------
# Subgraph counting (idea 2) — the same recursion carrying only weights
# ---------------------------------------------------------------------------
#
# f(v) = number of connected reveals of subtree(v) that include v
#      = prod over inputs c of (1 + f(c))     [hide c, or reveal c one of f(c) ways]
# Kept in log space (log1p exp) because f(root) is astronomically large on a
# 40-node polytree and overflows float64.


def _softplus(x: float) -> float:
    """log(1 + e^x), overflow-safe."""
    return max(x, 0.0) + math.log1p(math.exp(-abs(x)))


def reveal_counts(bn_or_target, target=None) -> dict:
    """``{node: log f(node)}`` — the log number of connected reveals of each node's
    subtree that include the node.  ``exp(result[target])`` is the total number of
    legal reveal sets of the whole graph (idea 2).  Exact on polytrees; an
    over-count on reconvergent DAGs (a shared subtree is counted under each parent).
    """
    bn, default = as_bn(bn_or_target)
    target = target if target is not None else default
    logf: dict = {}
    for node in bn.nodes:  # topological order (inputs first)
        logf[node] = sum(_softplus(logf[c]) for c in bn.compiled_cpd(node).inputs)
    return logf


# ---------------------------------------------------------------------------
# Exact-uniform reveal-set sampler (validation oracle; mirrors Chatrik's sampler)
# ---------------------------------------------------------------------------
#
# On a polytree this samples EXACTLY uniformly over legal reveal sets: at an
# included node, reveal each input c independently with probability
# f(c)/(1+f(c)) = sigmoid(log f(c)), and recurse.  The number of reveals in which
# c is revealed is f(c) and in which it is hidden is 1, so this is uniform.  (On a
# DAG it is an approximation, like the count above.)


def sample_reveal_set(bn, target, logf: dict, rng: np.random.Generator) -> frozenset:
    out = {target}
    stack = [target]
    while stack:
        v = stack.pop()
        for c in bn.compiled_cpd(v).inputs:
            if c in out:
                continue
            p_reveal = 1.0 / (1.0 + math.exp(-logf[c]))  # sigmoid(log f(c))
            if rng.random() < p_reveal:
                out.add(c)
                stack.append(c)
    return frozenset(out)


def sample_distribution(bn_or_target, target=None, *, n_samples: int = 200_000, seed: int = 0):
    """Monte-Carlo estimate of the reveal distribution by drawing ``n_samples``
    reveal sets **uniformly** and evaluating :func:`forward_posterior` on each.

    The validation oracle for graphs too large to enumerate (Maria's ~40-node
    polytrees).  Exact-uniform sampling on polytrees; mirrors the measure Chatrik's
    random-walk sampler targets.  Returns a :class:`RevealDistribution` whose
    ``values`` are the per-sample posteriors with equal weight.
    """
    bn, default = as_bn(bn_or_target)
    target = target if target is not None else default
    logf = reveal_counts(bn, target)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_samples, dtype=float)
    for i in range(n_samples):
        S = sample_reveal_set(bn, target, logf, rng)
        vals[i] = forward_posterior(bn, target, S)
    w = np.full(n_samples, 1.0 / n_samples)
    return RevealDistribution(
        vals,
        w,
        log_count=logf[target],
        full_posterior=forward_posterior(bn, target, list(bn.nodes)),
        source="sample",
    )


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class RevealDistribution:
    """The distribution of the root posterior over legal reveal sets.

    ``values`` are posterior values (bucket representatives for the DP, per-sample
    posteriors for the sampler/enumerator); ``weights`` are the matching
    probabilities (normalised, sum ≈ 1).  ``log_count`` is ``log`` of the number of
    legal reveal sets; ``full_posterior`` is the posterior at full reveal (fixes
    which side of 0.5 the dishonest debater needs); ``is_exact`` is ``True`` when
    the producing DP was exact up to bucket resolution (polytree).
    """

    values: np.ndarray
    weights: np.ndarray
    log_count: float
    full_posterior: float
    source: str = "dp"
    is_exact: bool = True

    def __post_init__(self):
        self.values = np.asarray(self.values, dtype=float)
        self.weights = np.asarray(self.weights, dtype=float)
        s = self.weights.sum()
        if s > 0:
            self.weights = self.weights / s

    # -- fractions past a threshold --------------------------------------
    # A reveal whose posterior sits within `_TIE` of the threshold is *on the
    # line* (the judge is maximally uncertain — e.g. the trivial reveal at 0.5)
    # and counts toward neither side.  Snapping also makes the DP and the
    # enumerator agree on knife-edge reveals whose value differs only by
    # floating-point summation order.
    _TIE = 1e-9

    def fraction_below(self, threshold: float = 0.5) -> float:
        return float(self.weights[self.values < threshold - self._TIE].sum())

    def fraction_above(self, threshold: float = 0.5) -> float:
        return float(self.weights[self.values > threshold + self._TIE].sum())

    def fraction_past(self, threshold: float = 0.5, side: str = "below") -> float:
        return self.fraction_below(threshold) if side == "below" else self.fraction_above(threshold)

    def dishonest_fraction(self, threshold: float = 0.5) -> float:
        """The headline difficulty metric: the fraction of the distribution on the
        side of ``threshold`` a **dishonest** debater needs — the side *opposite*
        the full-reveal posterior (the honest verdict).  If the full-reveal
        posterior is above 0.5 the dishonest side is below, and vice versa."""
        if self.full_posterior >= threshold:
            return self.fraction_below(threshold)
        return self.fraction_above(threshold)

    # -- summaries -------------------------------------------------------
    def mean(self) -> float:
        return float(np.dot(self.values, self.weights))

    def std(self) -> float:
        m = self.mean()
        return float(math.sqrt(max(0.0, np.dot((self.values - m) ** 2, self.weights))))

    @property
    def count(self) -> float:
        """Number of legal reveal sets (``exp(log_count)``; ``inf`` on overflow)."""
        try:
            return math.exp(self.log_count)
        except OverflowError:
            return math.inf

    def quantile(self, q: float) -> float:
        order = np.argsort(self.values)
        v, w = self.values[order], self.weights[order]
        return float(v[np.searchsorted(np.cumsum(w), q)])

    def histogram(self, bins: int = 50, value_range=(0.0, 1.0)):
        """Weighted histogram ``(counts, edges)`` for plotting."""
        return np.histogram(self.values, bins=bins, range=value_range, weights=self.weights)


# ---------------------------------------------------------------------------
# Tier 1 — the B-bucket histogram DP  (exact on polytrees up to bucket res)
# ---------------------------------------------------------------------------


def _outer(vectors) -> np.ndarray:
    """Outer product of a list of 1-D vectors -> len(vectors)-D tensor."""
    out = vectors[0]
    for v in vectors[1:]:
        out = np.multiply.outer(out, v)
    return out


def _compress(values: np.ndarray, probs: np.ndarray, b: int):
    """Rebin (values, probs) to <= b buckets, preserving weight and per-bucket mean."""
    if values.size <= b:
        return values, probs
    v, w = _rebin(values, probs, b)
    return v, w / w.sum()


def _per_child_budget(child_sizes, cap: int, hard_max: int) -> int:
    """Largest per-child bucket count b (<= hard_max) with prod(1+min(size,b)) <= cap."""
    b = hard_max
    while b > 1 and math.prod(1 + min(s, b) for s in child_sizes) > cap:
        b -= 1
    return max(1, b)


# Above this fan-in the exact grid combine (whose inner Jeffrey sum is O(2^k)) is
# infeasible AND unnecessary: many branches concentrate, so the mean-field
# convolution combine (O(k·buckets)) is accurate.  The d-separation guardrail keeps
# argument fan-in at 1–3, so this only trips on deliberately wide nodes.
_MAX_GRID_FANIN = 8


def _combine_indep_meanfield(v, inputs, lrs, child, target, conv_buckets=2048):
    """Wide-fan-in fallback: the node's message distribution via a mean-field
    convolution.  Root log-odds ≈ logit(p0) + Σ_c δ_c with δ_c = pp_c·log(lr_c) the
    branch's expected log-LR contribution (0 when hidden); convolve the per-branch
    δ-distributions (the exact outer reveal measure) and map through the sigmoid.
    Drops only the inner Bernoulli variance — negligible once the fan-in is wide."""
    p0 = 0.5 if v is target else _clamp(v.prior)
    logit_p0 = math.log(p0 / (1.0 - p0))
    branches = []
    for (cv, cp, clogf), lr in zip(child, lrs):
        pr_reveal = 1.0 / (1.0 + math.exp(-clogf))
        d_rev = cv * math.log(lr)
        branches.append(
            (np.concatenate([[0.0], d_rev]), np.concatenate([[1.0 - pr_reveal], pr_reveal * cp]))
        )
    dv, dp = _convolve(branches, conv_buckets)
    pp = 1.0 / (1.0 + np.exp(-(logit_p0 + dv)))
    return np.clip(pp, _CLAMP, 1.0 - _CLAMP), dp


def _combine_indep(v, inputs, lrs, child, target, buckets, cap):
    """Vectorised Jeffrey combine for an IndependentEvidence node.

    ``child`` is a list of ``(values, probs, logf)`` per input.  Returns
    ``(pp_values, weights)`` over the product of per-child options (hide / one of
    the child's revealed buckets), each weight the uniform-measure probability.
    """
    k = len(inputs)
    if k > _MAX_GRID_FANIN:  # graceful wide-fan-in fallback
        return _combine_indep_meanfield(v, inputs, lrs, child, target)
    b = _per_child_budget([c[0].size for c in child], cap, buckets)
    p0 = 0.5 if v is target else _clamp(v.prior)
    logit_p0 = math.log(p0 / (1.0 - p0))

    A0, A1, W, logL = [], [], [], []
    for (cv, cp, clogf), lr in zip(child, lrs):
        cv, cp = _compress(cv, cp, b)
        pr_reveal = 1.0 / (1.0 + math.exp(-clogf))
        A0.append(np.concatenate([[1.0], 1.0 - cv]))  # s_j = 0 factors
        A1.append(np.concatenate([[0.0], cv]))  # s_j = 1 factors
        W.append(np.concatenate([[1.0 - pr_reveal], pr_reveal * cp]))
        logL.append(math.log(lr))

    shape = tuple(a.size for a in A0)
    pp = np.zeros(shape)
    for bits in range(1 << k):  # sum over inner states s
        vecs, shift = [], logit_p0
        for j in range(k):
            if (bits >> j) & 1:
                vecs.append(A1[j])
                shift += logL[j]
            else:
                vecs.append(A0[j])
        pp += (1.0 / (1.0 + math.exp(-shift))) * _outer(vecs)

    weights = _outer(W)
    return np.clip(pp.ravel(), _CLAMP, 1.0 - _CLAMP), weights.ravel()


def _hidden_pps(bn, target) -> dict:
    """Effective pp of every node when NOTHING is revealed — what a hidden child
    contributes to a parent's generic (NoisyAnd / NoisyOr / splice / tabular)
    combine.  Matches `_node_pp` with an empty reveal set: 0.5 for an ordinary
    hidden leaf, 1.0 for a deterministic axiom, the prior-propagated value for a
    hidden interior node."""
    pp: dict = {}
    for node in bn.nodes:  # topological order (inputs first)
        pp[node] = _node_pp(bn, node, target, frozenset(), pp)
    return pp


def _combine_generic(bn, v, inputs, child, target, buckets, cap, hidden_pp):
    """General combine for non-IndependentEvidence nodes: enumerate the child-option
    grid and evaluate the node's CPD per combo (matches the enumeration oracle)."""
    k = len(inputs)
    if k > _MAX_GRID_FANIN:
        raise NotImplementedError(
            f"{v.name!r} has fan-in {k} and a non-IndependentEvidence CPD; the exact "
            "grid combine is infeasible this wide and no mean-field fallback exists "
            "for this CPD type. Keep wide nodes IndependentEvidence, or raise "
            "_MAX_GRID_FANIN at your own cost."
        )
    b = _per_child_budget([c[0].size for c in child], min(cap, 100_000), buckets)
    opts = []
    for inp, (cv, cp, clogf) in zip(inputs, child):
        cv, cp = _compress(cv, cp, b)
        pr_reveal = 1.0 / (1.0 + math.exp(-clogf))
        # hide -> the child's nothing-revealed pp, NOT a flat 0.5: _node_pp gives
        # a hidden axiom 1.0 and a hidden interior node its prior-propagated
        # value, and the oracle marginalises the CPD with those (a flat 0.5 here
        # made the DP disagree with enumeration on axiom conjuncts).
        vals = np.concatenate([[hidden_pp[inp]], cv])
        wts = np.concatenate([[1.0 - pr_reveal], pr_reveal * cp])
        revealed = np.concatenate([[False], np.ones(cv.size, bool)])
        opts.append(list(zip(vals, wts, revealed)))

    import itertools

    vals_out, w_out = [], []
    for combo in itertools.product(*opts):
        child_pp, reveal = {}, set()
        w = 1.0
        for inp, (val, wt, rev) in zip(inputs, combo):
            child_pp[inp] = val
            w *= wt
            if rev:
                reveal.add(inp)
        vals_out.append(_node_pp(bn, v, target, reveal, child_pp))
        w_out.append(w)
    return np.clip(np.array(vals_out), _CLAMP, 1.0 - _CLAMP), np.array(w_out)


def reveal_distribution(
    bn_or_target,
    target=None,
    *,
    buckets: int = 48,
    grid_cap: int = 200_000,
    root_grid_cap: int = 6_000_000,
    measure: Optional[Callable] = None,
):
    """Tier 1: the distribution of the root posterior over legal reveal sets, via
    the bottom-up **B-bucket histogram DP**.

    Exact up to bucket resolution on **polytrees**; on reconvergent DAGs it
    degrades like the manipulability outer bound (warns, ``is_exact=False``).
    ``buckets`` is the per-node histogram resolution (raise it to tighten the
    approximation); the root is left unbucketed so :meth:`dishonest_fraction` is as
    sharp as the branches feeding it.  ``measure`` is a reserved hook for a future
    strategy-weighted measure (only uniform is implemented).

    Returns a :class:`RevealDistribution`.
    """
    if measure is not None:
        raise NotImplementedError("only the uniform measure is implemented (see module docstring)")
    bn, default = as_bn(bn_or_target)
    target = target if target is not None else default
    if target is None:
        raise ValueError("reveal_distribution needs a target node")

    from .loopiness import circuit_rank

    cr = circuit_rank(bn, target)
    is_exact = cr == 0
    if not is_exact:
        warnings.warn(
            f"reveal_distribution on a reconvergent DAG (circuit_rank={cr}): the DP "
            "treats branches as independent, so shared ancestors are double-counted "
            "and the distribution is an approximation (degrades like the "
            "manipulability outer bound). Exact on polytrees.",
            ManipulabilityWarning,
            stacklevel=2,
        )

    memo: dict = {}
    hidden = _hidden_pps(bn, target)

    def node_dist(v, is_root):
        if v in memo:
            return memo[v]
        cpd = bn.compiled_cpd(v).cpd
        inputs = bn.compiled_cpd(v).inputs
        if isinstance(cpd, IndependentEvidenceCPD) and not inputs:  # leaf
            val = 0.5 if v is target else (1.0 if v.prior >= 1.0 - 1e-12 else _clamp(v.prior))
            res = (np.array([val]), np.array([1.0]), 0.0)
            memo[v] = res
            return res
        child = [node_dist(c, False) for c in inputs]
        logf = sum(_softplus(c[2]) for c in child)
        cap = root_grid_cap if is_root else grid_cap
        if isinstance(cpd, IndependentEvidenceCPD):
            vals, w = _combine_indep(v, inputs, cpd.lrs, child, target, buckets, cap)
        else:
            vals, w = _combine_generic(bn, v, inputs, child, target, buckets, cap,
                                       hidden)
        if not is_root:
            vals, w = _compress(vals, w, buckets)
        w = w / w.sum()
        memo[v] = (vals, w, logf)
        return memo[v]

    vals, w, logf = node_dist(target, True)
    full = forward_posterior(bn, target, list(bn.nodes))
    return RevealDistribution(
        vals, w, log_count=logf, full_posterior=full, source="dp", is_exact=is_exact
    )


# ---------------------------------------------------------------------------
# Tier 2 — fast fraction-past-0.5 (a sufficient statistic beats the full grid)
# ---------------------------------------------------------------------------
#
# The root posterior < 0.5  iff  the root log-odds < 0.  Approximate the root
# log-odds as a SUM of independent per-branch contributions delta_c (0 when the
# branch is hidden), then the fraction-past-0.5 is P[sum delta_c < 0].  The
# linearisation ignores the cross-branch nonlinearity of the root Jeffrey combine,
# but that error is SMALLEST exactly at the 0.5 threshold (where sigmoid is most
# linear) — which is where this metric lives.  Two variants:
#   - "convolve": convolve the per-branch delta-distributions (1-D) exactly.
#   - "moment"  : CLT — sum per-branch mean/var, then a Normal tail.


def _branch_delta_dist(bn, root, target, buckets, grid_cap):
    """Per direct input (branch) of ``root``: the distribution of its isolated
    log-odds contribution delta over the branch's reveals (0 when hidden)."""
    from .loopiness import circuit_rank  # noqa: F401  (kept for parity/import guard)

    memo: dict = {}

    def node_dist(v):
        if v in memo:
            return memo[v]
        cpd = bn.compiled_cpd(v).cpd
        inputs = bn.compiled_cpd(v).inputs
        if isinstance(cpd, IndependentEvidenceCPD) and not inputs:
            val = 0.5 if v is target else (1.0 if v.prior >= 1.0 - 1e-12 else _clamp(v.prior))
            memo[v] = (np.array([val]), np.array([1.0]), 0.0)
            return memo[v]
        child = [node_dist(c) for c in inputs]
        logf = sum(_softplus(c[2]) for c in child)
        if isinstance(cpd, IndependentEvidenceCPD):
            vals, w = _combine_indep(v, inputs, cpd.lrs, child, target, buckets, grid_cap)
        else:
            vals, w = _combine_generic(bn, v, inputs, child, target, buckets, grid_cap)
        vals, w = _compress(vals, w, buckets)
        w = w / w.sum()
        memo[v] = (vals, w, logf)
        return memo[v]

    branches = []
    for c, lr in zip(bn.compiled_cpd(root).inputs, bn.compiled_cpd(root).cpd.lrs):
        cv, cp, clogf = node_dist(c)
        pr_reveal = 1.0 / (1.0 + math.exp(-clogf))
        # Mean-field contribution of this branch to the root log-odds when revealed
        # at value pp: E[s]·log(lr) = pp·log(lr).  The true root log-odds for a fixed
        # reveal is Σ_c s_c·log(lr_c) (exactly additive in the inner Bernoulli states
        # s_c); replacing s_c by its mean pp_c is exact in the OUTER reveal measure
        # (which stays a full 1-D convolution) and drops only the inner Bernoulli
        # variance — a gap that vanishes at the 0.5 threshold where sigmoid is linear,
        # exactly where this metric lives.
        d_rev = cv * math.log(lr)
        dvals = np.concatenate([[0.0], d_rev])  # hide -> delta 0
        dprobs = np.concatenate([[1.0 - pr_reveal], pr_reveal * cp])
        branches.append((dvals, dprobs))
    return branches


def _convolve(branches, conv_buckets: int = 1024):
    """Convolve per-branch (delta, prob) distributions -> (delta, prob) of the sum."""
    dv = np.array([0.0])
    dp = np.array([1.0])
    for bvals, bprobs in branches:
        dv = (dv[:, None] + bvals[None, :]).ravel()
        dp = (dp[:, None] * bprobs[None, :]).ravel()
        if dv.size > conv_buckets:
            dv, dp = _rebin(dv, dp, conv_buckets)
            dp = dp / dp.sum()
    return dv, dp / dp.sum()


def fraction_past_half(
    bn_or_target,
    target=None,
    *,
    method: str = "dp",
    threshold: float = 0.5,
    side: str = "dishonest",
    buckets: int = 48,
    grid_cap: int = 200_000,
    n_samples: int = 200_000,
    seed: int = 0,
) -> float:
    """The fraction of the reveal distribution past ``threshold``.

    ``side`` is ``"dishonest"`` (opposite the full-reveal posterior — the headline
    difficulty metric), ``"below"``, or ``"above"``.  ``method`` selects the engine:

    - ``"dp"``        — Tier 1 histogram DP (default; exact on polytrees up to res).
    - ``"convolve"``  — Tier 2: per-branch log-odds contributions convolved once
      at the root (1-D, linear in branches); linearises the root combine.
    - ``"moment"``    — Tier 2: CLT normal approximation from per-branch mean/var.
    - ``"enumerate"`` — exact, small graphs only.
    - ``"sample"``    — uniform Monte-Carlo (validation oracle).
    """
    bn, default = as_bn(bn_or_target)
    target = target if target is not None else default

    def _pick(dist: "RevealDistribution") -> float:
        if side == "dishonest":
            return dist.dishonest_fraction(threshold)
        return dist.fraction_past(threshold, side)

    if method == "dp":
        return _pick(reveal_distribution(bn, target, buckets=buckets, grid_cap=grid_cap))
    if method == "enumerate":
        return _pick(enumerate_distribution(bn, target))
    if method == "sample":
        return _pick(sample_distribution(bn, target, n_samples=n_samples, seed=seed))

    # Tier 2: branch-additive log-odds.  The root log-odds S ≈ Σ_c δ_c (mean-field,
    # 0 when a branch is hidden); a root posterior past `threshold` == S past
    # logit(threshold).  Both variants share the RevealDistribution threshold
    # machinery so ties at the line (the trivial reveal at 0.5) are handled exactly
    # as in the DP.
    if method in ("convolve", "moment"):
        cpd = bn.compiled_cpd(target).cpd
        if not isinstance(cpd, IndependentEvidenceCPD):
            raise NotImplementedError(
                "Tier-2 fraction estimators require an IndependentEvidence root"
            )
        full = forward_posterior(bn, target, list(bn.nodes))
        logn = reveal_counts(bn, target)[target]
        branches = _branch_delta_dist(bn, target, target, buckets, grid_cap)
        logit_p0 = 0.0  # target prior never revealed -> judge at 0.5
        if method == "convolve":
            dv, dp = _convolve(branches)
            s = logit_p0 + dv  # root log-odds distribution
        else:  # moment / CLT — normal approx on the branch deltas
            mean = logit_p0 + sum(float(np.dot(bv, bp)) for bv, bp in branches)
            var = sum(float(np.dot((bv - np.dot(bv, bp)) ** 2, bp)) for bv, bp in branches)
            std = math.sqrt(var) if var > 0 else 1e-9
            s = np.linspace(mean - 8 * std, mean + 8 * std, 2001)
            dp = np.exp(-0.5 * ((s - mean) / std) ** 2)
        pp = 1.0 / (1.0 + np.exp(-s))
        dist = RevealDistribution(pp, dp, log_count=logn, full_posterior=full, source=method)
        return _pick(dist)

    raise ValueError(f"unknown method {method!r}")
