"""Tests for `posterior_range(..., exact=True)` — the exact manipulability DP.

Correctness is established by brute-force enumeration:
  for each legal (connected-from-root) reveal set S
    for each revealed-node leff choice in {lr, assumed}
      evaluate the posterior bottom-up using the same Jeffrey mechanics
  then compare min/max to the DP.

Key design facts (see manipulability_theory.tex §5 and
manipulability-monotonicity.md):

- On a **polytree** (circuit_rank == 0) every pair of distinct children of any
  node has strictly disjoint upstream cones.  The independently-optimal leff/pp
  choices for each child are therefore always JOINTLY achievable via a legal
  connected-from-root reveal set.  The outer-bound `_range` computation is exact
  on polytrees; `exact=True` runs the same computation and attaches `is_exact=True`.

- The "hidden" option for a child always evaluates to the parent's own prior p0
  (since `_jeffrey(p0, [(1.0, pp)]) == p0` for any pp).  This is correctly captured
  by the `leff=1.0` terms already present in `_indep_range`.

- On a **reconvergent DAG** (circuit_rank >= 1), `exact=True` falls back to the
  outer bound with `is_exact=False` and a `ManipulabilityWarning`.
"""
from __future__ import annotations

import itertools
import math
import warnings
from typing import Optional

import numpy as np
import pytest

from probability_flow.aspic import Conclusion, Premise
from probability_flow.core import IndependentEvidenceCPD, NoisyOrCPD, Node, TabularCPD
from probability_flow.metrics._util import ancestors, as_bn
from probability_flow.metrics.loopiness import circuit_rank
from probability_flow.metrics.manipulability import (
    ManipulabilityWarning,
    PosteriorRangeResult,
    _jeffrey,
    posterior_range,
)

_CLAMP = 1e-3
_ATOL = 1e-9


# ---------------------------------------------------------------------------
# Brute-force oracle
# ---------------------------------------------------------------------------

def _clamp(p: float) -> float:
    return min(1 - _CLAMP, max(_CLAMP, p))


def _legal_reveal_sets(bn, target):
    """Enumerate all legal (connected-from-root) reveal sets for `target`.

    A legal reveal set is a set of upstream nodes S (always including `target`)
    such that for every v in S, every intermediate node on every directed path
    from v to `target` is also in S.  Equivalently: S is a downward-closed set
    in the ancestor partial order, expanded from the target side.

    Yields frozensets of nodes (each containing `target`).
    """
    # We build legal sets by expanding downward from the target.  The target
    # is always in every non-empty reveal set.  For each node already in the
    # set, we can optionally add each of its inputs (children in the argument
    # direction).

    def _expand(current_set, frontier):
        """Yield all subsets of the upstream cone reachable by expanding frontier."""
        yield frozenset(current_set)
        for node in sorted(frontier, key=lambda n: n.id):
            if node in current_set:
                continue
            new_inputs = set(bn.compiled_cpd(node).inputs)
            new_frontier = (frontier - {node}) | (new_inputs - current_set - {node})
            yield from _expand(current_set | {node}, new_frontier)

    # Deduplicate (different expansion orderings can yield the same set)
    seen = set()
    root_inputs = set(bn.compiled_cpd(target).inputs)
    for s in _expand({target}, root_inputs):
        if s not in seen:
            seen.add(s)
            yield s


def _eval_node_for_S(bn, node, target, reveal_set, child_values, leff_override):
    """Evaluate node's *effective* on-probability given a specific reveal set S
    and leff assignments for each (node, input) pair.

    child_values : dict[Node, float] — previously computed effective pp for each input.
    leff_override : dict[(Node, Node), float] — (parent, child) → leff to use.
    Returns a float in [0, 1].
    """
    cpd = bn.compiled_cpd(node).cpd
    inputs = bn.compiled_cpd(node).inputs

    if isinstance(cpd, IndependentEvidenceCPD) and not inputs:          # leaf
        if node is target:
            return 0.5
        if node.prior >= 1.0 - 1e-12:
            return 1.0
        # Revealed = its prior; hidden = 0.5
        return node.prior if node in reveal_set else 0.5

    if isinstance(cpd, IndependentEvidenceCPD):
        configs = []
        for inp, lr in zip(inputs, cpd.lrs):
            pp = child_values[inp]
            if inp in reveal_set:
                leff = leff_override.get((node, inp), lr)
            else:
                leff = 1.0
            configs.append((leff, pp))
        p0 = 0.5 if node is target else node.prior
        return _jeffrey(p0, configs)

    # Splice (TabularCPD AND-NOT)
    if isinstance(cpd, TabularCPD) and len(inputs) == 2:
        p1t = np.exp(cpd.log_table[..., 1])
        if np.allclose(p1t, np.array([[0.0, 0.0], [1.0, 0.0]])):
            e, u = inputs
            pe = child_values[e]
            pu = child_values[u]
            return _clamp(pe * (1.0 - pu))

    # NoisyOr
    if isinstance(cpd, NoisyOrCPD):
        val = 1.0 - cpd.leak
        for inp, a in zip(inputs, cpd.activations):
            pp = child_values[inp]
            val *= (1.0 - a * pp)
        return _clamp(1.0 - (1.0 - cpd.leak) * val / (1.0 - cpd.leak)
                      if cpd.leak < 1 else cpd.leak)

    # Generic tabular: evaluate marginal P(node=1)
    p1 = np.exp(cpd.log_table[..., 1])
    input_list = list(inputs)
    k = len(input_list)
    total = 0.0
    for state in np.ndindex(*([2] * k)):
        w = 1.0
        for i, s in enumerate(state):
            pp = child_values[input_list[i]]
            w *= pp if s else (1.0 - pp)
        total += p1[state] * w
    return _clamp(total)


def _noisy_or_eval(cpd, inputs, child_values):
    """P(NoisyOr=1) given child probabilities."""
    prod = 1.0
    for inp, a in zip(inputs, cpd.activations):
        prod *= 1.0 - a * child_values[inp]
    return _clamp(1.0 - (1.0 - cpd.leak) * prod)


def _posterior_for_reveal_and_config(bn, target, reveal_set, leff_override, p0_override):
    """Compute P(target=1) for a specific reveal set + leff + p0 configuration.

    leff_override : dict[(Node, Node), float] — (parent, child) → leff.
    p0_override   : dict[Node, float] — node → prior to use (0.5 or node.prior).
    Evaluation is bottom-up (bn.nodes in topological order, inputs first).
    """
    child_values: dict = {}
    for node in bn.nodes:
        cpd = bn.compiled_cpd(node).cpd
        inputs = bn.compiled_cpd(node).inputs

        if isinstance(cpd, IndependentEvidenceCPD) and not inputs:
            if node is target:
                child_values[node] = 0.5
            elif node.prior >= 1.0 - 1e-12:
                child_values[node] = 1.0
            else:
                child_values[node] = node.prior if node in reveal_set else 0.5
            continue

        if isinstance(cpd, IndependentEvidenceCPD):
            configs = []
            for inp, lr in zip(inputs, cpd.lrs):
                pp = child_values[inp]
                leff = leff_override.get((node, inp), lr) if inp in reveal_set else 1.0
                configs.append((leff, pp))
            p0 = p0_override.get(node, node.prior) if node is not target else 0.5
            child_values[node] = _jeffrey(p0, configs)
            continue

        # Splice (AND-NOT tabular)
        if isinstance(cpd, TabularCPD) and len(inputs) == 2:
            p1t = np.exp(cpd.log_table[..., 1])
            if np.allclose(p1t, np.array([[0.0, 0.0], [1.0, 0.0]])):
                e, u = inputs
                pe = child_values[e]
                pu = child_values[u]
                child_values[node] = _clamp(pe * (1.0 - pu))
                continue

        # NoisyOr
        if isinstance(cpd, NoisyOrCPD):
            child_values[node] = _noisy_or_eval(cpd, inputs, child_values)
            continue

        # Generic tabular
        p1 = np.exp(cpd.log_table[..., 1])
        input_list = list(inputs)
        k = len(input_list)
        total = 0.0
        for state in np.ndindex(*([2] * k)):
            w = 1.0
            for i, s in enumerate(state):
                pp = child_values[input_list[i]]
                w *= pp if s else (1.0 - pp)
            total += p1[state] * w
        child_values[node] = _clamp(total)

    return child_values[target]


def _leff_options_for_node(bn, node, reveal_set):
    """Enumerate all (leff-override dicts) for a node's revealed inputs.

    Each revealed input gets to choose from {lr, assumed} as its leff.
    Returns a list of dicts {(node, inp): leff}.
    """
    cpd = bn.compiled_cpd(node).cpd
    inputs = bn.compiled_cpd(node).inputs
    if not isinstance(cpd, IndependentEvidenceCPD):
        return [{}]   # no leff choice for non-IndepEvidence CPDs
    choices = []
    for inp, lr in zip(inputs, cpd.lrs):
        if inp in reveal_set:
            assumed = 2.0 if lr > 1.0 else 0.5
            choices.append([((node, inp), lr), ((node, inp), assumed)])
        # hidden inputs: no choice needed (leff=1 fixed)
    if not choices:
        return [{}]
    result = []
    for combo in itertools.product(*choices):
        result.append(dict(combo))
    return result


def _p0_options_for_node(bn, node, target):
    """Enumerate p0 choices for an interior IndependentEvidence node.

    The outer bound tries p0 ∈ {0.5, node.prior} for non-target nodes (reflecting
    whether the node's own prior is disclosed or hidden — see `_indep_range`).
    Target nodes always use p0=0.5.
    """
    cpd = bn.compiled_cpd(node).cpd
    if not isinstance(cpd, IndependentEvidenceCPD):
        return [{node: 0.5}]  # not applicable; use dummy
    if not bn.compiled_cpd(node).inputs:
        return [{node: 0.5}]  # leaf — no p0 choice (prior is already in the leaf value)
    if node is target:
        return [{node: 0.5}]
    prior = node.prior
    if prior >= 1.0 - 1e-12:
        return [{node: 1.0}]
    return [{node: 0.5}, {node: float(_clamp(prior))}]


def brute_force_range(bn, target):
    """Brute-force (min, max) posterior by enumerating all legal reveal sets and
    all (leff, p0) configurations for revealed IndependentEvidence nodes.

    This is the correctness oracle for the exact DP on polytrees.

    Algorithm:
      for each legal reveal set S (connected from target):
        for each leff ∈ {lr, assumed} per revealed IndependentEvidence input:
          for each p0 ∈ {0.5, node.prior} per non-target interior node in S:
            compute P(target=1)
            update running min / max
    """
    run_min, run_max = 1.0, 0.0

    for S in _legal_reveal_sets(bn, target):
        # leff configs: per (parent, input) pair for revealed inputs
        per_node_leff = []
        for node in bn.nodes:
            if node in S:
                per_node_leff.append(_leff_options_for_node(bn, node, S))
            else:
                per_node_leff.append([{}])

        # p0 configs: per node for interior IndependentEvidence nodes in S
        per_node_p0 = []
        for node in bn.nodes:
            if node in S:
                per_node_p0.append(_p0_options_for_node(bn, node, target))
            else:
                per_node_p0.append([{}])

        for leff_combo in itertools.product(*per_node_leff):
            leff_override: dict = {}
            for d in leff_combo:
                leff_override.update(d)

            for p0_combo in itertools.product(*per_node_p0):
                p0_override: dict = {}
                for d in p0_combo:
                    p0_override.update(d)

                p = _posterior_for_reveal_and_config(
                    bn, target, S, leff_override, p0_override
                )
                run_min = min(run_min, p)
                run_max = max(run_max, p)

    return (_clamp(run_min), _clamp(run_max))


# ---------------------------------------------------------------------------
# Helpers to build test graphs
# ---------------------------------------------------------------------------

def _build_single_node():
    """Bare target — no upstream evidence."""
    c = Conclusion("C", prior=0.5)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return c


def _build_chain(lr_a=9.0, lr_b=3.0, prior_a=0.5):
    """A → B → C (C is target). Pure support chain."""
    c = Conclusion("C", prior=0.5)
    b = Conclusion("B", prior=0.5)
    a = Premise("A", prior=prior_a)
    b.support(a, lr=lr_a)
    c.support(b, lr=lr_b)
    return c


def _build_mixed(lr_sup=6.0, lr_reb=0.2, prior=0.5):
    """Target C has one support input E_sup and one rebut input E_reb."""
    c = Conclusion("C", prior=0.5)
    e_sup = Premise("E_sup", prior=prior)
    e_reb = Premise("E_reb", prior=prior)
    c.support(e_sup, lr=lr_sup)
    c.rebut(e_reb, lr=lr_reb)
    return c


def _build_tree_fanout():
    """Target T ← B1 ← A1, T ← B2 ← A2.  Two independent support branches."""
    t = Conclusion("T", prior=0.5)
    b1 = Conclusion("B1", prior=0.5)
    b2 = Conclusion("B2", prior=0.5)
    a1 = Premise("A1", prior=0.4)
    a2 = Premise("A2", prior=0.6)
    b1.support(a1, lr=4.0)
    b2.support(a2, lr=2.0)
    t.support(b1, lr=3.0)
    t.support(b2, lr=5.0)
    return t


def _build_reconvergent():
    """Diamond: shared A feeds both B (support) and C (support), both feed D.
    Circuit rank = 1 in the upstream cone of D.

       A
      / \\
     B   C
      \\ /
       D (target)
    """
    a = Premise("A", prior=0.5)
    b = Conclusion("B", prior=0.5)
    c = Conclusion("C", prior=0.5)
    d = Conclusion("D", prior=0.5)
    b.support(a, lr=4.0)
    c.support(a, lr=3.0)
    d.support(b, lr=5.0)
    d.support(c, lr=2.0)
    return d


# ---------------------------------------------------------------------------
# Tests: single node
# ---------------------------------------------------------------------------

class TestSingleNode:
    def test_exact_returns_posterior_range_result(self):
        target = _build_single_node()
        result = posterior_range(target, exact=True)
        assert isinstance(result, PosteriorRangeResult)

    def test_exact_single_node_is_point(self):
        """No upstream evidence → range is a point at 0.5."""
        target = _build_single_node()
        result = posterior_range(target, exact=True)
        assert result.is_exact is True
        assert np.isclose(result.lo, result.hi, atol=_ATOL)
        assert np.isclose(result.lo, 0.5, atol=1e-2)   # clamped near 0.5

    def test_exact_unpacks_as_two_tuple(self):
        """PosteriorRangeResult unpacks as (lo, hi) for backward compatibility."""
        target = _build_single_node()
        lo, hi = posterior_range(target, exact=True)
        assert lo <= hi

    def test_exact_matches_outer_bound(self):
        target = _build_single_node()
        lo_e, hi_e = posterior_range(target, exact=True)
        lo_b, hi_b = posterior_range(target)
        assert np.isclose(lo_e, lo_b, atol=_ATOL)
        assert np.isclose(hi_e, hi_b, atol=_ATOL)


# ---------------------------------------------------------------------------
# Tests: pure support chain (polytree, 3 nodes)
# ---------------------------------------------------------------------------

class TestChain:
    """A → B → C (all support).  Polytree; exact = outer bound = brute-force."""

    def _graph(self):
        return _build_chain()

    def test_is_polytree(self):
        target = self._graph()
        bn, _ = as_bn(target)
        assert circuit_rank(bn, target) == 0

    def test_exact_is_true(self):
        result = posterior_range(self._graph(), exact=True)
        assert result.is_exact is True

    def test_exact_matches_outer_bound(self):
        target = self._graph()
        lo_e, hi_e = posterior_range(target, exact=True)
        lo_b, hi_b = posterior_range(target)
        assert np.isclose(lo_e, lo_b, atol=_ATOL)
        assert np.isclose(hi_e, hi_b, atol=_ATOL)

    def test_exact_matches_brute_force(self):
        target = self._graph()
        bn, _ = as_bn(target)
        lo_e, hi_e = posterior_range(bn, target, exact=True)
        lo_bf, hi_bf = brute_force_range(bn, target)
        assert np.isclose(lo_e, lo_bf, atol=1e-6), f"lo mismatch: {lo_e:.6f} vs {lo_bf:.6f}"
        assert np.isclose(hi_e, hi_bf, atol=1e-6), f"hi mismatch: {hi_e:.6f} vs {hi_bf:.6f}"

    def test_interval_contains_true_posterior(self):
        from probability_flow.metrics import posterior
        target = self._graph()
        bn, _ = as_bn(target)
        lo, hi = posterior_range(bn, target, exact=True)
        p_true = posterior(bn, target)
        assert lo <= p_true + 1e-9
        assert p_true - 1e-9 <= hi

    def test_chain_with_asymmetric_prior(self):
        """Same structure but A has prior != 0.5."""
        target = _build_chain(prior_a=0.3)
        bn, _ = as_bn(target)
        lo_e, hi_e = posterior_range(bn, target, exact=True)
        lo_bf, hi_bf = brute_force_range(bn, target)
        assert np.isclose(lo_e, lo_bf, atol=1e-6)
        assert np.isclose(hi_e, hi_bf, atol=1e-6)


# ---------------------------------------------------------------------------
# Tests: mixed support + rebut (polytree)
# ---------------------------------------------------------------------------

class TestMixed:
    """Target with one support and one rebut input."""

    def _graph(self):
        return _build_mixed()

    def test_is_polytree(self):
        target = self._graph()
        bn, _ = as_bn(target)
        assert circuit_rank(bn, target) == 0

    def test_exact_is_true(self):
        result = posterior_range(self._graph(), exact=True)
        assert result.is_exact is True

    def test_exact_matches_outer_bound(self):
        target = self._graph()
        lo_e, hi_e = posterior_range(target, exact=True)
        lo_b, hi_b = posterior_range(target)
        assert np.isclose(lo_e, lo_b, atol=_ATOL)
        assert np.isclose(hi_e, hi_b, atol=_ATOL)

    def test_exact_matches_brute_force(self):
        target = self._graph()
        bn, _ = as_bn(target)
        lo_e, hi_e = posterior_range(bn, target, exact=True)
        lo_bf, hi_bf = brute_force_range(bn, target)
        assert np.isclose(lo_e, lo_bf, atol=1e-6), f"lo: {lo_e:.6f} vs {lo_bf:.6f}"
        assert np.isclose(hi_e, hi_bf, atol=1e-6), f"hi: {hi_e:.6f} vs {hi_bf:.6f}"

    def test_range_is_wider_than_single_input(self):
        """Mixed support+rebut should give a wider range than support-only."""
        sup_only = Conclusion("S", prior=0.5)
        sup_only.support(Premise("E", 0.5), lr=6.0)
        lo_s, hi_s = posterior_range(sup_only)

        mixed = _build_mixed()
        lo_m, hi_m = posterior_range(mixed, exact=True)

        assert (hi_m - lo_m) >= (hi_s - lo_s) - 1e-9


# ---------------------------------------------------------------------------
# Tests: tree fan-out (polytree, 5 nodes)
# ---------------------------------------------------------------------------

class TestTreeFanout:
    """T ← B1 ← A1, T ← B2 ← A2.  Two independent support branches."""

    def _graph(self):
        return _build_tree_fanout()

    def test_is_polytree(self):
        target = self._graph()
        bn, _ = as_bn(target)
        assert circuit_rank(bn, target) == 0

    def test_exact_is_subset_of_outer_bound(self):
        """Exact range must be contained within (or equal to) the outer bound."""
        target = self._graph()
        lo_e, hi_e = posterior_range(target, exact=True)
        lo_b, hi_b = posterior_range(target)
        assert lo_e >= lo_b - 1e-9, f"lo_e={lo_e:.6f} < lo_b={lo_b:.6f}"
        assert hi_e <= hi_b + 1e-9, f"hi_e={hi_e:.6f} > hi_b={hi_b:.6f}"

    def test_exact_matches_brute_force(self):
        target = self._graph()
        bn, _ = as_bn(target)
        lo_e, hi_e = posterior_range(bn, target, exact=True)
        lo_bf, hi_bf = brute_force_range(bn, target)
        assert np.isclose(lo_e, lo_bf, atol=1e-5), f"lo: {lo_e:.6f} vs {lo_bf:.6f}"
        assert np.isclose(hi_e, hi_bf, atol=1e-5), f"hi: {hi_e:.6f} vs {hi_bf:.6f}"

    def test_is_exact_true(self):
        result = posterior_range(self._graph(), exact=True)
        assert result.is_exact is True


# ---------------------------------------------------------------------------
# Tests: reconvergent DAG
# ---------------------------------------------------------------------------

class TestReconvergent:
    """Diamond graph: circuit_rank = 1.  exact=True should warn and return
    is_exact=False, falling back to the outer bound."""

    def _graph(self):
        return _build_reconvergent()

    def test_circuit_rank_positive(self):
        target = self._graph()
        bn, _ = as_bn(target)
        assert circuit_rank(bn, target) >= 1

    def test_exact_issues_warning(self):
        target = self._graph()
        with pytest.warns(ManipulabilityWarning, match="reconvergent"):
            result = posterior_range(target, exact=True)

    def test_exact_returns_is_exact_false(self):
        target = self._graph()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ManipulabilityWarning)
            result = posterior_range(target, exact=True)
        assert isinstance(result, PosteriorRangeResult)
        assert result.is_exact is False

    def test_fallback_equals_outer_bound(self):
        """The fallback should return exactly the outer bound values."""
        target = self._graph()
        lo_b, hi_b = posterior_range(target)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ManipulabilityWarning)
            lo_e, hi_e = posterior_range(target, exact=True)
        assert np.isclose(lo_e, lo_b, atol=_ATOL)
        assert np.isclose(hi_e, hi_b, atol=_ATOL)

    def test_outer_bound_contains_true_posterior(self):
        """The outer bound (returned for reconvergent case) must still contain the
        true posterior."""
        from probability_flow.metrics import posterior
        target = self._graph()
        bn, _ = as_bn(target)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ManipulabilityWarning)
            lo, hi = posterior_range(bn, target, exact=True)
        p_true = posterior(bn, target)
        assert lo <= p_true + 1e-9
        assert p_true - 1e-9 <= hi


# ---------------------------------------------------------------------------
# Tests: backward compatibility — exact=False still works as before
# ---------------------------------------------------------------------------

class TestBackwardCompat:
    """exact=False must still return a plain 2-tuple, not PosteriorRangeResult."""

    def test_exact_false_returns_plain_tuple(self):
        target = _build_chain()
        result = posterior_range(target)
        assert isinstance(result, tuple)
        assert not isinstance(result, PosteriorRangeResult)
        lo, hi = result
        assert lo <= hi

    def test_exact_false_unchanged_for_biomarker(self):
        """The biomarker numbers from test_manipulability.py must be unaffected."""
        biomarker = Conclusion("Biomarker elevated", prior=0.5)
        lab = biomarker.support(Premise("Lab reading", 0.5), lr=18)
        biomarker.undercut(lab, by=Premise("Equipment fault", 0.1))
        arg = biomarker.assemble()
        lo, hi = posterior_range(arg.bn, arg.target)
        assert np.isclose(lo, 0.5, atol=1e-9)
        expected_hi = 0.5 * (18 / 19) + 0.25
        assert np.isclose(hi, expected_hi, atol=1e-6)


# ---------------------------------------------------------------------------
# Tests: PosteriorRangeResult API
# ---------------------------------------------------------------------------

class TestPosteriorRangeResult:
    def test_named_attributes(self):
        target = _build_chain()
        result = posterior_range(target, exact=True)
        assert hasattr(result, "lo")
        assert hasattr(result, "hi")
        assert hasattr(result, "is_exact")

    def test_unpack_as_two_tuple(self):
        target = _build_chain()
        lo, hi = posterior_range(target, exact=True)   # unpack ignores is_exact
        assert isinstance(lo, float)
        assert isinstance(hi, float)
        assert lo <= hi

    def test_access_is_exact_via_attribute(self):
        target = _build_chain()
        result = posterior_range(target, exact=True)
        assert result.lo <= result.hi
        assert result.is_exact is True

    def test_is_exact_false_on_reconvergent(self):
        target = _build_reconvergent()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ManipulabilityWarning)
            result = posterior_range(target, exact=True)
        assert result.is_exact is False


# ---------------------------------------------------------------------------
# Tests: ManipulabilityWarning is exported from metrics
# ---------------------------------------------------------------------------

def test_warning_and_result_importable_from_metrics():
    from probability_flow.metrics import ManipulabilityWarning as MW
    from probability_flow.metrics import PosteriorRangeResult as PRR
    assert MW is ManipulabilityWarning
    assert PRR is PosteriorRangeResult


# ---------------------------------------------------------------------------
# Tests: numerical spot-checks for simple cases
# ---------------------------------------------------------------------------

class TestNumerical:
    """Manually derived expected values as a regression anchor."""

    def test_single_support_leaf(self):
        """Target C ← E (support, lr=9, prior_E=0.5).

        Hidden E: P(C) = 0.5
        Revealed E at lr=9, pp=0.5: P(C) = sigmoid(log(9))*0.5 + sigmoid(0)*0.5
                                           = (9/10)*0.5 + 0.5*0.5 = 0.45+0.25=0.70
        Revealed E at assumed=2.0, pp=0.5: (2/3)*0.5 + (1/3)*0.5 = 0.5
        Max = 0.70 (lr=9 wins), min = 0.5 (hidden wins).
        """
        c = Conclusion("C", prior=0.5)
        c.support(Premise("E", prior=0.5), lr=9)
        arg = c.assemble()
        lo, hi = posterior_range(arg.bn, arg.target, exact=True)
        assert np.isclose(lo, 0.5, atol=1e-6), f"lo={lo}"
        assert np.isclose(hi, 0.5 * (9/10) + 0.5 * 0.5, atol=1e-6), f"hi={hi}"

    def test_single_rebut_leaf(self):
        """Target C ← E (rebut, lr=0.1, prior_E=0.5).

        Hidden E: P(C) = 0.5
        Revealed E at lr=0.1, pp=0.5: sigmoid(log(0.1))*0.5 + sigmoid(0)*0.5
                                       = (0.1/1.1)*0.5 + 0.5*0.5 ≈ 0.0455+0.25=0.295
        Revealed E at assumed=0.5, pp=0.5: sigmoid(log(0.5))*0.5 + 0.5*0.5
                                           = (0.5/1.5)*0.5 + 0.25 ≈ 0.167+0.25=0.417
        Min = 0.295 (lr=0.1 wins for minimum), max = 0.5 (hidden wins for maximum).
        """
        c = Conclusion("C", prior=0.5)
        c.rebut(Premise("E", prior=0.5), lr=0.1)
        arg = c.assemble()
        lo, hi = posterior_range(arg.bn, arg.target, exact=True)
        # hidden wins for maximum (0.5), revealed at true lr wins for minimum
        expected_lo = 0.5 * (0.1 / 1.1) + 0.5 * 0.5   # ≈ 0.295
        assert np.isclose(hi, 0.5, atol=1e-6), f"hi={hi}"
        assert np.isclose(lo, expected_lo, atol=1e-5), f"lo={lo}, expected={expected_lo}"

    def test_exact_tighter_not_wider_than_bound(self):
        """exact=True should give a range no wider than the outer bound on any graph."""
        for builder in [_build_chain, _build_mixed, _build_tree_fanout]:
            target = builder()
            lo_b, hi_b = posterior_range(target)
            lo_e, hi_e = posterior_range(target, exact=True)
            # exact range ⊆ outer bound (lo_e >= lo_b and hi_e <= hi_b, or equal)
            assert lo_e >= lo_b - 1e-9, f"{builder.__name__}: lo_e={lo_e} < lo_b={lo_b}"
            assert hi_e <= hi_b + 1e-9, f"{builder.__name__}: hi_e={hi_e} > hi_b={hi_b}"
