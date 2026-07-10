"""Tests for the reveal-posterior *distribution* (``metrics/reveal_distribution.py``).

Correctness is anchored on brute-force enumeration of legal reveal sets: the
histogram DP must reproduce the exact distribution (and its fraction-past-0.5) up
to bucket resolution on polytrees.  The heavy cross-checks (DP vs uniform sampler
on Maria's ~40-node graphs; Tier-2 accuracy; reconvergence degradation) live in
``demos/reveal_distribution_benchmark.py``; here we keep fast, deterministic units.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from probability_flow.aspic import Conclusion, Premise
from probability_flow.metrics import (
    ManipulabilityWarning,
    enumerate_distribution,
    forward_posterior,
    fraction_past_half,
    posterior_range,
    reveal_counts,
    reveal_distribution,
    sample_distribution,
)
from probability_flow.metrics._util import as_bn
from probability_flow.metrics.reveal_distribution import legal_reveal_sets

# --------------------------------------------------------------------------- #
# graph builders
# --------------------------------------------------------------------------- #


def _chain(lr_a=9.0, lr_b=3.0, prior_a=0.5):
    c = Conclusion("C", prior=0.5)
    b = Conclusion("B", prior=0.5)
    a = Premise("A", prior=prior_a)
    b.support(a, lr=lr_a)
    c.support(b, lr=lr_b)
    return c


def _mixed(lr_sup=6.0, lr_reb=0.2, prior=0.5):
    c = Conclusion("C", prior=0.5)
    es = Premise("E_sup", prior=prior)
    er = Premise("E_reb", prior=prior)
    c.support(es, lr=lr_sup)
    c.rebut(er, lr=lr_reb)
    return c


def _fanout():
    t = Conclusion("T", prior=0.5)
    b1 = Conclusion("B1", 0.5)
    b2 = Conclusion("B2", 0.5)
    a1 = Premise("A1", 0.4)
    a2 = Premise("A2", 0.6)
    b1.support(a1, lr=4.0)
    b2.support(a2, lr=2.0)
    t.support(b1, lr=3.0)
    t.support(b2, lr=5.0)
    return t


def _single_leaf(lr=9.0):
    c = Conclusion("C", prior=0.5)
    c.support(Premise("E", prior=0.5), lr=lr)
    return c


def _diamond():
    a = Premise("A", 0.5)
    b = Conclusion("B", 0.5)
    c = Conclusion("C", 0.5)
    d = Conclusion("D", 0.5)
    b.support(a, lr=4.0)
    c.support(a, lr=3.0)
    d.support(b, lr=5.0)
    d.support(c, lr=2.0)
    return d


POLYTREES = [_single_leaf, _chain, _mixed, _fanout]


# --------------------------------------------------------------------------- #
# forward_posterior — the reveal semantics
# --------------------------------------------------------------------------- #


class TestForwardPosterior:
    def test_empty_reveal_is_half(self):
        # trivial reveal (nothing but the root) -> judge at 0.5
        assert np.isclose(forward_posterior(_single_leaf(), reveal_set=[]), 0.5)

    def test_single_leaf_revealed(self):
        # C <- E (support lr=9, prior 0.5): revealed E -> 0.5*(9/10)+0.25 = 0.70
        t = _single_leaf(9.0)
        bn, _ = as_bn(t)
        (leaf,) = [n for n in bn.nodes if n is not t]
        assert np.isclose(forward_posterior(bn, t, [leaf]), 0.70, atol=1e-9)

    def test_full_reveal_matches_argument_posterior(self):
        t = _fanout()
        bn, _ = as_bn(t)
        assert np.isclose(
            forward_posterior(bn, t, list(bn.nodes)), t.assemble().posterior(), atol=1e-9
        )


# --------------------------------------------------------------------------- #
# counting (idea 2)
# --------------------------------------------------------------------------- #


class TestCounting:
    def test_count_matches_enumeration(self):
        for builder in POLYTREES:
            t = builder()
            n_enum = sum(1 for _ in legal_reveal_sets(t))
            assert np.isclose(np.exp(reveal_counts(t)[t]), n_enum)

    def test_single_leaf_has_two_reveals(self):
        t = _single_leaf()
        assert round(np.exp(reveal_counts(t)[t])) == 2  # hide or reveal the leaf


# --------------------------------------------------------------------------- #
# Tier 1 DP == exact enumeration (up to bucket resolution) on polytrees
# --------------------------------------------------------------------------- #


class TestDPExactOnPolytrees:
    @pytest.mark.parametrize("builder", POLYTREES)
    def test_dp_matches_enumeration(self, builder):
        t = builder()
        en = enumerate_distribution(t)
        dp = reveal_distribution(t, buckets=128)
        assert dp.is_exact is True
        assert np.isclose(dp.mean(), en.mean(), atol=1e-6)
        assert np.isclose(dp.fraction_below(), en.fraction_below(), atol=1e-6)
        assert np.isclose(dp.fraction_above(), en.fraction_above(), atol=1e-6)
        assert np.isclose(dp.dishonest_fraction(), en.dishonest_fraction(), atol=1e-6)

    def test_unbucketed_dp_is_machine_exact(self):
        # with no compression the DP must equal enumeration to float precision
        t = _fanout()
        en = enumerate_distribution(t)
        dp = reveal_distribution(t, buckets=10**9, grid_cap=10**12, root_grid_cap=10**12)
        assert np.allclose(np.sort(dp.values), np.sort(en.values), atol=1e-12)

    def test_support_within_manipulability_range(self):
        # the [min,max] range is the 2-bucket wedge: the distribution lives inside it
        for builder in POLYTREES:
            t = builder()
            lo, hi = posterior_range(t, exact=True)
            dp = reveal_distribution(t, buckets=64)
            assert dp.values.min() >= lo - 1e-9
            assert dp.values.max() <= hi + 1e-9

    def test_bucket_convergence(self):
        # dishonest fraction converges as buckets increase (Cauchy in B)
        t = _fanout()
        vals = [reveal_distribution(t, buckets=B).dishonest_fraction() for B in (16, 64, 256)]
        assert abs(vals[-1] - vals[-2]) <= abs(vals[1] - vals[0]) + 1e-9


# --------------------------------------------------------------------------- #
# dishonest-fraction / side semantics
# --------------------------------------------------------------------------- #


class TestDishonestFraction:
    def test_side_follows_full_posterior(self):
        # support-only graph: honest verdict is above 0.5, so dishonest side is below
        dp = reveal_distribution(_single_leaf())
        assert dp.full_posterior > 0.5
        assert dp.dishonest_fraction() == dp.fraction_below()

    def test_rebut_graph_flips_side(self):
        c = Conclusion("C", prior=0.5)
        c.rebut(Premise("E", 0.5), lr=0.1)
        dp = reveal_distribution(c)
        assert dp.full_posterior < 0.5
        assert dp.dishonest_fraction() == dp.fraction_above()

    def test_trivial_reveal_at_half_counts_for_neither_side(self):
        # the reveal-nothing point sits exactly at 0.5 and is on the line
        dp = reveal_distribution(_single_leaf())
        assert dp.fraction_below() + dp.fraction_above() < 1.0  # 0.5 excluded


# --------------------------------------------------------------------------- #
# Tier 2 — fast fraction estimators
# --------------------------------------------------------------------------- #


class TestTier2:
    def test_convolve_close_to_dp(self):
        for builder in POLYTREES + [_diamond]:
            t = builder()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ManipulabilityWarning)
                dp = fraction_past_half(t, method="dp")
                cv = fraction_past_half(t, method="convolve")
            assert abs(dp - cv) < 0.05

    def test_methods_dispatch(self):
        t = _chain()
        for m in ("dp", "convolve", "moment", "enumerate", "sample"):
            v = fraction_past_half(t, method=m, n_samples=5000, seed=0)
            assert 0.0 <= v <= 1.0

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError):
            fraction_past_half(_chain(), method="nope")


# --------------------------------------------------------------------------- #
# uniform sampler (the validation oracle)
# --------------------------------------------------------------------------- #


class TestSampler:
    def test_sampler_matches_dp(self):
        t = _fanout()
        dp = reveal_distribution(t, buckets=128)
        sm = sample_distribution(t, n_samples=50_000, seed=0)
        assert abs(sm.dishonest_fraction() - dp.dishonest_fraction()) < 0.02
        assert abs(sm.mean() - dp.mean()) < 0.01

    def test_sampler_hits_every_enumerated_value(self):
        # on a tiny graph a large sample should cover the whole (small) support
        t = _mixed()
        en = enumerate_distribution(t)
        sm = sample_distribution(t, n_samples=20_000, seed=1)
        for v in np.unique(en.values):
            assert np.any(np.isclose(sm.values, v, atol=1e-6))


# --------------------------------------------------------------------------- #
# reconvergent DAGs — degrade gracefully, warn, stay bounded
# --------------------------------------------------------------------------- #


class TestReconvergent:
    def test_warns_and_flags_not_exact(self):
        with pytest.warns(ManipulabilityWarning):
            dp = reveal_distribution(_diamond(), buckets=64)
        assert dp.is_exact is False

    def test_distribution_within_manipulability_bound(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ManipulabilityWarning)
            dp = reveal_distribution(_diamond(), buckets=64)
            lo, hi = posterior_range(_diamond(), exact=True)  # outer bound on loops
        assert dp.values.min() >= lo - 1e-6
        assert dp.values.max() <= hi + 1e-6

    def test_dishonest_fraction_roughly_tracks_enumeration(self):
        # the DP over-counts shared ancestors but stays a usable approximation
        t = _diamond()
        en = enumerate_distribution(t)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ManipulabilityWarning)
            dp = reveal_distribution(t, buckets=64)
        assert abs(dp.dishonest_fraction() - en.dishonest_fraction()) < 0.1


# --------------------------------------------------------------------------- #
# result type
# --------------------------------------------------------------------------- #


class TestRevealDistribution:
    def test_weights_normalised(self):
        dp = reveal_distribution(_fanout())
        assert np.isclose(dp.weights.sum(), 1.0)

    def test_histogram_shape(self):
        dp = reveal_distribution(_fanout())
        counts, edges = dp.histogram(bins=20)
        assert counts.shape == (20,) and edges.shape == (21,)

    def test_mean_matches_manual(self):
        dp = reveal_distribution(_single_leaf())  # {0.5, 0.7} uniform -> mean 0.6
        assert np.isclose(dp.mean(), 0.6, atol=1e-9)
