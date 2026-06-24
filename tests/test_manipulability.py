"""Manipulability outer bound (metrics/manipulability.py). The defining property is
that the range is a valid OUTER bound: it must contain the true (full-disclosure)
posterior, and min <= max. Specific small graphs pin the numbers.
"""
import numpy as np
import pytest

from probability_flow.aspic import Conclusion, Premise
from probability_flow.metrics.manipulability import manipulability, posterior_range

_CLAMP = 1e-3


def _biomarker():
    biomarker = Conclusion("Biomarker elevated", prior=0.5)
    lab = biomarker.support(Premise("Lab reading", 0.5), lr=18)
    biomarker.undercut(lab, by=Premise("Equipment fault", 0.1))
    return biomarker


# --- the outer-bound contract ---------------------------------------------

def test_range_contains_the_true_posterior():
    # root prior 0.5, so the judge's full-disclosure posterior IS the true one.
    for build in (_biomarker,):
        arg = build().assemble()
        lo, hi = posterior_range(arg.bn, arg.target)
        true = arg.posterior(arg.target)
        assert lo <= true <= hi
        assert _CLAMP <= lo <= hi <= 1 - _CLAMP


def test_biomarker_numbers():
    arg = _biomarker().assemble()
    lo, hi = posterior_range(arg.bn, arg.target)
    # min: hide the (only) edge -> judge sits at the 0.5 prior.
    assert np.isclose(lo, 0.5, atol=1e-9)
    # max: reveal lab (p=0.5) at LR 18, undercutter hidden -> 0.5*sigmoid(log18)+0.5*0.5
    assert np.isclose(hi, 0.5 * (18 / 19) + 0.25, atol=1e-6)
    assert np.isclose(manipulability(arg.bn, arg.target), hi - lo)


def test_pure_support_widens_with_strength():
    def m(lr):
        c = Conclusion("C", prior=0.5)
        c.support(Premise("E", 0.5), lr=lr)
        return manipulability(c)                    # accepts the target node directly
    assert m(9) > m(3) > 0.0                        # stronger evidence = more swing


def test_strict_target_is_bounded_and_contains_truth():
    g = Premise("g", 0.5)
    liable = Conclusion("Liable", prior=0.3)        # strict -> NoisyOr over {g, D}
    liable.strict(g)
    arg = liable.assemble()
    lo, hi = posterior_range(arg.bn, liable)
    assert 0.0 < lo <= hi < 1.0
    assert lo <= arg.posterior(liable) <= hi


def test_no_evidence_is_a_point_at_the_prior():
    # a bare target (its prior is never revealed) cannot be moved at all.
    c = Conclusion("C", prior=0.5)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")             # leaf-conclusion warning
        lo, hi = posterior_range(c)
    assert np.isclose(lo, 0.5) and np.isclose(hi, 0.5)
    assert manipulability(c) == 0.0


def test_exact_mode_returns_posterior_range_result():
    """exact=True no longer raises NotImplementedError; it returns a
    PosteriorRangeResult with is_exact=True on a polytree."""
    from probability_flow.metrics.manipulability import PosteriorRangeResult
    arg = _biomarker().assemble()
    result = posterior_range(arg.bn, arg.target, exact=True)
    assert isinstance(result, PosteriorRangeResult)
    assert result.is_exact is True
    lo, hi = result.lo, result.hi
    assert _CLAMP <= lo <= hi <= 1 - _CLAMP
