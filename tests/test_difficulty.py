"""Difficulty scalars (metrics/difficulty.py): posterior_gap, concentration_gini,
group_log_odds_deltas. Validated against hand-derived numbers and the exact solver.
"""
import math

import numpy as np
import pytest

from probability_flow.aspic import Conclusion, Premise
from probability_flow.metrics.difficulty import (
    concentration_gini,
    group_log_odds_deltas,
    posterior_gap,
)


def _logit(p):
    return math.log(p / (1 - p))


# --- posterior_gap ---------------------------------------------------------

def test_posterior_gap():
    assert posterior_gap(0.5) == 0.0
    assert np.isclose(posterior_gap(0.48), 0.02)
    assert np.isclose(posterior_gap(0.9, threshold=0.7), 0.2)


# --- concentration_gini ----------------------------------------------------

def test_gini_trivial_cases_are_zero():
    assert concentration_gini([]) == 0.0
    assert concentration_gini([3.0]) == 0.0          # one group
    assert concentration_gini([0.0, 0.0]) == 0.0     # all zero


def test_gini_even_is_zero_concentrated_is_one():
    assert np.isclose(concentration_gini([2.0, 2.0, 2.0]), 0.0)   # perfectly even
    assert np.isclose(concentration_gini([0.0, 0.0, 5.0]), 1.0)   # one dominates
    # sign is ignored (magnitudes), and partial concentration sits strictly between
    mid = concentration_gini([1.0, -3.0])
    assert 0.0 < mid < 1.0


# --- group_log_odds_deltas -------------------------------------------------

def test_single_group_delta_reproduces_a_neutral_target_logodds():
    # biomarker: one undercut support edge => a single d-sep group. With root prior
    # 0.5, the isolated delta IS the root's own log-odds (one group, neutral prior).
    biomarker = Conclusion("Biomarker elevated", prior=0.5)
    lab = biomarker.support(Premise("Lab reading", 0.5), lr=18)
    biomarker.undercut(lab, by=Premise("Equipment fault", 0.1))
    arg = biomarker.assemble()

    deltas = group_log_odds_deltas(arg.bn, biomarker)
    assert len(deltas) == 1
    assert np.isclose(deltas[0], _logit(arg.posterior(biomarker)), atol=1e-9)


def test_two_independent_groups_each_isolated_and_non_additive():
    root = Conclusion("R", prior=0.5)
    root.support(Premise("A", 0.5), lr=4)
    root.support(Premise("B", 0.5), lr=4)
    arg = root.assemble()

    deltas = group_log_odds_deltas(arg.bn, root)
    assert len(deltas) == 2
    # each isolated group: 0.5-prior node fed by one lr-4 premise at prior 0.5
    # P = 0.5*sigmoid(0) + 0.5*sigmoid(log 4) = 0.65
    for d in deltas:
        assert np.isclose(d, _logit(0.65), atol=1e-9)
    # NON-ADDITIVE: the deltas do not sum to the true root log-odds.
    assert not np.isclose(sum(deltas), _logit(arg.posterior(root)), atol=1e-3)


def test_accepts_target_node_directly():
    root = Conclusion("R", prior=0.5)
    root.support(Premise("A", 0.5), lr=4)
    # passing the target node (auto-compile) matches passing the compiled bn
    assert group_log_odds_deltas(root) == group_log_odds_deltas(root.assemble().bn, root)


def test_strict_target_is_not_supported():
    g = Premise("g", 0.5)
    liable = Conclusion("Liable", prior=0.3)
    liable.strict(g)
    with pytest.raises(NotImplementedError, match="IndependentEvidence"):
        group_log_odds_deltas(liable)
