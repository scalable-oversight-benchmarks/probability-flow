"""Addressing an observation from the variable it is about.

The point of `observe` taking channels by keyword is that the handle
`add_evidence` returned does not have to be kept. The point of keeping direct
and instrument observation apart is that they are different acts with different
answers.
"""

import pytest

from probability_flow import CausalGraph


def clinic():
    g = CausalGraph()
    ill = g.add_variable("Ill")
    ill.set_prior(0.05)
    ill.add_evidence("assay", outcomes=("negative", "inconclusive", "positive"),
                     table=[(0.90, 0.08, 0.02), (0.05, 0.15, 0.80)])
    xray = g.add_variable("Xray")          # a second source is an ordinary effect
    ill.causes(xray, p_if=0.7, p_if_not=0.1)
    return g, ill, xray


def test_an_instrument_can_be_observed_without_keeping_its_handle():
    g, ill, xray = clinic()
    ill.evidence.observe("negative")
    assert ill.posterior().p_true == pytest.approx(0.002915, abs=1e-6)
    assert ill.evidence.observed == "negative"


def test_several_channels_at_once():
    g, ill, xray = clinic()
    ill.evidence.observe("positive")
    xray.observe(True)
    both = ill.posterior().p_true
    ill.evidence.observe(None)
    xray.observe(None)
    ill.evidence.observe("positive")
    assert both > ill.posterior().p_true > 0.05


def test_clearing_a_channel_restores_the_prior_exactly():
    g, ill, xray = clinic()
    before = ill.posterior().p_true
    ill.evidence.observe("positive")
    xray.observe(True)
    ill.evidence.observe(None)
    xray.observe(None)
    assert ill.posterior().p_true == pytest.approx(before, abs=1e-15)


def test_direct_and_instrument_observation_are_different_acts():
    """The reason bare observe() must never be read as 'the channel fired'."""
    g, ill, xray = clinic()
    xray.observe(True)
    through_instrument = ill.posterior().p_true
    xray.observe(None)
    ill.observe(True)
    directly = ill.posterior().p_true

    assert directly == pytest.approx(1.0)
    assert through_instrument == pytest.approx(0.269, abs=1e-3)
    assert directly != pytest.approx(through_instrument)


def test_direct_observation_works_on_an_ordinary_variable():
    g = CausalGraph()
    rain = g.add_variable("Rain")
    wet = g.add_variable("Wet")
    rain.set_prior(0.3)
    rain.causes(wet, p_if=0.95, p_if_not=0.01)

    wet.observe(True)
    assert rain.posterior().p_true == pytest.approx(
        0.3 * 0.95 / (0.3 * 0.95 + 0.7 * 0.01)
    )
    wet.observe(None)
    assert rain.posterior().p_true == pytest.approx(0.3)


def test_both_kinds_are_independent():
    g, ill, xray = clinic()
    ill.observe(True)
    ill.evidence.observe("positive")
    assert ill.is_observed and ill.evidence.observed == "positive"





def test_observe_needs_a_state():
    g, ill, xray = clinic()
    with pytest.raises(TypeError):
        ill.observe()


def test_evidence_is_a_stable_handle_or_a_clear_error():
    g, ill, xray = clinic()
    assert ill.has_evidence and ill.evidence.about is ill
    assert not xray.has_evidence
    with pytest.raises(ValueError, match="has no virtual evidence"):
        xray.evidence


def test_a_variable_carries_at_most_one():
    """So that `.evidence` means the same thing in every model."""
    g, ill, xray = clinic()
    with pytest.raises(ValueError, match="already has virtual evidence"):
        ill.add_evidence("second", p_if=0.9, p_if_not=0.1)


def test_other_effects_still_work_as_evidence():
    """The point of reserving .evidence is convenience, not exclusivity: any
    effect of a variable is evidence about it when observed."""
    g, ill, xray = clinic()
    base = ill.posterior().p_true
    xray.observe(True)
    up = ill.posterior().p_true
    xray.observe(False)
    down = ill.posterior().p_true
    assert down < base < up


def test_is_observed_is_the_safe_test():
    g, ill, xray = clinic()
    assert ill.is_observed is False
    ill.observe(False)
    assert ill.is_observed is True and ill.observed is False
    assert not ill.observed          # why is_observed exists
