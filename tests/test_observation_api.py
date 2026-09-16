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
    ill.add_evidence("xray", p_if=0.7, p_if_not=0.1)
    return g, ill


def test_a_channel_can_be_observed_without_keeping_its_handle():
    g, ill = clinic()
    ill.observe(assay="negative")
    assert ill.posterior().p_true == pytest.approx(0.002915, abs=1e-6)
    assert ill.channel("assay").observed == "negative"


def test_several_channels_at_once():
    g, ill = clinic()
    ill.observe(assay="positive", xray=True)
    both = ill.posterior().p_true
    ill.observe(assay=None, xray=None)
    ill.observe(assay="positive")
    assert both > ill.posterior().p_true > 0.05


def test_clearing_a_channel_restores_the_prior_exactly():
    g, ill = clinic()
    before = ill.posterior().p_true
    ill.observe(assay="positive", xray=True)
    ill.observe(assay=None, xray=None)
    assert ill.posterior().p_true == pytest.approx(before, abs=1e-15)


def test_direct_and_instrument_observation_are_different_acts():
    """The reason bare observe() must never be read as 'the channel fired'."""
    g, ill = clinic()
    ill.observe(xray=True)
    through_instrument = ill.posterior().p_true
    ill.observe(xray=None)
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


def test_both_kinds_in_one_call():
    g, ill = clinic()
    other = ill.graph.add_variable("Other")
    other.set_prior(0.5)
    ill.observe(True, assay="positive")
    assert ill.is_observed and ill.channel("assay").observed == "positive"


def test_channel_lookup_names_what_is_there():
    g, ill = clinic()
    assert ill.channel("xray").label == "xray"
    with pytest.raises(KeyError, match="no instrument labelled 'mri'"):
        ill.channel("mri")


def test_observe_with_nothing_is_an_error_not_a_no_op():
    g, ill = clinic()
    with pytest.raises(TypeError, match="needs something to record"):
        ill.observe()


def test_an_unknown_channel_name_is_caught():
    g, ill = clinic()
    with pytest.raises(KeyError, match="no instrument labelled 'mri'"):
        ill.observe(mri=True)


def test_is_observed_is_the_safe_test():
    g, ill = clinic()
    assert ill.is_observed is False
    ill.observe(False)
    assert ill.is_observed is True and ill.observed is False
    assert not ill.observed          # why is_observed exists
