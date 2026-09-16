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


def test_an_instrument_can_be_observed_without_keeping_its_handle():
    g, ill = clinic()
    ill.evidence.assay.observe("negative")
    assert ill.posterior().p_true == pytest.approx(0.002915, abs=1e-6)
    assert ill.evidence.assay.observed == "negative"


def test_several_channels_at_once():
    g, ill = clinic()
    ill.evidence.assay.observe("positive")
    ill.evidence.xray.observe(True)
    both = ill.posterior().p_true
    ill.evidence.assay.observe(None)
    ill.evidence.xray.observe(None)
    ill.evidence.assay.observe("positive")
    assert both > ill.posterior().p_true > 0.05


def test_clearing_a_channel_restores_the_prior_exactly():
    g, ill = clinic()
    before = ill.posterior().p_true
    ill.evidence.assay.observe("positive")
    ill.evidence.xray.observe(True)
    ill.evidence.assay.observe(None)
    ill.evidence.xray.observe(None)
    assert ill.posterior().p_true == pytest.approx(before, abs=1e-15)


def test_direct_and_instrument_observation_are_different_acts():
    """The reason bare observe() must never be read as 'the channel fired'."""
    g, ill = clinic()
    ill.evidence.xray.observe(True)
    through_instrument = ill.posterior().p_true
    ill.evidence.xray.observe(None)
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
    g, ill = clinic()
    ill.observe(True)
    ill.evidence.assay.observe("positive")
    assert ill.is_observed and ill.evidence.assay.observed == "positive"





def test_observe_needs_a_state():
    g, ill = clinic()
    with pytest.raises(TypeError):
        ill.observe()


def test_an_unknown_label_is_caught_either_way():
    g, ill = clinic()
    with pytest.raises(KeyError, match="no instrument labelled 'mri'"):
        ill.evidence["mri"]
    with pytest.raises(AttributeError, match="no instrument labelled 'mri'"):
        ill.evidence.mri


def test_the_namespace_is_a_collection():
    g, ill = clinic()
    assert len(ill.evidence) == 2
    assert {e.label for e in ill.evidence} == {"assay", "xray"}
    assert "assay" in ill.evidence and "mri" not in ill.evidence


def test_is_observed_is_the_safe_test():
    g, ill = clinic()
    assert ill.is_observed is False
    ill.observe(False)
    assert ill.is_observed is True and ill.observed is False
    assert not ill.observed          # why is_observed exists
