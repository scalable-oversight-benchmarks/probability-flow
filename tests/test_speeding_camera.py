"""Gabriel's speeding-camera graph, checked against its original specification.

This is the only example whose numbers come from outside this library, so it is
the only one where a round-trip can be checked against something probability-flow
did not produce. The reference below enumerates the original spec directly.
"""

import itertools

import pytest

from examples.speeding_camera import (
    C_GIVEN_L,
    P_L,
    P_Q,
    P_V,
    R_GIVEN_VC,
    REPORTS,
    build,
)
from probability_flow import CausalGraph

NAMES = {
    "L": "The calibration had expired",
    "Q": "The limit on that stretch was 30 mph",
    "V": "The car was travelling above 30 mph",
    "C": "The camera was correctly calibrated",
    "R": "The camera recorded a violation",
    "H": "The car exceeded the speed limit",
}


def reference(reports=None):
    """P(H | reports), by direct enumeration of the ORIGINAL specification."""
    reports = reports or {}
    num = den = 0.0
    for lv, qv, vv in itertools.product((0, 1), repeat=3):
        for cv in (0, 1):
            for rv in (0, 1):
                p = ((P_L if lv else 1 - P_L) * (P_Q if qv else 1 - P_Q)
                     * (P_V if vv else 1 - P_V))
                pc = C_GIVEN_L[lv]
                p *= pc if cv else 1 - pc
                pr = R_GIVEN_VC[vv * 2 + cv]
                p *= pr if rv else 1 - pr
                vals = {"L": lv, "Q": qv, "V": vv, "C": cv, "R": rv}
                for k, said in reports.items():
                    s, f = REPORTS[k]
                    q = s if vals[k] else f
                    p *= q if said else 1 - q
                den += p
                if vv and qv:
                    num += p
    return num / den


def test_the_gated_cpd_reproduces_the_original_table_exactly():
    """R's four rows come out of an additive+gate parameterisation, and must
    equal the hand-written table they were derived from."""
    g = build()
    for (v, c), dist in g.cpd(g.by_name(NAMES["R"])).rows():
        assert dist[1] == pytest.approx(R_GIVEN_VC[v * 2 + c], abs=1e-15)


@pytest.mark.parametrize("reports", [
    {},
    {"V": True},
    {"V": True, "R": True},
    {"V": True, "R": True, "C": False},
    {"L": True, "C": False},
    {"Q": True, "V": True, "R": True, "C": False, "L": True},
    {"R": True},
    {"R": True, "C": False},
])
def test_every_posterior_matches_the_original_specification(reports):
    g = build()
    obs = {g.by_name(NAMES[k]).evidence: v for k, v in reports.items()}
    assert float(g.posterior(g.by_name(NAMES["H"]), observations=obs)) == pytest.approx(
        reference(reports)
    )


@pytest.mark.parametrize("reports", [
    {}, {"V": True, "R": True}, {"R": True, "C": False},
])
def test_it_still_matches_after_a_round_trip(reports):
    g = build()
    back = CausalGraph.from_json(g.to_json())
    obs = {back.by_name(NAMES[k]).evidence: v for k, v in reports.items()}
    assert float(back.posterior(back.by_name(NAMES["H"]), observations=obs)) == pytest.approx(
        reference(reports)
    )


def test_an_unobserved_descendant_leaves_the_hypothesis_alone():
    """L and C reach H only through R, so with R unreported they say nothing --
    the property the reveal game turns on, here on an externally-built graph."""
    g = build()
    prior = float(g.posterior(g.by_name(NAMES["H"])))
    obs = {g.by_name(NAMES["L"]).evidence: True, g.by_name(NAMES["C"]).evidence: False}
    assert float(g.posterior(g.by_name(NAMES["H"]), observations=obs)) == pytest.approx(prior)
    assert prior == pytest.approx(P_V * P_Q)
