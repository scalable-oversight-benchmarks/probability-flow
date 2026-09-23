"""Round-trip evidence.

One graph carrying every feature the format claims to support, because a toy
graph round-tripping proves only that the toy round-trips.
"""

import json

import pytest

from probability_flow import CPT, CausalGraph
from probability_flow.edges import Constitutive
from probability_flow.evidence import Evidence
from probability_flow.variable import Definitional


def the_example():
    """Carries, deliberately, all at once:

    - a DEFINITIONAL node with EXACT ZEROS (exactly-one over three suspects)
    - a CATEGORICAL variable with 3+ states, whose states are non-boolean
      literals
    - a variable whose states are NUMBERS, not strings or bools
    - an EVIDENCE node, categorical, exercised in all three observation states
    - a MULTI-PARENT CPT with a declared cause order
    - a plain binary variable observed directly
    """
    import itertools

    g = CausalGraph("interchange example")

    suspects = [g.add_variable(n) for n in ("Alice took it", "Bob took it",
                                            "Cara took it")]
    for v, p in zip(suspects, (0.2, 0.3, 0.1)):
        v.set_prior(p)

    # definitional, exact zeros: true iff EXACTLY ONE took it
    someone = g.add_definitional("Exactly one took it")
    for v in suspects:
        v.constitutes(someone)
    someone.set_cpd({c: (1.0 if sum(c) == 1 else 0.0)
                     for c in itertools.product((False, True), repeat=3)})

    # categorical, non-boolean literal states
    weather = g.add_variable("Weather", states=("clear", "rain", "storm"))
    weather.set_prior((0.6, 0.3, 0.1))

    # numeric states
    hour = g.add_variable("Hour", states=(9, 12, 18))
    hour.set_prior((0.3, 0.4, 0.3))

    # multi-parent CPT, declared cause order (weather, hour), 3x3 -> binary
    alarm = g.add_variable("Alarm heard")
    weather.causes(alarm)
    hour.causes(alarm)
    alarm.set_cpd(CPT(causes=[weather, hour],
                      table=[[0.05, 0.10, 0.20],
                             [0.30, 0.35, 0.50],
                             [0.60, 0.70, 0.90]]))

    # a definitional node with a causal effect, and that effect observed
    missing = g.add_variable("Key missing")
    someone.causes(missing, p_if=0.95, p_if_not=0.02)
    missing.observe(True)

    # gated evidence: Cara's claim supports the key being missing, but is
    # undercut when she is shown to have a grudge
    grudge = g.add_variable("Cara has a grudge")
    grudge.set_prior(0.15)
    cara_says = g.add_variable("Cara says the key was taken")
    cara_says.set_prior(0.4)
    corroborated = g.add_variable("Corroborated")
    from probability_flow import Gate, IndependentEvidence
    cara_says.causes(corroborated)
    grudge.causes(corroborated)
    g.set_cpd(corroborated, IndependentEvidence(
        corroborated, (cara_says, grudge), baseline=0.05,
        weights={cara_says: 12.0},
        gate=Gate(grudge, modulates=cara_says, weight=1.0)))

    # a categorical evidence node on a definitional node
    someone.add_evidence("bystander",
                         outcomes=("silent", "unsure", "accuses"),
                         table=[(0.80, 0.15, 0.05), (0.10, 0.20, 0.70)])
    return g, suspects, someone, weather, hour, alarm, missing


def _structure(g):
    return (
        g.name,
        [(v.name, v.states, v.observed, type(v).__name__) for v in g.variables],
        sorted((e.source.name, e.target.name, e.kind) for e in g.edges()),
        sorted((v.name, type(g.cpd(v)).__name__, tuple(g.cpd(v).rows()))
               for v in g.variables if v not in g.missing_cpds()),
    )


def test_the_example_round_trips_on_structure_and_cpd_type():
    g, *_ = the_example()
    back = CausalGraph.from_json(g.to_json())
    assert _structure(back) == _structure(g)
    for v in g.variables:
        if v not in g.missing_cpds():
            assert type(back.cpd(back[v.name])) is type(g.cpd(v))


def test_the_example_round_trips_on_every_posterior():
    """Structure equality is not enough -- the numbers have to survive too."""
    g, *_ = the_example()
    back = CausalGraph.from_json(g.to_json())
    for v in g.variables:
        assert back[v.name].posterior().probabilities == pytest.approx(
            v.posterior().probabilities
        )


@pytest.mark.parametrize("state", ["silent", "accuses", None])
def test_all_three_observation_states_survive(state):
    g, _s, someone, *_ = the_example()
    someone.evidence.observe(state)
    before = float(g.posterior(someone))
    back = CausalGraph.from_json(g.to_json())
    assert back["Exactly one took it:bystander"].observed == state
    assert float(back.posterior(back["Exactly one took it"])) == pytest.approx(before)


def test_the_definitional_zeros_are_still_exact_after_a_round_trip():
    g, _s, someone, *_ = the_example()
    back = CausalGraph.from_json(g.to_json())
    rows = dict(back.cpd(back["Exactly one took it"]).rows())
    assert rows[(0, 0, 0)][1] == 0.0        # exactly, not nearly
    assert rows[(1, 1, 0)][1] == 0.0
    assert rows[(1, 0, 0)][1] == 1.0


def test_declared_cause_order_survives():
    g, _s, _so, weather, hour, alarm, _m = the_example()
    doc = json.loads(g.to_json())
    entry = next(c for c in doc["cpds"] if c["variable"] == "Alarm heard")
    assert entry["cpd"]["parents"] == ["Weather", "Hour"]
    back = CausalGraph.from_json(g.to_json())
    assert [p.name for p in back.parents(back["Alarm heard"])] == ["Weather", "Hour"]


def test_kinds_and_node_classes_survive():
    g, _s, someone, *_ = the_example()
    back = CausalGraph.from_json(g.to_json())
    assert isinstance(back["Exactly one took it"], Definitional)
    assert isinstance(back["Exactly one took it:bystander"], Evidence)
    assert isinstance(back.edge(back["Alice took it"],
                                back["Exactly one took it"]), Constitutive)


def test_numeric_and_string_states_survive_as_themselves():
    g, *_ = the_example()
    back = CausalGraph.from_json(g.to_json())
    assert back["Hour"].states == (9, 12, 18)
    assert back["Weather"].states == ("clear", "rain", "storm")
    assert back["Alice took it"].states == (False, True)


# -- the emitter's own guarantees ----------------------------------------


def test_the_emitter_refuses_a_near_zero_in_a_definitional_node():
    """The spec asserts constitutive zeros are exact; the emitter enforces it,
    so a document cannot violate a rule its own format states."""
    import itertools

    g = CausalGraph()
    a, b = g.add_variable("A"), g.add_variable("B")
    a.set_prior(0.5)
    b.set_prior(0.5)
    d = g.add_definitional("D")
    a.constitutes(d)
    b.constitutes(d)
    d.set_cpd({c: (0.95 if all(c) else 1e-12)
               for c in itertools.product((False, True), repeat=2)})
    with pytest.raises(ValueError, match="must be exactly 0.0"):
        g.to_json()


def test_a_structured_cpd_is_refused_rather_than_flattened():
    """No tag exists for it yet, and as_table() would silently discard it."""
    from tests.test_cpd_identity import Doubling

    g = CausalGraph()
    a, b, c = (g.add_variable(n) for n in "ABC")
    a.set_prior(0.3)
    b.set_prior(0.4)
    a.causes(c)
    b.causes(c)
    g.set_cpd(c, Doubling(c, (a, b), 0.8))
    with pytest.raises(TypeError, match="no serialisation for Doubling"):
        g.to_json()


# -- nothing half-built on a bad document --------------------------------


@pytest.mark.parametrize("mangle", [
    lambda t: t[: len(t) // 2],                              # truncated
    lambda t: t.replace('"causal"', '"enabling"'),           # unknown edge kind
    lambda t: t.replace('"table"', '"noisy_or"'),            # unknown CPD tag
    lambda t: t.replace('"Weather"', '"Wether"', 1),         # dangling reference
    lambda t: t.replace('"version": "1.0"', '"version": "9.0"'),
    lambda t: t.replace("0.05", "not-a-number"),             # corrupt value
])
def test_a_malformed_document_yields_no_graph_at_all(mangle):
    g, *_ = the_example()
    with pytest.raises(Exception):
        CausalGraph.from_json(mangle(g.to_json()))


def test_a_partial_graph_round_trips_as_partial():
    g = CausalGraph("skeleton")
    a, b = g.add_variable("A"), g.add_variable("B")
    a.set_prior(0.3)
    a.causes(b)                              # b has no CPD yet
    assert not g.is_complete
    back = CausalGraph.from_json(g.to_json())
    assert not back.is_complete
    assert [v.name for v in back.missing_cpds()] == ["B"]


def test_the_document_declares_its_format_and_version():
    g, *_ = the_example()
    doc = json.loads(g.to_json())
    assert doc["format"] == "probability-flow/causal-graph"
    assert doc["version"] == "1.0"


def test_no_prior_field_and_no_node_types_are_emitted():
    """The two things that break a 0.x reader."""
    g, *_ = the_example()
    doc = json.loads(g.to_json())
    for v in doc["variables"]:
        assert "prior" not in v, "a prior is the zero-parent CPD, not a field"
        assert "type" not in v, "nothing marks a variable as root/target/hypothesis"
    # the hypothesis is a query argument and is never written down
    assert "hypothesis" not in g.to_json()
    # "target" appears only as an EDGE endpoint, never as a node role
    assert all("target" not in v for v in doc["variables"])
    assert all(set(e) <= {"source", "target", "kind"} for e in doc["edges"])


# -- gating, now that a gated CPD exists ---------------------------------


def test_the_gated_cpd_round_trips_with_its_gate_intact():
    g, *_ = the_example()
    back = CausalGraph.from_json(g.to_json())
    cpd = back.cpd(back["Corroborated"])
    assert type(cpd).__name__ == "IndependentEvidence"
    assert cpd.gate is not None
    assert cpd.gate.source.name == "Cara has a grudge"
    assert cpd.gate.modulates.name == "Cara says the key was taken"
    assert cpd.gate.weight == 1.0
    assert cpd.baseline == pytest.approx(0.05)
    assert cpd.likelihood_ratio(back["Cara says the key was taken"]) == 12.0


def test_the_gate_still_gates_after_a_round_trip():
    """Structure surviving is not enough -- the multiplexing has to work."""
    g, *_ = the_example()
    back = CausalGraph.from_json(g.to_json())
    c = back["Corroborated"]
    says = back["Cara says the key was taken"]
    grudge = back["Cara has a grudge"]

    ungated = float(back.posterior(c, observations={says: True, grudge: False}))
    gated = float(back.posterior(c, observations={says: True, grudge: True}))
    assert ungated > 0.3
    assert gated == pytest.approx(0.05)      # hard gate: the baseline remains


def test_the_document_carries_two_union_members():
    g, *_ = the_example()
    doc = json.loads(g.to_json())
    tags = {c["cpd"]["type"] for c in doc["cpds"]}
    assert tags == {"table", "independent_evidence"}
