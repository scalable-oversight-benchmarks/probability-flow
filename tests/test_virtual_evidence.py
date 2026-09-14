"""Virtual evidence needs no new mechanism: it is a dangling child plus an
observation.

Pearl's construction hangs a childless node V off X, parameterised by the two
numbers P(V given | X) and P(V given | not X).  Observing V multiplies X's odds
by their ratio without asserting anything about X itself.

In a causal graph with explicit evidence that is not a feature, it is a shape:
`x.causes(v, p_if=..., p_if_not=...)` and then `{v: True}`.  These tests pin the
two properties the construction has to have, because v1 now depends on them.
"""

import pytest

from probability_flow import CausalGraph


def odds(p):
    return p / (1 - p)


@pytest.mark.parametrize("prior, p_if, p_if_not", [
    (0.5, 0.9, 0.1),
    (0.1, 0.9, 0.1),
    (0.3, 0.6, 0.4),
    (0.01, 0.99, 0.5),
    (0.8, 0.2, 0.7),        # evidence against
])
def test_observing_the_node_multiplies_the_odds_by_the_likelihood_ratio(
    prior, p_if, p_if_not
):
    g = CausalGraph()
    x = g.add_variable("X")
    v = g.add_variable("V")
    x.set_prior(prior)
    x.causes(v, p_if=p_if, p_if_not=p_if_not)

    post = x.posterior({v: True}).p_true
    assert odds(post) / odds(prior) == pytest.approx(p_if / p_if_not)


def test_the_ratio_really_is_a_likelihood_ratio_not_an_odds_ratio():
    """The dangling node has exactly ONE parent, so its two numbers are the two
    conditional probabilities and their ratio is a likelihood ratio outright.
    The edge-locality problem that makes 'LR' ambiguous needs two parents."""
    g = CausalGraph()
    x = g.add_variable("X")
    v = g.add_variable("V")
    x.set_prior(0.5)
    x.causes(v, p_if=0.8, p_if_not=0.4)

    likelihood_ratio = 0.8 / 0.4
    odds_ratio = odds(0.8) / odds(0.4)
    assert likelihood_ratio != pytest.approx(odds_ratio)

    post = x.posterior({v: True}).p_true
    assert odds(post) / odds(0.5) == pytest.approx(likelihood_ratio)


def test_an_unobserved_virtual_evidence_node_is_off_path():
    """Adding the node must change nothing until it is observed -- otherwise
    making a variable revealable would perturb the graph it describes."""
    g = CausalGraph()
    x = g.add_variable("X")
    y = g.add_variable("Y")
    x.set_prior(0.3)
    x.causes(y, p_if=0.8, p_if_not=0.2)
    before = {v: v.posterior().p_true for v in (x, y)}

    v = g.add_variable("V")
    x.causes(v, p_if=0.9, p_if_not=0.1)

    for variable, was in before.items():
        assert variable.posterior().p_true == pytest.approx(was, abs=1e-12)


def test_observed_virtual_evidence_propagates_to_the_rest_of_the_graph():
    g = CausalGraph()
    x = g.add_variable("X")
    y = g.add_variable("Y")
    v = g.add_variable("V")
    x.set_prior(0.3)
    x.causes(y, p_if=0.8, p_if_not=0.2)
    x.causes(v, p_if=0.9, p_if_not=0.1)

    assert y.posterior({v: True}).p_true > y.posterior().p_true


def test_several_virtual_evidence_nodes_compose_multiplicatively():
    g = CausalGraph()
    x = g.add_variable("X")
    v1 = g.add_variable("V1")
    v2 = g.add_variable("V2")
    x.set_prior(0.2)
    x.causes(v1, p_if=0.8, p_if_not=0.4)     # LR 2
    x.causes(v2, p_if=0.9, p_if_not=0.3)     # LR 3

    both = x.posterior({v1: True, v2: True}).p_true
    assert odds(both) / odds(0.2) == pytest.approx(2.0 * 3.0)
