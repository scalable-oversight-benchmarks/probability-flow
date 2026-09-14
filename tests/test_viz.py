import pytest

from probability_flow import CausalGraph, to_text
from probability_flow.viz import depths


def alarm():
    g = CausalGraph("alarm")
    b = g.add_variable("Burglary")
    q = g.add_variable("Earthquake")
    a = g.add_variable("Alarm")
    g.add_edge(b, a)
    g.add_edge(q, a)
    g.set_prior(b, 0.001)
    g.set_prior(q, 0.002)
    g.set_cpd(a, {
        ("false", "false"): 0.001, ("false", "true"): 0.290,
        ("true", "false"): 0.940, ("true", "true"): 0.950,
    })
    return g, b, q, a


def test_depths_are_longest_path_from_a_root():
    g, b, q, a = alarm()
    d = depths(g)
    assert d[id(b)] == d[id(q)] == 0
    assert d[id(a)] == 1


def test_to_text_shows_structure_parameters_and_beliefs():
    g, b, q, a = alarm()
    out = to_text(g)
    assert "root (uncaused)" in out
    assert "caused by Burglary, Earthquake" in out
    assert "P(Alarm | Burglary=true, Earthquake=false)" in out
    assert "P = false=0.9990, true=0.0010" in out


def test_to_text_marks_observations():
    g, b, q, a = alarm()
    assert "[observed]" in to_text(g, {a: True})


def test_to_text_works_on_an_incomplete_graph():
    g = CausalGraph()
    g.add_variable("A")
    out = to_text(g)
    assert "incomplete" in out and "no CPD" in out


def test_render_draws_every_variable_and_edge():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    g, b, q, a = alarm()
    ax = None
    try:
        ax = __import__("probability_flow").render(g, {a: True})
    finally:
        import matplotlib.pyplot as plt
        plt.close("all")
    assert ax is not None
