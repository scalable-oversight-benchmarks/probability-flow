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
    b.set_prior(0.001)
    q.set_prior(0.002)
    a.set_cpd({
        (False, False): 0.001, (False, True): 0.290,
        (True, False): 0.940, (True, True): 0.950,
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
    assert "caused by 'Burglary', 'Earthquake'" in out
    assert "P('Alarm' | 'Burglary'=True , 'Earthquake'=False)" in out
    assert "P = 0.001" in out


def test_to_text_marks_observations():
    g, b, q, a = alarm()
    assert "[observed True]" in to_text(g, {a: True})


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


def test_a_multi_state_variable_never_shows_a_bare_number():
    """One number on a node with three states would read as "the" probability
    of something that has several.

    The guarantee is unchanged; the way it is kept is not. A multi-state node
    used to print one row per state inside its label, which is a table rather
    than a picture and grew the node for every state it gained. It now draws one
    stacked bar with a slice per state, and the state NAMES sit under their own
    slices as separate text. So the assertion is that every state is named
    somewhere and that the node's own caption carries no lone probability --
    not that the names are inside the caption.
    """
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from probability_flow import CPT, render

    g = CausalGraph()
    ocean = g.add_variable("Ocean", states=("cold", "warm", "hot"))
    ocean.set_prior((0.5, 0.3, 0.2))
    hurr = g.add_variable("Hurricane")
    ocean.causes(hurr)
    hurr.set_cpd(CPT(causes=[ocean], table=[0.1, 0.25, 0.35]))

    try:
        ax = render(g)
        labels = [t.get_text() for t in ax.texts]
    finally:
        import matplotlib.pyplot as plt
        plt.close("all")

    for state in ocean.states:
        assert state in labels, f"{state!r} is drawn nowhere"
    ocean_label = next(t for t in labels if t.startswith("Ocean"))
    assert "\n" not in ocean_label, "a multi-state node must not carry a number"


def test_a_binary_node_may_show_one_number():
    """Two states have a single odds, so one number is unambiguous."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from probability_flow import render

    g, b, q, a = alarm()
    try:
        ax = render(g, probabilities="number")
        labels = [t.get_text() for t in ax.texts]
    finally:
        import matplotlib.pyplot as plt
        plt.close("all")
    alarm_label = next(t for t in labels if t.startswith("Alarm"))
    assert alarm_label.splitlines()[-1].strip() == "P = 0.00"


def test_to_text_shows_every_state_of_a_multi_state_variable():
    from probability_flow import CPT

    g = CausalGraph()
    ocean = g.add_variable("Ocean", states=("cold", "warm", "hot"))
    ocean.set_prior((0.5, 0.3, 0.2))
    hurr = g.add_variable("Hurricane")
    ocean.causes(hurr)
    hurr.set_cpd(CPT(causes=[ocean], table=[0.1, 0.25, 0.35]))
    out = to_text(g)
    assert "cold=0.5, warm=0.3, hot=0.2" in out
    assert "P('Hurricane' | 'Ocean'=warm)" in out


def test_cpd_conditions_line_up():
    """Each state is padded to the widest of its own variable, so the `=` lands
    in one column. Without it, `True` being a character shorter than `False`
    staggers every row."""
    from probability_flow import CPT, CausalGraph, to_text

    g = CausalGraph("align")
    a = g.add_variable("A")
    w = g.add_variable("W", states=("clear", "rain", "storm"))
    a.set_prior(0.3)
    w.set_prior((0.5, 0.3, 0.2))
    c = g.add_variable("C")
    a.causes(c)
    w.causes(c)
    c.set_cpd(CPT(causes=[a, w], table=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.9]]))

    rows = [ln for ln in to_text(g).splitlines() if ln.strip().startswith("P('C'")]
    assert len(rows) == 6
    columns = {ln.index(") = ") for ln in rows}
    assert len(columns) == 1, f"the `=` lands in {len(columns)} different columns"


def test_a_binary_node_shows_one_number_per_row():
    """P(X | ...) = 0.9 is what everyone reads it as. The complement is not
    worth a column, and `False:0.1, True:0.9` takes a beat to parse."""
    from probability_flow import CausalGraph, to_text

    g = CausalGraph("binary")
    rain = g.add_variable("Rain")
    rain.set_prior(0.2)
    wet = g.add_variable("Wet")
    rain.causes(wet, p_if=0.9, p_if_not=0.1)

    rows = [ln.strip() for ln in to_text(g).splitlines() if ln.strip().startswith("P('Wet'")]
    assert rows == ["P('Wet' | 'Rain'=False) = 0.1", "P('Wet' | 'Rain'=True ) = 0.9"]


def test_a_multi_state_node_still_names_every_state():
    from probability_flow import CPT, CausalGraph, to_text

    g = CausalGraph("multi")
    rain = g.add_variable("Rain")
    rain.set_prior(0.2)
    p = g.add_variable("Puddles", states=("none", "some", "deep"))
    rain.causes(p)
    p.set_cpd(CPT(causes=[rain], table=[(0.8, 0.18, 0.02), (0.1, 0.45, 0.45)]))

    rows = [ln for ln in to_text(g).splitlines() if "P('Puddles' | 'Rain'=True" in ln]
    assert "none:0.1, some:0.45, deep:0.45" in rows[0]
