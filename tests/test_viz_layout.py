"""What the drawing guarantees.

Every test here is a bug that was shipped once. The layout ones are checked
against what `render` ACTUALLY DREW rather than against a recomputation of the
intended geometry: two fixes to the switch were silently no-ops -- string edits
that matched nothing -- and a check that re-derived the same arithmetic passed
them both.
"""
import itertools
import math

import pytest

from probability_flow import CausalGraph, Gate, IndependentEvidence


def _agg():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    return matplotlib


@pytest.fixture(autouse=True)
def _close_figures():
    """Close every figure a test opened.

    `render` builds its own figure through pyplot, and pyplot RETAINS figures
    until something closes them -- so a test that renders in a loop leaks one
    per call and matplotlib eventually says so. Suppressing that warning would
    be the wrong fix twice over: the memory is really held, and a warning that
    is always present stops being read, which costs more than the leak does.

    Autouse rather than per-test, so a test added later cannot forget.
    """
    yield
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.close("all")


def gated():
    """Two causes, one of which is gated by a third, plus virtual evidence."""
    g = CausalGraph("gated")
    speed = g.add_variable("The car was travelling above the limit")
    cal = g.add_variable("The camera was correctly calibrated")
    expired = g.add_variable("The calibration had expired")
    rec = g.add_variable("The camera recorded a violation")
    expired.set_prior(0.2)
    speed.set_prior(0.3)
    expired.causes(cal)
    cal.set_cpd(IndependentEvidence(baseline=0.5, weights={expired: -4.2}))
    speed.causes(rec)
    cal.causes(rec)
    rec.set_cpd(IndependentEvidence(
        baseline=0.02, weights={speed: 0.6, cal: 0.0},
        gates=[Gate(cal, modulates=speed, weight_when_gated=8.8)]))
    rec.add_evidence("the camera output", p_if=0.98, p_if_not=0.02)
    g.hypothesis = speed
    return g


def test_virtual_evidence_is_a_badge_and_never_a_node():
    """A variable carries at most one instrument, so drawing it separately
    doubles the node count for no structural information."""
    _agg()
    from probability_flow import viz
    g = gated()
    scene = viz.build_scene(g)
    assert len(g) == 5 and len(scene.nodes) == 4
    assert all(type(v).__name__ != "Evidence" for v in scene.nodes)
    assert len(scene.badges) == 1


def test_a_cause_is_always_drawn_above_its_effect():
    """Including transitively: `is_cause_of` is reachability, not a direct edge.

    A sink used to be dragged to the bottom rank whatever caused it, which put
    one node four ranks below its own cause with a huge edge between them.
    """
    _agg()
    from probability_flow import viz
    g = gated()
    scene, box, pos, rows, top, _bends = viz.layout(g, None, {}, viz.Style())
    for u, v in itertools.permutations(scene.nodes, 2):
        if u.is_cause_of(v):
            assert pos[id(u)][1] > pos[id(v)][1], f"{u.name} is not above {v.name}"


def test_no_two_nodes_overlap():
    """A hard constraint, not a penalty: the x-coordinates are an isotonic
    projection onto the feasible cone, so separation cannot be outvoted."""
    _agg()
    from probability_flow import viz
    g = gated()
    style = viz.Style()
    scene, box, pos, rows, top, _bends = viz.layout(g, None, {}, style)
    rects = []
    for v in scene.nodes:
        x, y = pos[id(v)]
        w, h, _ = box[id(v)]
        rects.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    for r1, r2 in itertools.combinations(rects, 2):
        assert viz._overlap(r1, r2) == 0.0


def test_the_switch_is_one_size_whatever_the_edge_length():
    """As a fraction of the edge it grew with it, and on a long edge the blade
    and the gap between the contacts came out grotesque."""
    _agg()
    import matplotlib.pyplot as plt

    from probability_flow import viz

    arms = []
    for pad in (0, 6):
        g = gated()
        # lengthen the gated edge by pushing the child further down the graph
        prev = g.by_name("The camera recorded a violation")
        for i in range(pad):
            n = g.add_variable(f"downstream {i}")
            prev.causes(n)
            n.set_cpd(IndependentEvidence(baseline=0.2, weights={prev: 2.0}))
            prev = n
        try:
            g.render()
        finally:
            plt.close("all")
        assert viz.DRAWN_SWITCHES, "no switch was drawn"
        for s in viz.DRAWN_SWITCHES:
            arms.append(math.hypot(s["contacts"][0][0] - s["pole"][0],
                                   s["contacts"][0][1] - s["pole"][1]))
    assert len(set(round(a, 6) for a in arms)) == 1, arms
    assert round(arms[0], 3) == round(viz.Style().switch_arm, 3)


def test_a_gates_line_never_points_upward():
    """A gate is not causation, but an upward arrow still reads as causation
    running backwards. The clamp once used the gate box's NEAR edge, so the pole
    sat level with the top of that box and the line had to climb to reach it."""
    _agg()
    import matplotlib.pyplot as plt

    from probability_flow import viz
    g = gated()
    try:
        g.render()
    finally:
        plt.close("all")
    assert viz.DRAWN_SWITCHES
    for s in viz.DRAWN_SWITCHES:
        bottom_of_gate_box = s["gate_box"][0]
        assert s["pole"][1] <= bottom_of_gate_box + 1e-9


def test_an_instrument_reports_the_weight_of_the_outcome_that_happened():
    """An instrument has TWO weights and they are not reciprocals. 0.95/0.02 and
    0.05/0.98 differ by a third, and the badge used to print the positive one
    under whichever chevron the observation called for."""
    _agg()
    from probability_flow import viz
    g = CausalGraph("rain")
    wet = g.add_variable("The sidewalk is wet")
    wet.set_prior(0.4)
    window = wet.add_evidence("the window", p_if=0.95, p_if_not=0.02)

    window.observe(True)
    up = viz.build_scene(g).badges[id(wet)]
    window.observe(False)
    down = viz.build_scene(g).badges[id(wet)]

    assert up["polarity"] == "true" and round(up["bits"], 2) == 5.57
    assert down["polarity"] == "false" and round(down["bits"], 2) == -4.29
    assert abs(up["bits"]) != abs(down["bits"])


def test_a_contrarian_instrument_is_drawn_by_the_sign_not_the_outcome():
    """Reporting `False` can RAISE the belief, when the instrument is
    anti-correlated. The badge follows which way belief moved."""
    _agg()
    from probability_flow import viz
    g = CausalGraph("contrarian")
    wet = g.add_variable("The sidewalk is wet")
    wet.set_prior(0.4)
    # 0.10 if wet, 0.60 if dry: saying "wet" is evidence it is DRY
    liar = wet.add_evidence("a broken gauge", p_if=0.10, p_if_not=0.60)
    liar.observe(False)
    badge = viz.build_scene(g).badges[id(wet)]
    assert badge["polarity"] == "true" and badge["bits"] > 0


def test_edge_weights_come_from_an_accessor_not_a_stored_field():
    """`likelihood_ratios` became `weights` in 1.3.0. Reading the field would
    have broken; reading the method did not."""
    _agg()
    from probability_flow import viz
    g = gated()
    cpd = g._cpd(g.by_name("The camera recorded a violation"))
    speed = g.by_name("The car was travelling above the limit")
    assert viz._weight_bits(cpd, speed) == pytest.approx(cpd.weight(speed))

    class Renamed:
        """Whatever the field is called next."""
        def weight(self, parent):
            return 3.5
    assert viz._weight_bits(Renamed(), speed) == 3.5


def test_the_renderer_reads_no_metadata():
    """The format calls metadata opaque by construction. Presence and polarity
    arrive in a dict from the caller; the library never looks in the container."""
    _agg()
    import matplotlib.pyplot as plt

    g = gated()
    seen = []

    class Loud(dict):
        def __getitem__(self, k):
            seen.append(k)
            return super().__getitem__(k)
        def get(self, k, *a):
            seen.append(k)
            return super().get(k, *a)

    for v in g.variables:
        # NON-EMPTY on purpose. An empty dict is falsy, so any `metadata or {}`
        # in the renderer substitutes a fresh plain dict and reads THAT -- the
        # probe never sees the call. This test passed for a day while viz was
        # reading a 'cluster' key, for exactly that reason.
        v.metadata = Loud({"_probe": 1, **(v.metadata or {})})
    try:
        g.render()
    finally:
        plt.close("all")
    assert seen == [], f"the renderer read metadata keys {seen}"


def test_a_label_fits_inside_its_own_box():
    """Boxes were sized from a per-character constant, and every long label
    overflowed: eighteen narrow characters and eighteen wide ones are not the
    same width."""
    _agg()
    from probability_flow import viz
    g = CausalGraph("long names")
    a = g.add_variable("The limit on that stretch of road was thirty miles an hour")
    b = g.add_variable("WWWWWWWWWWWW")
    a.set_prior(0.3)
    a.causes(b)
    b.set_cpd(IndependentEvidence(baseline=0.1, weights={a: 2.0}))
    style = viz.Style()
    scene, box, pos, rows, top, _bends = viz.layout(g, None, {}, style)
    for v in scene.nodes:
        w, h, lines = box[id(v)]
        widest = max(viz.text_width(ln, style.fontsize) for ln in lines)
        assert widest <= w - 2 * viz.PADX + 1e-9, f"{v.name!r} overflows its box"


def test_why_there_are_no_numbers_distinguishes_its_two_causes():
    """"The engine cannot do this graph" and "this graph has no CPDs yet" used
    to produce an identical absence."""
    _agg()
    from probability_flow import viz
    unfinished = CausalGraph("unfinished")
    a = unfinished.add_variable("A")
    b = unfinished.add_variable("B")
    a.causes(b)
    a.set_prior(0.3)
    belief, why = viz._beliefs(unfinished, None)
    assert belief is None and "no CPD yet" in why and "'B'" in why

    fine = gated()
    belief, why = viz._beliefs(fine, None)
    assert belief is not None and why is None


def test_a_supplied_axes_is_not_stretched():
    """One data unit is one inch in BOTH directions, however the axes was made.

    Every length in the drawing is in inches, and when render owns the figure
    that premise holds for free because figsize is the layout extent. A supplied
    axes keeps aspect "auto" unless told otherwise, and matplotlib then scales
    each direction independently to fill its cell -- measured at a 7.6x vertical
    stretch inside a gridspec.

    It failed SILENTLY, which is why it needs a test rather than a docstring:
    text is drawn in points and does not stretch with the boxes, so a distorted
    graph reads as a deliberate style. It reached Alex looking merely odd.
    """
    _agg()
    import matplotlib.pyplot as plt
    g = gated()
    try:
        fig, axes = plt.subplots(1, 3, figsize=(18, 3))
        g.render(ax=axes[1])
        fig.canvas.draw()
        ax = axes[1]
        box = ax.get_window_extent()
        per_x = (box.width / fig.dpi) / (ax.get_xlim()[1] - ax.get_xlim()[0])
        per_y = (box.height / fig.dpi) / (ax.get_ylim()[1] - ax.get_ylim()[0])
    finally:
        plt.close("all")
    assert per_x == pytest.approx(per_y, rel=1e-6), (
        f"{per_y / per_x:.1f}x distortion in a supplied axes")


def test_an_observed_variable_is_marked():
    """A node we were TOLD and a node inferred at 1.00 must not look the same.

    They did. Ten of twenty-nine nodes in a real graph sat at 1.00 and were
    indistinguishable, while the README promised "observed variables
    highlighted". Only the bar moved, and a bar at 1.00 is a bar at 1.00
    however it got there.
    """
    _agg()
    import matplotlib.pyplot as plt

    from probability_flow import viz
    g = gated()
    told = g.by_name("The calibration had expired")
    told.observe(True)
    try:
        ax = g.render()
        edges = {}
        for p in ax.patches:
            if hasattr(p, "get_edgecolor") and hasattr(p, "get_width"):
                edges.setdefault(tuple(round(c, 3) for c in p.get_edgecolor()), 0)
                edges[tuple(round(c, 3) for c in p.get_edgecolor())] += 1
    finally:
        plt.close("all")
    import matplotlib.colors as mc
    want = tuple(round(c, 3) for c in mc.to_rgba(viz.OBSERVED))
    assert want in edges, "no node is drawn in the observed colour"


def test_the_node_family_is_visible():
    """Conjunctive, disjunctive and independent must be tellable apart."""
    _agg()
    import matplotlib.pyplot as plt

    from probability_flow import logical, viz

    def mk(name, module, **kw):
        return type(name, (), {"__module__": module, **kw})()
    assert viz._family(logical.And()) == "∧"
    assert viz._family(logical.Or()) == "∨"
    assert viz._family(mk("Or", "probability_flow.noisy")) == "∨"
    assert viz._family(mk("And", "probability_flow.noisy")) == "∧"
    assert viz._family(mk("IndependentEvidence", "probability_flow.independent")) == "+"
    assert viz._family(mk("AtLeast", "probability_flow.logical",
                          operator="at_least", k=2)) == "≥2"
    assert viz._family(mk("Table", "probability_flow.cpd")) is None

    # INDEPENDENT IS THE ASSUMED DEFAULT AND GOES UNMARKED. `_family` still
    # reports it, because what a node is and what gets drawn are different
    # questions, but a bubble on nearly every node is clutter saying nothing,
    # and the coloured edges running into an additive node already imply it.
    # Only a node that combines its parents some other way is ambiguous.
    g = gated()
    try:
        drawn = {t.get_text() for t in g.render().texts}
    finally:
        plt.close("all")
    assert viz.FAMILY_ASSUMED not in drawn, (
        "the assumed family is being drawn on every node again")

    h = CausalGraph("families")
    a = h.add_variable("a")
    b = h.add_variable("b")
    both = h.add_variable("both")
    a.set_prior(0.5)
    b.set_prior(0.5)
    a.causes(both)
    b.causes(both)
    both.set_cpd(logical.And())
    try:
        drawn = {t.get_text() for t in h.render().texts}
    finally:
        plt.close("all")
    assert "∧" in drawn, "a conjunctive node lost the glyph that distinguishes it"


def test_edge_colour_is_signed_and_never_invisible():
    """The weight is a signed log-odds ratio with a meaningful zero, so the ramp
    runs over the SIGN with the neutral colour in the middle. A ramp on
    |weight| would throw away the one thing colour is best placed to show.

    Negative is red and positive is BLUE, not green: green reads as "good"
    rather than "true", and RdYlGn's pale yellow middle darkens to a muddy
    olive once the floor below is applied. coolwarm's middle is grey, which
    darkens cleanly and is the right reading anyway -- zero bits say nothing.

    The floor is the other half, and it is not cosmetic: the middle of any
    diverging map is pale by construction (coolwarm's is luminance 0.87) and
    the generator's default weights start at 0.5 bits -- so without it a whole
    band of real edges would be drawn in something close to white.
    """
    _agg()
    import matplotlib.colors as mc

    from probability_flow import viz

    red = mc.to_rgb(viz._weight_colour(-4, 4))
    blue = mc.to_rgb(viz._weight_colour(+4, 4))
    assert red[0] > red[1] and red[0] > red[2], "the negative end is not red"
    assert blue[2] > blue[0] and blue[2] > blue[1], "the positive end is not blue"

    # monotone: a stronger edge never reads weaker
    seen = [viz._weight_colour(b, 4) for b in (-4, -2, -1, 0, 1, 2, 4)]
    assert len(set(seen)) == len(seen)

    # nothing anywhere on the ramp is paler than the floor
    for b in [x / 2 for x in range(-8, 9)]:
        r, g, bl = mc.to_rgb(viz._weight_colour(b, 4))
        lum = 0.299 * r + 0.587 * g + 0.114 * bl
        # 1/255: the floor is applied in float and the colour is then quantised
        # to an 8-bit hex, which can round a channel back up by one step
        assert lum <= viz.RAMP_FLOOR + 1 / 255, f"{b:+} bits is {lum:.3f}, pale"

    # and the ends survive the floor untouched
    assert viz._weight_colour(-4, 4) == viz._weight_colour(-4, 4, viz.RAMP, 1.0)
    assert viz._weight_colour(+4, 4) == viz._weight_colour(+4, 4, viz.RAMP, 1.0)

    # ONE definition of the ramp. The function default and the dataclass were
    # allowed to drift apart once, leaving a direct call on the old map.
    assert viz.Style().ramp == viz.RAMP
    assert viz._weight_colour(1.0, 4) == viz._weight_colour(1.0, 4, viz.RAMP)


def test_the_bubble_keeps_left_and_the_badge_keeps_right():
    """Two markers hang off a node: the family bubble and the evidence chip.

    The chip used to take whichever of the four corners was emptiest, so on any
    node that also had a bubble the two could land in the same top-left corner
    and overlap. Giving each a SIDE removes the collision by construction
    rather than by luck, and leaves the chip only the top-or-bottom choice.

    Read off DRAWN_MARKS -- what render put down -- not off the placement rule,
    which would agree with itself however the drawing came out.
    """
    _agg()
    import pathlib

    from probability_flow import from_json, viz

    g = from_json(pathlib.Path("examples/speeding-camera.json").read_text())
    g.by_name("The calibration had expired").observe(True)
    g.render(family=True)

    marks = {}
    for kind, name, left, cy, w, h in viz.DRAWN_MARKS:
        marks.setdefault(name, {})[kind] = (left, cy, w, h)
    assert any("badge" in m for m in marks.values()), "no badge was drawn at all"
    assert any("bubble" in m for m in marks.values()), "no bubble was drawn"

    for name, m in marks.items():
        if "badge" not in m or "bubble" not in m:
            continue
        bl, _, bw, _ = m["badge"]
        gl, _, gw, _ = m["bubble"]
        assert gl + gw <= bl, (
            f"{name}: the bubble ends at {gl + gw:.2f} but the badge starts at "
            f"{bl:.2f} -- they overlap")


def test_a_long_title_wraps_instead_of_running_off_the_figure():
    """A graph's own `name` is the default heading, and names are sentences.

    The title was drawn as ONE line at any length, centred inside an axes whose
    width the drawing had already fixed, so a long one ran off both sides and
    was silently clipped -- silent because text is drawn in points and nothing
    about the layout notices. The legend had the sibling bug in the other
    direction, widening the figure to fit itself.

    A single word longer than the drawing cannot be wrapped, so the figure is
    allowed to give way there rather than clip it.
    """
    _agg()
    import pathlib

    from probability_flow import from_json, viz

    g = from_json(pathlib.Path("examples/speeding-camera.json").read_text())
    size = viz.Style().fontsize + 3.0
    long_title = ("Did the camera record a violation, given that the "
                  "calibration had expired and the limit on that stretch was "
                  "thirty miles per hour?")

    short = g.render(title="Short")
    assert viz.text_width(long_title, size) > (short.get_xlim()[1]
                                               - short.get_xlim()[0]), (
        "the probe title is not actually wider than the drawing, so this test "
        "could not catch the bug it exists for")

    for title in (long_title, "Short", "Pneumonoultramicroscopicsilicovolcanoconiosis" * 2):
        ax = g.render(title=title)
        x0, x1 = ax.get_xlim()
        drawn = [t.get_text() for t in ax.texts if t.get_text() in title
                 or t.get_text() in title.split()]
        lines = viz.wrap_to_width(title, size, max(x1 - x0, 3.2))
        assert all(viz.text_width(ln, size) <= (x1 - x0) + 1e-6 for ln in lines), (
            f"{title[:30]!r}: a title line is wider than the figure")
        assert drawn, "the title was not drawn at all"


def test_a_lone_number_on_the_bar_says_which_state_it_is():
    """When one slice is too narrow for its own number, the other one's figure
    floats in the middle of a wide bar and the reader has to work out which
    slice it sits in. The key underneath names both ends, so the NUMBER is the
    ambiguous part, and it names its state only in that case -- a mid-range node
    printing both numbers is already unambiguous and pays nothing.
    """
    _agg()
    import pathlib

    from probability_flow import from_json

    g = from_json(pathlib.Path("examples/speeding-camera.json").read_text())
    g.by_name("The calibration had expired").observe(True)
    ax = g.render()
    drawn = [t.get_text() for t in ax.texts]

    # observed at 1.00: one slice has the whole bar, so it must name its state
    assert any(t.startswith("1.00 ") for t in drawn), (
        f"a lone 1.00 was printed bare: {[t for t in drawn if '1.00' in t]}")
    # and a node printing both numbers still prints them bare
    assert "0.70" in drawn and "0.30" in drawn, (
        "a two-number bar grew state names it does not need")


def test_a_generated_handle_is_not_used_as_a_title():
    """`generated/17` at the top of a figure tells a reader nothing about the
    picture. The hypothesis proposition is the better fallback -- it is the one
    piece of text a causal graph is guaranteed to be about.

    The guard runs both ways: a hypothesis called `H` is no more a title than
    `generated/3`, so when neither reads as one the name stands rather than
    being replaced by something equally opaque.
    """
    _agg()
    import pathlib

    from probability_flow import from_json
    from probability_flow.viz import _heading

    g = from_json(pathlib.Path("examples/speeding-camera.json").read_text())
    assert _heading(g, "Mine") == "Mine", "an explicit title must always win"
    assert _heading(g, None) == g.name, "a name that reads as one must survive"

    handle = from_json(pathlib.Path("examples/speeding-camera.json").read_text())
    handle.name = "generated/17"
    assert _heading(handle, None) == handle.hypothesis.name, (
        "a handle should have fallen back to the hypothesis")

    both = from_json(pathlib.Path("examples/speeding-camera.json").read_text())
    both.name = "generated/3"
    both.hypothesis.name = "H"
    assert _heading(both, None) == "generated/3", (
        "an opaque hypothesis is no better than an opaque name")


def test_annotations_label_weighted_edges_and_never_a_constitutive_one():
    """Off by default: the ramp already carries sign and magnitude as colour, so
    a number is a precision affordance and switching them all on is how a
    drawing becomes cluttered.

    A constitutive edge has no weight, and a table CPD has no single number for
    an edge, so neither may collect an empty label.

    twelve-angry-men is the probe because it has both kinds in quantity: 11
    constitutive edges and 47 others. speeding-camera cannot test this at all --
    its children are logical, so no edge of it carries a per-edge weight and
    the flag correctly changes nothing there.
    """
    _agg()
    import pathlib
    import re

    from probability_flow import from_json

    NUM = re.compile(r"^[+-]\d+\.\d$")

    def labels(ax):
        return [t.get_text() for t in ax.texts if NUM.match(t.get_text())]

    g = from_json(pathlib.Path("examples/twelve-angry-men.json").read_text())
    kinds = [type(e).__name__ for e in g.edges()]
    constitutive = kinds.count("Constitutive")
    assert constitutive, "the probe graph has no constitutive edge to protect"

    off = labels(g.render())
    on = labels(g.render(annotations=True))
    assert set(off) <= set(on), "turning annotations on dropped a gate's label"
    assert len(on) > len(off), f"annotations=True labelled nothing extra: {on}"

    # every weighted causal edge may gain one; the constitutive edges may not,
    # so the total can never reach the edge count
    # a loose bound, but it is the one that bites: labelling every edge
    # regardless of kind would put the count past the edges able to carry one
    non_constitutive = len(kinds) - constitutive
    assert len(on) <= non_constitutive, (
        f"{len(on)} labels but only {non_constitutive} edges could carry one "
        f"-- something unweighted collected a label")


def test_constitutive_shape_and_colour_are_independent_channels():
    """Shape and hue answer different questions, so they are separate knobs:
    "how many strands, dotted or not" and "what colour". The combination is the
    point -- a double dotted green line is a legitimate answer and would not be
    reachable if the modes were one enumeration.

    Green is the one hue the drawing does not otherwise spend. It was ruled out
    for WEIGHTS because green reads as "good" rather than "true"; a constitutive
    edge carries no valence to misread, so that objection does not reach here.
    """
    _agg()
    import pathlib

    from probability_flow import from_json, viz

    g = from_json(pathlib.Path("examples/speeding-camera.json").read_text())

    for shape in list(viz._STRANDS) + ["arrow", "diamond", "brace"]:
        for colour in ("neutral", "green"):
            g.render(constitutive=shape, constitutive_colour=colour)

    assert viz._constit_colour(viz.Style()) == viz.CONSTIT_GREEN
    assert viz._constit_colour(viz.Style(constitutive_colour="neutral")) == viz.CONSTIT
    # any colour, not only the two names
    assert viz._constit_colour(viz.Style(constitutive_colour="#123456")) == "#123456"

    # the dots must not be the gate's dash: both say "special", and they have
    # to say different specials
    assert viz.CONSTIT_DOTS[1][0] < 0.5, "the dots have become dashes"

    # the strands have to read as ONE special line rather than as two lines
    # that happen to be parallel, which is a question of how far apart they are
    assert viz.CONSTIT_GAP <= 0.02, "the strands have drifted back apart"


def test_a_caller_s_small_axes_does_not_leave_text_outside_its_box():
    """The layout is in INCHES and text is in POINTS, and only one of the two
    follows a caller's axes.

    `set_aspect("equal")` stops the drawing being stretched. It does not stop it
    being shrunk: a graph that lays out at 18.6 inches, given a 6.9 inch panel,
    has every box scaled to 0.37 of its size while every label stays the size it
    was. The result is sentences several times wider than the nodes they belong
    to, overlapping everything, and it is silent because nothing in a layout
    computed in inches ever measures a point.

    So the fonts take the same factor the geometry took, down to a floor past
    which the label is truncated instead. A drawing of 3pt text is not a smaller
    drawing, it is an unreadable one.
    """
    _agg()
    import matplotlib.pyplot as plt

    from probability_flow import viz

    g = gated()
    try:
        # deliberately far too little room for this graph
        fig, ax = plt.subplots(figsize=(2.4, 2.0))
        g.render(ax=ax, grow_figure=False)
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        scale = viz._axes_scale(ax, x1 - x0, y1 - y0)
        assert scale < 0.9, "the probe axes is not actually cramped"

        # match a text to a node by WHERE IT WAS DRAWN rather than by what it
        # says, so the heading above the drawing cannot be mistaken for a label
        placed = [(n, x, y, w, h) for n, x, y, w, h in viz.DRAWN_NODES]
        checked = 0
        for txt in ax.texts:
            tx, ty = txt.get_position()
            node = next((p for p in placed
                         if abs(tx - p[1]) <= p[3] / 2 and abs(ty - p[2]) <= p[4] / 2),
                        None)
            if node is None or not txt.get_text():
                continue
            avail = scale * (node[3] - 2 * viz.PADX)
            for line in txt.get_text().split("\n"):
                assert viz.text_width(line, txt.get_fontsize()) <= avail + 1e-6, (
                    f"{node[0]!r}: a line is "
                    f"{viz.text_width(line, txt.get_fontsize()):.2f}in wide in a "
                    f"box that allows {avail:.2f}in")
            checked += 1
        assert checked, "no node label was matched, so this test checked nothing"
    finally:
        plt.close("all")

    # and a render that owns its figure is untouched by any of it
    try:
        own = g.render()
        assert viz._axes_scale(own, *own.figure.get_size_inches()) == pytest.approx(
            1.0, abs=1e-6), "render's own figure is no longer one inch per unit"
    finally:
        plt.close("all")


def test_a_small_axes_grows_the_figure_rather_than_shrinking_the_drawing():
    """Scaling type down to match shrunken geometry is faithful and useless.

    The bar and the badge are geometry, so they shrink with it, and a drawing
    whose every part is illegible is not an improvement on one whose type is too
    big. Both are the same mistake: squeezing a drawing into a cell too small
    for it. So the figure is enlarged instead, which leaves every sibling axes
    in proportion because a subplot's cell is a fixed FRACTION of the figure.
    """
    _agg()
    import matplotlib.pyplot as plt

    from probability_flow import viz

    g = gated()
    try:
        fig, axes = plt.subplots(1, 2, figsize=(3.0, 2.0))
        before = tuple(fig.get_size_inches())
        for ax in axes:
            g.render(ax=ax)
        after = tuple(fig.get_size_inches())
        assert after[0] > before[0] or after[1] > before[1], (
            f"the figure stayed at {before} for a drawing that does not fit")

        for ax in axes:
            x0, x1 = ax.get_xlim()
            y0, y1 = ax.get_ylim()
            assert viz._axes_scale(ax, x1 - x0, y1 - y0) >= viz.FIT_TOL, (
                "a panel is still cramped after the figure grew")
            assert not any("…" in t.get_text() for t in ax.texts), (
                "a label was truncated on a figure that was given the room")
    finally:
        plt.close("all")
