"""Draw the figures the documentation pages embed, and write them to `docs/figures/`.

    uv run --group dev python illustrations/build.py

WHY THE OUTPUT IS COMMITTED. The site is built with mkdocs and the theme and
nothing else: matplotlib is not installed at publish time and will not be, since
`probability_flow` has no dependencies and the `viz` extra is optional. So a
figure cannot be drawn when the page is served. It is drawn here, by hand, and
the SVG goes into the repository next to the markdown that embeds it.

WHY THE FIGURES ARE WHITE RATHER THAN TRANSPARENT. The site has a dark mode, and
`probability_flow.viz` draws dark ink and fills several things `"white"`
unconditionally. On a transparent background every one of those disappears into
a dark page. A white canvas reads as a deliberate card in both themes, and
`docs/stylesheets/figures.css` gives it a border so it looks like one. A dark
palette belongs inside `viz`, not in a workaround here.

ONE THING TO KNOW IF YOU REUSE THESE SVGs. matplotlib writes a DOCTYPE into
every SVG it saves. mkdocs and browsers do not care. A published Artifact does:
it refuses an XML supporting file that uses DTD machinery, with a message that
does not obviously point at the DOCTYPE. Strip it if the file is going there.

EVERY FIGURE IS BUILT FROM THE LIBRARY, never drawn by hand, so a figure cannot
depict a graph the library would not produce. Two of them load the worked
document that ships with the source distribution, which is the same file the
format reference links to.
"""

import pathlib

import matplotlib

matplotlib.use("Agg")

import probability_flow as pf
from illustrations import demo_graph
from probability_flow import reveal

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "figures"

#: DETERMINISTIC OUTPUT, so `git status` means something. Without these, every
#: rebuild rewrites every figure even when no drawing changed: matplotlib stamps
#: the current time into the SVG metadata and salts its clip-path ids randomly.
#: The result was twenty line changes per untouched file, which hides the figure
#: that did change and puts noise in the history of a directory whose whole
#: point is that its contents are reviewed.
matplotlib.rcParams["svg.hashsalt"] = "probability-flow"


def sidewalk():
    """The graph from the front page, which is the first one a reader writes."""
    g = pf.CausalGraph("Why is the sidewalk wet?")
    rain = g.add_variable("It rained last night")
    sprinkler = g.add_variable("The sprinkler ran")
    wet = g.add_variable("The sidewalk is wet")
    rain.set_prior(0.2)
    sprinkler.set_prior(0.4)
    rain.causes(wet)
    sprinkler.causes(wet)
    wet.set_cpd(pf.CPT(causes=[rain, sprinkler], table=[[0.01, 0.90],
                                                        [0.90, 0.99]]))
    g.hypothesis = sprinkler
    return g, {}


def sidewalk_wet():
    """The same graph with the sidewalk observed wet: explaining away, drawn."""
    g, _ = sidewalk()
    wet = g.by_name("The sidewalk is wet")
    return g, {"observations": {wet: True}}


def sidewalk_wet_and_rained():
    """And with the rain known too, which is what pulls the sprinkler back down."""
    g, _ = sidewalk()
    wet = g.by_name("The sidewalk is wet")
    rain = g.by_name("It rained last night")
    return g, {"observations": {wet: True, rain: True}}


def _speeding_camera():
    # `examples/`, NOT `docs/examples/`. The second is a gitignored copy staged
    # at site-build time, so reading it made the figures depend on a generated
    # artifact: after a version bump regenerated the source, the stale copy was
    # still stamped with the old version and the reader refused it outright.
    # One source for each document, which is the rule the whole `docs/` tree
    # already follows.
    text = (ROOT / "examples" / "speeding-camera.json").read_text()
    return pf.from_json(text)


def edge_kinds():
    """Both edge kinds and a gate, in one graph that was not built for the figure.

    The worked document: `causal` arrows, the constitutive pair into the
    definitional hypothesis drawn as a double line, and the gate drawn as a
    switch sitting on the edge it modulates rather than as an arrow of its own.
    """
    return _speeding_camera(), {"legend": True}


def reveal_full():
    """Everything there is to know, which is what nobody in the game is shown."""
    return _speeding_camera(), {}


def reveal_induced():
    """The same graph as a judge shown four of its nodes sees it.

    What `induce` returns is an ordinary graph, so it draws with the same call.
    The nodes nobody mentioned are not faded out, they are GONE: their
    contribution is folded into the baselines of the nodes that remain.
    """
    graph = _speeding_camera()
    #: NAMED RATHER THAN COMPUTED, so the figure depicts one stated reveal and
    #: cannot quietly change shape when the document does. The hypothesis, both
    #: of its constituents, and the camera. Virtual evidence is not named here
    #: because it rides along with the variable it hangs off: `induce` refuses a
    #: reveal set that names one on its own. Not shown: that the camera was
    #: calibrated, which gates the camera's edge, nor whether its calibration
    #: had expired.
    shown = {"v4", "v1", "v2", "v5"}
    missing = shown - {v.id for v in graph.variables}
    if missing:
        raise KeyError(f"{sorted(missing)} are not in the worked document any "
                       "more, so this figure would depict a reveal set that "
                       "does not exist")
    return reveal.induce(graph, revealed=shown), {}


# ---------------------------------------------------------------- the drawing page
#
# These use `demo_graph`, which is a FIXTURE rather than an argument: it exists
# to carry every mark at once, because for several of these keywords no shipped
# document can show the difference. See its module docstring.


def marks():
    """Every mark the renderer draws, in one picture, with the key that names them.

    The legend is the annotation. It lists only the marks this graph actually
    uses rather than all of them, which is also the argument for turning it on
    for a reader who has not seen one of these drawings before.
    """
    return demo_graph.build(), {"legend": True}


def demo_default():
    """The same graph with no keywords at all, which is the `before` of three
    comparisons below. ONE FILE RATHER THAN THREE: the default drawing is the
    same picture whichever setting you are about to change, and three identical
    SVGs in the repository would be three things to keep in step."""
    return demo_graph.build(), {}


def flow_right():
    """The same graph transposed, which is what suits a wide page."""
    return demo_graph.build(), {"flow": "right"}


def annotations_on():
    """Every weighted edge prints its bits, each in its own edge's colour."""
    return demo_graph.build(), {"annotations": True}


def _constituted():
    """Two claims and the definition they constitute, and nothing else.

    DELIBERATELY TINY. The difference between these shapes is the gap between
    two strands, which is 0.0135 inches: on a whole-graph figure scaled to the
    width of a page that is about one pixel, so the comparison the figure exists
    to make would not survive being looked at. Three nodes keeps the edges large
    enough to read.
    """
    g = pf.CausalGraph("Was entry unauthorised?")
    forced = g.add_variable("The lock showed tool marks")
    nokey = g.add_variable("No key was used that morning")
    forced.set_prior(0.30)
    nokey.set_prior(0.45)
    entry = g.add_definition("Entry was unauthorised")
    forced.constitutes(entry)
    nokey.constitutes(entry)
    entry.set_cpd(pf.logical.And(over=[forced, nokey]))
    g.hypothesis = entry
    return g


def constitutive_double():
    """The default: two fine strands, close enough to read as one line."""
    return _constituted(), {}


def constitutive_dotted():
    """Round dots, kept deliberately distinct from the gate's long dash."""
    return _constituted(), {"constitutive": "dotted"}


def constitutive_triple():
    """Three strands, which begin to merge into a band at figure size."""
    return _constituted(), {"constitutive": "triple"}


#: figure name -> the function that builds it. The name is the file stem, so
#: `docs/figures/sidewalk.svg` is embedded as `figures/sidewalk.svg`.
FIGURES = {
    "sidewalk": sidewalk,
    "sidewalk-wet": sidewalk_wet,
    "sidewalk-wet-and-rained": sidewalk_wet_and_rained,
    "edge-kinds": edge_kinds,
    "reveal-full": reveal_full,
    "reveal-induced": reveal_induced,
    "marks": marks,
    "demo-default": demo_default,
    "flow-right": flow_right,
    "annotations-on": annotations_on,
    "constitutive-double": constitutive_double,
    "constitutive-dotted": constitutive_dotted,
    "constitutive-triple": constitutive_triple,
}


def build(names=None, out=OUT):
    """Draw each figure and return the paths written, in the order built."""
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name in (names or FIGURES):
        graph, kwargs = FIGURES[name]()
        ax = pf.render(graph, **kwargs)
        path = out / f"{name}.svg"
        ax.figure.savefig(path, format="svg", facecolor="white",
                          metadata={"Date": None})
        plt.close(ax.figure)
        written.append(path)
    return written


if __name__ == "__main__":
    for path in build():
        print(f"{path.relative_to(ROOT)}  {path.stat().st_size:>7,} bytes")
