"""Looking at a graph.

Two views, because they answer different questions:

- `to_text(graph)` needs no dependencies and always works.  It is the one you
  reach for when something is wrong, because it shows the *parameters*.
- `graph.render()` draws the DAG with matplotlib, causes above effects.  It is
  the one you reach for to see the shape.

Both show posteriors when the graph is complete, and both mark observed
variables, so you can see what the evidence did.

The drawing has a vocabulary, and each part of it says one thing:

    an arrow              one variable is among the causes of another
    a blue arrow          one variable is part of what another MEANS
    a pole and two arcs   a gate: how much that edge carries depends on a
                          third variable, and the blade's angle is how far
                          that variable is believed
    a chip on a node      virtual evidence has fired, this many bits, this way
    a thick border        the hypothesis
    a dashed outline      the caller asked for this node to be shown as absent

Nothing in here knows what a reveal game is. Presence and polarity arrive in a
plain dict from whoever is drawing, and the library ascribes no meaning to node
metadata -- see `render`.
"""

from __future__ import annotations

import difflib
import math
from dataclasses import dataclass, field


def depths(graph) -> "dict[int, int]":
    """Longest path from a root to each variable: the drawing layer."""
    depth: "dict[int, int]" = {}
    for v in graph.topological_order():
        parents = graph._parents(v)
        depth[id(v)] = 1 + max((depth[id(p)] for p in parents), default=-1)
    return depth


def _observed_states(graph, observations) -> dict:
    """What is actually being conditioned on, as `{id(variable): state}`.

    Derived from `inference._observations`, deliberately, so the display cannot
    drift from the semantics. It used to be computed here three separate ways --
    the keys of the dict regardless of value, the recorded state of Evidence
    nodes only, and again inside the per-node note: and all three disagreed
    with inference in different cases: a `{v: None}` entry printed as observed
    while inference correctly treated it as unobserved, a plainly observed
    variable got no marker at all despite the beliefs being conditioned on it,
    and the note reported the recorded state rather than the one in force for
    this query.
    """
    from .inference import _observations

    by_id = {id(v): v for v in graph.variables}
    return {
        i: by_id[i].states[idx]
        for i, idx in _observations(graph, observations).items()
    }


def _beliefs(graph, observations):
    if not graph.is_complete:
        return None
    from .query import marginals
    return marginals(graph, observations)


def _evidence_note(v, effective: dict) -> str:
    """A one-line note for an evidence node.

    Deliberately total. `to_text` is the view you reach for when something is
    wrong, so it must not raise on a graph that is wrong. It used to call
    `likelihood_ratio` unconditionally, which crashed on every categorical
    node and on exactly the half-built graph a failed `add_evidence` used
    to leave behind.
    """
    from .evidence import Evidence

    if not isinstance(v, Evidence):
        return ""
    if id(v) in effective:
        state = f"observed {effective[id(v)]!r}"
    else:
        state = "unobserved"
    try:
        lr = f", LR {v.likelihood_ratio:.4g}"
    except Exception:
        lr = ""
    return f"  [observation of {v.about.name}{lr}, {state}]"


def to_text(graph, observations=None) -> str:
    """A plain-text view of the structure *and* the numbers."""
    lines = []
    title = graph.name or "causal graph"
    lines.append(f"{title}: {len(graph)} variables, {len(graph.edges())} edges")

    # `_beliefs` also reports WHY there are none; `to_text` already says that
    # in its own words, on its own line, so it takes the marginals only.
    belief, _why = _beliefs(graph, observations)
    effective = _observed_states(graph, observations)
    if not graph.is_complete:
        missing = ", ".join(repr(v.name) for v in graph.missing_cpds())
        lines.append(f"  incomplete: no CPD for: {missing}")

    for v in graph.topological_order():
        parents = graph._parents(v)
        origin = (
            "root (uncaused)" if not parents
            else "caused by " + ", ".join(repr(p.name) for p in parents)
        )
        mark = _evidence_note(v, effective)
        if not mark and id(v) in effective:
            mark = f"  [observed {effective[id(v)]!r}]"
        lines.append(f"\n  {v.name}  ({origin}){mark}")
        if belief is not None:
            d = belief[v]
            # One number for a binary node, as in the rows below. And %.4g
            # rather than %.4f, which rounded a rare thing to 0.0000 and its
            # complement to 1.0000 on the line above its own CPD.
            shown = (f"{d.probabilities[1]:.4g}" if v.is_binary else
                     ", ".join(f"{s}={p:.4g}"
                               for s, p in zip(v.states, d.probabilities)))
            lines.append(f"      P = {shown}")
        try:
            cpd = graph._cpd(v)
        except KeyError:
            lines.append("      (no CPD)")
            continue
        rows = list(cpd.as_table().rows())
        conditions = [_condition(cpd, a) for a, _ in rows]
        width = max((len(c) for c in conditions), default=0)
        for (assignment, dist), cond in zip(rows, conditions):
            # A binary node needs one number. P(true) is what P(X | ...) means
            # to everyone, and the complement is not worth a column.
            body = (f"{dist[1]:.4g}" if v.is_binary else
                    ", ".join(f"{s}:{p:.4g}" for s, p in zip(v.states, dist)))
            lines.append(f"      P({v.name!r} | {cond:<{width}}) = {body}")
    return "\n".join(lines)


def _condition(cpd, assignment) -> str:
    """`A=False, B=True ` -- each state padded to the widest of its own variable.

    Without the padding the `=` in a CPD listing lands in a different column on
    every row, because `True` is a character shorter than `False` and state
    names are rarely the same length.
    """
    if not cpd.parents:
        return "nothing"
    return ", ".join(
        f"{p.name!r}={str(p.states[i]):<{max(len(str(s)) for s in p.states)}}"
        for p, i in zip(cpd.parents, assignment)
    )


# ---------------------------------------------------------------- palette

INK        = "#1b1f24"
CAUSAL     = "#46525f"
CONSTIT    = "#44505c"   # see `constitutive`: the DOUBLE LINE carries it now
#: Green is the one hue the drawing does NOT otherwise spend. The ramp runs
#: red-grey-blue and the gate is purple, so green says "a different kind of
#: edge" without colliding with anything that means a quantity. It was ruled
#: out for WEIGHTS because green reads as "good" rather than "true"; a
#: constitutive edge carries no valence to misread, so that objection does not
#: reach here.
CONSTIT_GREEN = "#1b7f4f"
#: How large `grow_figure` is allowed to make a caller's figure, in inches.
#: Past this the drawing really is too big for any page and shrinking it is the
#: only option left, so the type floor and the truncation take over.
MAX_FIGURE_IN = 42.0

#: How close to exact counts as exact. Subplot packing routinely lands a
#: fraction of a percent short of the drawing's own extent, and treating that
#: as a shortfall truncates the longest line of every box on a figure that fits.
FIT_TOL = 0.995

#: Round dots, deliberately not the gate's long dash: both say "this line is
#: special", and they have to say different specials.
CONSTIT_DOTS = (0, (0.1, 1.9))
#: Half the separation the strands started with. The pair has to read as ONE
#: special line rather than as two lines that happen to be parallel, and at the
#: old spacing a reader resolved them as two.
CONSTIT_GAP = 0.0135
GATE       = "#6b3fa0"   # purple: the weight ramp took green->red
TRUE_C     = "#3b4cc0"   # coolwarm_r at +1: blue is "true", with less
FALSE_C    = "#b40426"   # valence attached to it than green had
FRONTIER   = "#d08a00"
OBSERVED   = "#c07a00"   # amber: told to us, as against inferred
CLAIM      = "#1a63a8"
CLAIM_EDGE = "#1a63a8"
#: ONE definition each, because Style and the function below both need them and
#: a second copy is a default that can drift -- it already had, with Style saying
#: coolwarm and the function still saying RdYlGn, so a direct call got the wrong map.
RAMP = "coolwarm_r"        # reversed: POSITIVE is blue, negative red
RAMP_FLOOR = 0.62          # no colour on the ramp may be paler than this

NEUTRAL_EDGE = "#8a949d"   # a weight of zero carries nothing
BAR_TRACK  = "#dcdfe3"
BAR_FILL   = "#5b6670"
NODE_FACE  = "#ffffff"
NODE_EDGE  = "#9aa5b1"
DEF_FACE   = "#f5f4f1"   # was a blue tint, which the ramp now owns
GHOST      = "#b7bec7"

LINEH_FACTOR = 1.34     # line box as a multiple of the point size
PADX, PADY = 0.13, 0.10

_FP = None
_WCACHE: dict = {}


def _patches():
    """matplotlib's patch classes, imported on first use.

    The core installs with no dependencies and `to_text` must keep working
    there, so nothing in this module may import matplotlib at import time.
    """
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
    return Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle


def text_width(s: str, size: float) -> float:
    """Width of `s` in INCHES at `size` points -- measured, not estimated.

    Estimating from a character count is what made every long label overflow
    its box: a line of 18 narrow characters and a line of 18 wide ones are not
    the same width, and no single per-character constant makes both fit.
    """
    global _FP
    if _FP is None:
        from matplotlib.font_manager import FontProperties
        _FP = FontProperties(family="DejaVu Sans")
    key = (s, size)
    if key not in _WCACHE:
        if not s.strip():
            _WCACHE[key] = 0.0
        else:
            # measure at a fixed size and scale: TextPath is the expensive part
            from matplotlib.textpath import TextPath
            w = TextPath((0, 0), s, size=100, prop=_FP).get_extents().width
            _WCACHE[key] = w / 100 * size / 72.0
    return _WCACHE[key]


def _axes_scale(ax, data_w, data_h):
    """Real inches per data unit, for a drawing the caller gave an axes to.

    THE LAYOUT IS COMPUTED IN INCHES AND TEXT IS DRAWN IN POINTS, and only one
    of those two follows the axes. When `render` owns the figure the figsize IS
    the layout extent, so the ratio is exactly 1 and this changes nothing. When a
    caller composes panels it is not: a 18.6 inch drawing in a 6.9 inch panel has
    its boxes scaled to 0.37 of their size while every label stays the size it
    was, which is how a figure comes out with sentences three times wider than
    the nodes they belong to.

    Taken from the axes' ALLOTTED CELL rather than its drawn extent, because
    `adjustable="box"` shrinks the drawn extent at draw time and the value is
    needed before anything is drawn.
    """
    fig_w, fig_h = ax.figure.get_size_inches()
    cell = ax.get_position()
    return min((cell.width * fig_w) / max(data_w, 1e-9),
               (cell.height * fig_h) / max(data_h, 1e-9))


def _fit_lines(lines, avail_w, avail_h, size):
    """Truncate wrapped label lines to a box, in real inches.

    Only ever bites when the font has hit `min_fontsize` and so is larger than
    the drawing's own scale, which is the one case where the layout's promise
    that a label fits its box no longer holds.
    """
    lineh = size * LINEH_FACTOR / 72.0
    keep = max(1, int(avail_h / lineh + 1e-9)) if lineh else len(lines)
    out, clipped = [], len(lines) > keep
    for line in lines[:keep]:
        if text_width(line, size) <= avail_w:
            out.append(line)
            continue
        lo = line
        while lo and text_width(lo + "\u2026", size) > avail_w:
            lo = lo[:-1]
        out.append((lo + "\u2026") if lo else "\u2026")
        clipped = True
    if clipped and out:
        out[-1] = out[-1] if out[-1].endswith("\u2026") else out[-1] + "\u2026"
    return out


def _reads_as_a_title(s) -> bool:
    """Whether a string is a NAME or a HANDLE.

    One rule, and a crude one: a handle has no whitespace.

    THIS IS NOT LAZINESS, SO PLEASE DO NOT "FIX" IT. The obvious discriminator
    is `metadata["generator"]`, and the renderer may not read it. This library
    has a standing promise to ascribe NO meaning to the metadata container --
    it is opaque by construction, it round-trips verbatim, and no module in the
    package looks inside it. A renderer that read one key to decide a title
    would be the first thing to break that promise, and it would break it by
    agreeing key names with whatever happens to write documents this month.

    Anything cleverer that stays inside the promise would have to recognise the
    shapes generators emit today, which is the same coupling wearing a hat. So:
    whitespace. The real fix belongs upstream, in whatever names the document.
    """
    return bool(s) and any(c.isspace() for c in s)


def _heading(graph, title):
    """What goes at the top of the figure.

    An explicit `title` always wins. Otherwise the document's own `name` -- but
    only when it reads like one. Generators name their output things like
    `generated/17`, and that at the top of a picture tells a reader nothing
    about what they are looking at, while the hypothesis proposition is the one
    piece of text a causal graph is guaranteed to be about.

    The guard runs both ways: a hypothesis called `H` is no more a title than
    `generated/3` is, so when neither reads as one the name stands. The real
    fix is upstream, in whatever wrote the document; this is the fallback.
    """
    if title is not None:
        return title
    name = (getattr(graph, "name", None) or "").strip()
    if _reads_as_a_title(name):
        return name
    hyp = getattr(getattr(graph, "hypothesis", None), "name", "") or ""
    return hyp.strip() if _reads_as_a_title(hyp.strip()) else name


def wrap_to_width(s: str, size: float, target: float) -> list:
    """Greedy wrap so no line exceeds `target` inches."""
    words, lines, cur = s.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if cur and text_width(trial, size) > target:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines or [s]


# ---------------------------------------------------------------- options

@dataclass
class Style:
    """How a renderer draws.  Every knob a candidate varies lives here."""
    flow: str = "down"             # "down" | "right"
    routing: str = "curve"         # "curve" | "direct" -- see `_curved`
    curve: float = 0.50            # an UPPER bound on the pull; monotonicity
                                   # usually binds first, on about nine edges in
                                   # ten, so the shape is set by the geometry
                                   # rather than by this number
    attach: str = "auto"           # "auto" (bias) | "face" (always) | "ray" (never)
    bias: float = 2.0              # exponent on the across-flow fraction; see `_shallowness`
    layering: str = "alap"         # "alap" (compact toward effects) | "asap"
    wrap: float = 1.55             # target label width, inches
    gap: float = 0.26              # minimum gap between boxes, inches
    rank_gap: float = 0.45         # clear air between layers, inches. At 0.72
                                   # the gap was wider than a node box was tall
                                   # -- 0.68 on the generator notebook's graph --
                                   # and 37% of that figure was empty.
    fontsize: float = 9.0
    #: Points below which text stops shrinking to fit a caller's axes. Past this
    #: the label is truncated instead, because a drawing of 3pt text is not a
    #: smaller drawing, it is an unreadable one.
    min_fontsize: float = 4.5
    #: When a caller's axes is too small for the drawing, ENLARGE THE FIGURE
    #: rather than shrink the drawing into it. Shrinking is what makes a figure
    #: unreadable: the boxes, the bars and the badges all go with the type.
    #: Pass False if the figure's size is yours and must not move.
    grow_figure: bool = True
    #: The SHAPE of a constitutive edge: how many strands and whether they are
    #: dotted. "double" reads as "=", which is identity rather than influence.
    constitutive: str = "double"   # double | triple | dotted | double-dotted
                                   # | arrow | diamond | brace
    #: Its HUE, as a separate channel so the two can be combined: "neutral"
    #: (slate, the shape carries everything) or "green", or any colour name.
    constitutive_colour: str = "green"
    gate_glyph: str = "switch"     # "switch" (pole and two throws) | "valve" | "tee" | "tap"
    switch_angle: float = 15.0     # degrees between the two throws
    switch_arm: float = 0.35       # pole to contact, in INCHES -- a fixed size
    switch_bias: float = 0.50      # share of the leftover run given to the lead-in
    switch_track: bool = True      # an arc the blade can rest anywhere on
    gate_label: str = "becomes"    # "becomes" | "switch" | "delta" | "none"
    badge: str = "chip"            # "chip" | "arrowtag" | "dial"
    idle_badge: str = "ring"       # "ring" | "number" (both outcomes) | "off"
    show_prob: str = "bar"         # "bar" | "number" | "none"
    family: bool = True            # mark conjunctive / disjunctive / independent
    weight_colour: bool = True     # colour a causal edge by its signed weight
    weight_scale: float = 4.0      # bits at which the ramp saturates
    ramp: str = RAMP               # reversed, so POSITIVE is blue and negative red
    ramp_floor: float = RAMP_FLOOR  # cap on luminance; see `_weight_colour`
    bar_colors: str = "grey"       # "grey" | "ramp" | "valence" | "tab10"
    #: Print each edge's weight beside it, not only a gate's two throws. OFF by
    #: default: the ramp already carries sign and magnitude as colour, so a
    #: number is a precision affordance rather than the only channel, and
    #: turning them all on is how a drawing becomes cluttered. The name matches
    #: the keyword exactly, on purpose -- this field and its public spelling
    #: were `edge_labels` and `weights`, and the divergence cost someone a
    #: morning.
    annotations: bool = False
    bits_word: str = "bits"        # "bits" | "b"
    badge_outcome: bool = False    # name the outcome on the chip as well
    hypothesis: str = "thick"      # "thick" | "blue" | "none"
    ghost_alpha: float = 0.45      # how far an unrevealed node fades
    frontier: bool = False         # the amber ring -- deferred, off
    hide_inert_gate_edge: bool = True
    legend: bool = False

# ---------------------------------------------------------------- scene

@dataclass
class Scene:
    nodes: list = field(default_factory=list)
    edges: list = field(default_factory=list)     # (u, v, kind, drawn)
    gates: list = field(default_factory=list)     # (src, modulated_src, target, base, gated)
    badges: dict = field(default_factory=dict)    # id(v) -> badge dict
    belief: object = None
    no_belief: str = ""                           # why, when there are none


def _beliefs(graph, observations):
    """Marginals, or None and a reason the picture can print.

    "No numbers" has two causes that used to look identical on the page: the
    graph is unfinished, or the engine will not take it. The first is the
    author's problem and the second is nobody's, and a reader cannot tell them
    apart from an absence. `missing_cpds()` separates them today.

    Deliberately ONE door to inference. A second engine exists in
    `eliminate` and takes graphs this one refuses, but a renderer that quietly
    picked the other engine could draw numbers that disagree with `to_text()`,
    which does not. When inference switches over, the bars appear here with no
    change to this file.
    """
    missing = graph.missing_cpds()
    if missing:
        names = ", ".join(repr(v.name) for v in missing[:3])
        if len(missing) > 3:
            names += f", and {len(missing) - 3} more"
        return None, f"no CPD yet for {names}"
    from probability_flow.query import marginals as _marginals
    try:
        return _marginals(graph, observations), None
    except Exception:
        return None, _why_not(graph, observations)


def _why_not(graph, observations) -> str:
    """Why there are no numbers, said as precisely as the library allows.

    "Slightly over" and "astronomically over" want different wording, and the
    difference is not available from a refusal alone. `eliminate.cost` answers it
    before any arithmetic happens. The LIMIT is imported rather than copied: a
    local copy goes stale the first time the engine moves it, and the figure then
    states a wrong reason with total confidence.
    """
    generic = "no numbers: the engine cannot compute marginals for this graph"
    # `cost` costs nothing, as advertised -- about 40 microseconds even on a
    # thirty-parent node. It briefly did not: it materialised every CPD into a
    # factor before walking the order, so the graphs least likely to compute were
    # the ones where asking WHY hung the drawing. That is fixed upstream, and the
    # width guard this file carried for it is gone.
    try:
        from probability_flow import eliminate
        need = eliminate.cost(graph, None, observations)
        cap = eliminate.MAX_FACTOR_ENTRIES
    except Exception:
        return generic
    if need <= cap:
        return (f"no numbers yet: marginals still go through enumeration, "
                f"though elimination would cost only {need:,}")
    over = need / cap
    how = "just over" if over < 4 else ("far over" if over < 1000 else "beyond")
    return (f"no numbers: too dense for exact inference -- largest factor "
            f"{need:,}, {how} the {cap:,} limit")


def _instrument_bits(e):
    """What each outcome of an instrument is worth, in bits, signed.

    An instrument has TWO weights and they are not mirror images. The window in
    rain.json is +5.6 bits if it reports wet and -4.3 if it reports dry, because
    0.95/0.02 and 0.05/0.98 are not reciprocals. Reporting the positive weight
    under a downward chevron, which is what this used to do, overstates a
    negative observation by a third.

    Only the RATIO appears: the node is childless with a single parent, so the
    common scale cancels in the normalisation and the pair has exactly one
    degree of freedom that moves anything.
    """
    try:
        p1, p0 = e.p_if, e.p_if_not
    except Exception:
        return None, None
    def bits(num, den):
        if den <= 0 or num <= 0:
            return None
        return math.log2(num / den)
    return bits(p1, p0), bits(1 - p1, 1 - p0)


def _weight_bits(cpd, parent):
    """log2 of the edge's strength, without naming the storage field.

    `likelihood_ratios` is being renamed to a weight in bits; both spellings go
    through an accessor, so nothing here has to move when it lands.
    """
    fn = getattr(cpd, "weight", None)          # 1.3.0: bits, directly
    if callable(fn):
        try:
            return float(fn(parent))
        except Exception:
            return None
    fn = getattr(cpd, "likelihood_ratio", None)  # pre-1.3.0 documents
    if callable(fn):
        try:
            lr = float(fn(parent))
            return math.log2(lr) if lr > 0 else None
        except Exception:
            return None
    return None


def build_scene(graph, observations=None, styles=None):
    """Fold virtual evidence into badges; lift gates out of the CPDs."""
    from .edges import Constitutive
    from .evidence import Evidence
    styles = styles or {}
    scene = Scene()
    scene.belief, scene.no_belief = _beliefs(graph, observations)

    folded = {}                       # id(evidence node) -> parent variable
    for v in graph.variables:
        if isinstance(v, Evidence):
            folded[id(v)] = v.about

    scene.nodes = [v for v in graph.topological_order() if id(v) not in folded]

    # --- badges from instruments -------------------------------------
    for ev, parent in folded.items():
        e = next(v for v in graph.variables if id(v) == ev)
        up, down = _instrument_bits(e)
        pol, bits = None, None
        if e.is_observed:
            positive = e.observed == e.states[-1]
            bits = up if positive else down
            if bits is not None:
                pol = "true" if bits > 0 else "false"
            else:
                pol = "true" if positive else "false"
        scene.badges[id(parent)] = {
            "polarity": pol,
            "bits": bits,
            "outcome": (str(e.observed) if e.is_observed else None),
            "up": up, "down": down,
            "label": e.label,
            "live": e.is_observed,
        }

    # --- gates --------------------------------------------------------
    inert = set()
    for v in scene.nodes:
        try:
            cpd = graph._cpd(v)
        except Exception:
            continue
        for g in getattr(cpd, "gates", ()) or ():
            base = _weight_bits(cpd, g.modulates)
            gated = getattr(g, "weight_when_gated", None)      # 1.3.0: bits
            if gated is None:
                lr = getattr(g, "lr_when_gated", None)         # pre-1.3.0
                gated = math.log2(lr) if lr and lr > 0 else None
            scene.gates.append((g.source, g.modulates, v, base, float(gated)
                                if gated is not None else None))
            own = _weight_bits(cpd, g.source)
            if own is not None and abs(own) < 1e-9:
                inert.add((id(g.source), id(v)))    # carries no evidence itself

    # --- structural edges --------------------------------------------
    for e in graph.edges():
        if id(e.target) in folded:
            continue
        kind = "constitutive" if isinstance(e, Constitutive) else "causal"
        drawn = (id(e.source), id(e.target)) not in inert
        scene.edges.append((e.source, e.target, kind, drawn))

    # --- styles may add polarity badges of their own ------------------
    for v in scene.nodes:
        st = styles.get(getattr(v, "id", None)) or {}
        if "polarity" in st:
            b = scene.badges.setdefault(id(v), {"label": "", "lr": None, "bits": None})
            b["polarity"] = st["polarity"]
            b["live"] = st["polarity"] is not None
            if "bits" in st:
                b["bits"] = st["bits"]
    return scene


# ---------------------------------------------------------------- layering

def _layers(scene, mode, hypothesis=None):
    parents, children = {}, {}
    for v in scene.nodes:
        parents[id(v)], children[id(v)] = [], []
    for u, v, _k, _d in scene.edges:
        parents[id(v)].append(u)
        children[id(u)].append(v)

    asap = {}
    for v in scene.nodes:                     # scene.nodes is topological
        asap[id(v)] = 1 + max((asap[id(p)] for p in parents[id(v)]), default=-1)
    top = max(asap.values(), default=0)
    if mode == "asap":
        return asap, top

    # A SINK KEEPS ITS OWN DEPTH. Defaulting every childless node to the bottom
    # rank is what sent "stud marks on the shin" four ranks below the contact
    # that caused it: it has no children, so nothing was pulling it back up. The
    # hypothesis is the one exception -- the claim is where the story ends, and
    # it reads badly anywhere but the floor.
    alap = {}
    for v in reversed(scene.nodes):
        floor = top if (hypothesis is not None and v is hypothesis) else asap[id(v)]
        alap[id(v)] = min((alap[id(c)] - 1 for c in children[id(v)]), default=floor)
    return alap, top


def _branches(graph, scene):
    """Which independent piece of the graph each node belongs to.

    A BRANCH is what you get by deleting the hypothesis and asking how many
    pieces are left -- Alex's definition, and the one the generator builds to.
    Branches share no edges with each other by construction, so when the layout
    interleaves them the picture asserts a connection the model does not have:
    a diamond from one branch with a node of another sitting inside it reads as
    one structure.

    Returned as a sort key per node. The hypothesis belongs to no branch and
    takes the mean of the ones it touches, so it sits among them rather than at
    one end.

    DERIVED FROM THE STRUCTURE, never from a cluster tag in metadata. It read
    the tag for a day, which broke the library's standing promise that it
    ascribes no meaning to that container -- and the undercutter nesting the
    tag was wanted for falls out of the components anyway: an undercutter is
    wired into the edge it gates, so it already sits in that branch's
    component and sorts inside its block without being told.
    """
    h = graph.hypothesis
    nodes = [v for v in scene.nodes if v is not h]
    nbr = {id(v): set() for v in nodes}
    for u, v, _k, _d in scene.edges:
        if u is h or v is h:
            continue
        if id(u) in nbr and id(v) in nbr:
            nbr[id(u)].add(id(v))
            nbr[id(v)].add(id(u))

    key, seen, nxt = {}, set(), 0
    for v in nodes:                        # topological order, so stable
        if id(v) in seen:
            continue
        stack, piece = [id(v)], []
        while stack:
            k = stack.pop()
            if k in seen:
                continue
            seen.add(k)
            piece.append(k)
            stack.extend(nbr[k] - seen)
        index, nxt = nxt, nxt + 1
        for k in piece:
            key[k] = float(index)
    if h is not None and id(h) in {id(x) for x in scene.nodes}:
        touching = [key[id(x)] for x in scene.nodes
                    if x is not h and id(x) in key
                    and any({id(a), id(b)} == {id(h), id(x)}
                            for a, b, _k, _d in scene.edges)]
        key[id(h)] = sum(touching) / len(touching) if touching else -1.0
    return key


def _order(scene, layer, top, branch=None):
    """Median sweeps plus adjacent swaps.  The graphs are small; take the best."""
    rows = {d: [] for d in range(top + 1)}
    for v in scene.nodes:
        rows[layer[id(v)]].append(v)

    # A DUMMY PER CROSSED LEVEL, and the chain is KEPT. It used to exist only
    # long enough to count crossings and was then thrown away, so a long edge was
    # drawn as one straight line across every rank in between -- which is how
    # edges ended up cutting through rows of nodes.
    #
    # Keeping it is what makes the levelling PROPER: every edge spans exactly one
    # level, which is the condition the level-planarity results are stated for.
    # Ordering the dummies is the discrete problem; once they have positions, the
    # edge is a polyline through them and placing it is continuous.
    dummies, succ, pred = [], {}, {}
    chains: "dict[tuple, list]" = {}
    def link(a, b):
        succ.setdefault(id(a), []).append(b)
        pred.setdefault(id(b), []).append(a)

    for u, v, _k, _d in scene.edges:
        du, dv = layer[id(u)], layer[id(v)]
        if dv - du <= 1:
            link(u, v)
            continue
        prev = u
        chain = []
        for d in range(du + 1, dv):
            node = ("dummy", id(u), id(v), d)
            dummies.append(node)
            rows[d].append(node)
            chain.append(node)
            link(prev, node)
            prev = node
        link(prev, v)
        chains[(id(u), id(v))] = chain

    def key(n):
        return id(n) if not isinstance(n, tuple) else id(n)

    # A dummy belongs to the branch of the edge it is standing in for. Edges do
    # not cross branches except through the hypothesis, so the two endpoints
    # agree except on H's own edges, where the other end decides.
    branch = dict(branch or {})
    for (uid, vid), chain in chains.items():
        side = [branch[i] for i in (uid, vid) if i in branch]
        for node in chain:
            branch[id(node)] = max(side) if side else 0.0

    def block(n):
        """The sort key that may not decrease left to right along a level."""
        return branch.get(key(n), 0.0)

    def crossings(rows):
        total = 0
        for d in range(top):
            pos = {key(n): i for i, n in enumerate(rows[d + 1])}
            es = []
            for i, n in enumerate(rows[d]):
                for m in succ.get(key(n), []):
                    if key(m) in pos:
                        es.append((i, pos[key(m)]))
            for a in range(len(es)):
                for b in range(a + 1, len(es)):
                    if (es[a][0] - es[b][0]) * (es[a][1] - es[b][1]) < 0:
                        total += 1
        return total

    # Put every level into branch order BEFORE measuring anything. The sweeps
    # only replace the arrangement when they beat the crossing count, so the
    # initial one survives whenever they cannot -- and insertion order has no
    # reason to respect the blocks. Ordering first makes the constraint hold on
    # the baseline, and every candidate after it is block-ordered by
    # construction.
    for d in rows:
        rows[d].sort(key=block)
    best = {d: list(rows[d]) for d in rows}
    best_c = crossings(best)
    for sweep in range(12):
        down = sweep % 2 == 0
        order = range(1, top + 1) if down else range(top - 1, -1, -1)
        for d in order:
            ref = {key(n): i for i, n in enumerate(rows[d - 1 if down else d + 1])}
            nbr = pred if down else succ
            def med(n):
                xs = sorted(ref[key(m)] for m in nbr.get(key(n), []) if key(m) in ref)
                return xs[len(xs) // 2] if xs else -1
            rows[d] = sorted(rows[d], key=lambda n: (block(n), med(n)))
        c = crossings(rows)
        if c < best_c:
            best_c, best = c, {d: list(rows[d]) for d in rows}

    rows = best
    improved = True
    while improved:                        # greedy adjacent transpositions
        improved = False
        for d in range(top + 1):
            for i in range(len(rows[d]) - 1):
                # only ever swap within one branch's block: the blocks' own
                # left-to-right order is the constraint, not something to optimise
                if block(rows[d][i]) != block(rows[d][i + 1]):
                    continue
                rows[d][i], rows[d][i + 1] = rows[d][i + 1], rows[d][i]
                c = crossings(rows)
                if c < best_c:
                    best_c, improved = c, True
                else:
                    rows[d][i], rows[d][i + 1] = rows[d][i + 1], rows[d][i]
    return rows, succ, pred, chains


# ---------------------------------------------------------------- geometry

def _caption(v, scene, style):
    lines = wrap_to_width(v.name, style.fontsize, style.wrap)
    if style.show_prob != "none" and scene.belief is not None:
        probs = scene.belief[v].probabilities
        if style.show_prob == "bar":
            pass                            # the bar gets its own block of height
        elif v.is_binary:
            lines.append(f"P = {probs[1]:.2f}")
        else:
            w = max(len(str(s)) for s in v.states)
            lines += [f"{str(s):<{w}}  {p:.2f}" for s, p in zip(v.states, probs)]
    return lines


def _sizes(scene, style):
    lineh = style.fontsize * LINEH_FACTOR / 72.0
    box = {}
    for v in scene.nodes:
        lines = _caption(v, scene, style)
        w = max(text_width(ln, style.fontsize) for ln in lines) + 2 * PADX
        h = len(lines) * lineh + 2 * PADY
        if style.show_prob == "bar" and scene.belief is not None:
            names = sum(text_width(str(s), style.fontsize - 2.4) + 0.16 for s in v.states)
            w = max(w, names + 2 * PADX)
            h += _bar_block(style)
        box[id(v)] = (max(w, 0.85), h, lines)
    return box


def _pava(desired, weights, mins):
    """Isotonic projection: the nearest positions that still clear each other."""
    n = len(desired)
    if n == 0:
        return []
    cum = [0.0] * n
    for i in range(1, n):
        cum[i] = cum[i - 1] + mins[i - 1]
    t = [desired[i] - cum[i] for i in range(n)]
    vals, wts, cnt = [], [], []
    for i in range(n):
        vals.append(t[i])
        wts.append(weights[i])
        cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, c2 = vals.pop(), wts.pop(), cnt.pop()
            v1, w1, c1 = vals.pop(), wts.pop(), cnt.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2))
            wts.append(w1 + w2)
            cnt.append(c1 + c2)
    out, i = [0.0] * n, 0
    for v, c in zip(vals, cnt):
        for _ in range(c):
            out[i] = v + cum[i]
            i += 1
    return out


def layout(graph, observations=None, styles=None, style=None):
    style = style or Style()
    scene = build_scene(graph, observations, styles)
    layer, top = _layers(scene, style.layering, graph.hypothesis)
    rows, succ, pred, chains = _order(scene, layer, top,
                                      _branches(graph, scene))
    box = _sizes(scene, style)

    across = (lambda wh: wh[0]) if style.flow == "down" else (lambda wh: wh[1])

    def width(n):
        # A dummy is not zero-width. At zero it was free to sit anywhere in its
        # rank, including INSIDE a node box -- and since a dummy sits on the
        # rank's centre line, that is exactly where the node is. Giving it a
        # width makes the separation constraint hold it in the channel BETWEEN
        # nodes, which is the point of putting it in the rank at all.
        return across(box[id(n)][:2]) if not isinstance(n, tuple) else DUMMY_WIDTH

    x = {}
    for d in range(top + 1):
        pos = 0.0
        for n in rows[d]:
            pos += width(n) / 2
            x[id(n)] = pos
            pos += width(n) / 2 + style.gap

    for sweep in range(8):
        down = sweep % 2 == 0
        order = range(1, top + 1) if down else range(top - 1, -1, -1)
        for d in order:
            nbr = pred if down else succ
            row = rows[d]
            des, wts = [], []
            for n in row:
                k = id(n)
                ns = [x[id(m)] for m in nbr.get(k, []) if id(m) in x]
                des.append(sum(ns) / len(ns) if ns else x[k])
                wts.append(1.0 if not isinstance(n, tuple) else 2.0)
            mins = [width(row[i]) / 2 + width(row[i + 1]) / 2 + style.gap
                    for i in range(len(row) - 1)]
            for n, p in zip(row, _pava(des, wts, mins)):
                x[id(n)] = p

    span = max((x[id(n)] + width(n) / 2) for d in rows for n in rows[d])
    low = min((x[id(n)] - width(n) / 2) for d in rows for n in rows[d])
    for k in x:
        x[k] -= (low + span) / 2

    # depth coordinate: each rank sized by the tallest box in it
    # A switch needs a long edge to be drawn on. Give the room to the ranks it
    # actually spans -- widening every rank stretched the whole picture to suit
    # one edge.
    roomy = set()
    if style.gate_glyph == "switch":
        for _s, mod, tgt, _b, _g in scene.gates:
            # ONLY THE RANK THE SWITCH IS DRAWN IN. This used to widen every rank
            # the gated edge SPANS, which on dive-16 meant one edge crossing three
            # ranks bought all three the allowance -- 2.85 of the 6.45 inches of
            # clear air in that graph, for a switch that occupies one of them. The
            # switch is drawn on the leg entering the child, so that is the only
            # gap that needs the room; the others just have an edge passing
            # through.
            roomy.add(layer[id(tgt)] - 1)
    deep, run = {}, 0.0
    along = (lambda wh: wh[1]) if style.flow == "down" else (lambda wh: wh[0])
    for d in range(top + 1):
        tall = max([along(box[id(n)][:2]) for n in rows[d]
                    if not isinstance(n, tuple)] or [0.4])
        run += tall / 2
        deep[d] = run
        run += tall / 2 + style.rank_gap + (0.95 if d in roomy else 0.0)

    pos = {}
    for d in range(top + 1):
        for n in rows[d]:
            if style.flow == "down":
                pos[id(n)] = (x[id(n)], -deep[d])
            else:
                pos[id(n)] = (deep[d], -x[id(n)])
    bends = {k: [pos[id(n)] for n in chain] for k, chain in chains.items()}
    return scene, box, pos, rows, top, bends


# ---------------------------------------------------------------- drawing

def _clip(p, q, half):
    """Where the segment p->q leaves the box centred at p with half-extents."""
    dx, dy = q[0] - p[0], q[1] - p[1]
    if dx == 0 and dy == 0:
        return p
    ts = []
    if dx:
        ts.append(half[0] / abs(dx))
    if dy:
        ts.append(half[1] / abs(dy))
    t = min(ts)
    return (p[0] + dx * t, p[1] + dy * t)


#: shape -> (strand offsets, dotted). One table so the drawing and the legend
#: cannot disagree about what a mode looks like, which they did once.
_STRANDS = {"double": ((-1, 1), False),
            "triple": ((-1, 0, 1), False),
            "dotted": ((0,), True),
            "double-dotted": ((-1, 1), True)}


def _constit_colour(style):
    """The hue for a constitutive edge, kept separate from its shape."""
    return {"neutral": CONSTIT, "green": CONSTIT_GREEN}.get(
        style.constitutive_colour, style.constitutive_colour)


def _offset(path, d):
    """Shift a polyline sideways by `d` inches, along its own normal.

    A constitutive edge is drawn as two or three of these, which is why the
    normal is taken per point rather than once for the whole path: the strands
    have to stay parallel through a curve, not just at the ends.
    """
    out = []
    for i, p in enumerate(path):
        j, k = (i, i + 1) if i < len(path) - 1 else (i - 1, i)
        dx, dy = path[k][0] - path[j][0], path[k][1] - path[j][1]
        n = math.hypot(dx, dy) or 1.0
        out.append((p[0] - dy / n * d, p[1] + dx / n * d))
    return out


def _curved(path, flow, strength, ends=None, steps=14):
    """An S through the waypoints, with a boundary condition at each end.

    One cubic Bezier per span, written from the TANGENTS rather than from fixed
    control offsets, so the direction of travel at every point is something we
    choose:

      at a node        radial -- along the line joining the node's centre to the
                       point the edge touches its border
      at a waypoint    along the flow, since a dummy has no box and no centre

    The radial condition is what makes an arrow arrive pointing AT the node
    instead of parallel to its edge. Pulling both controls along the flow axis
    put every arrowhead vertical, which is right in the middle of a box and
    wrong at a corner: an edge reaching the top-left corner curved away and came
    in sideways. Since the touch point is itself the exit of the ray from the
    centre, "radial" and "aimed at the centre" are the same vector, and it costs
    one subtraction rather than a box normal.

    `strength` is the family: 0 is the straight line, 1 as hard an S as the span
    holds. Flattened on return -- annotation placement and the crossing tests
    work on segments, and a curve that is secretly a polyline keeps them exact.
    """
    axis = (0.0, -1.0) if flow == "down" else (1.0, 0.0)
    # A WAYPOINT LOOKS WHERE THE PATH IS GOING, not along the flow. Pinning every
    # interior tangent to the axis made each span an independent little S that
    # left vertically and arrived vertically, and a run of those reads as
    # straight segments with kinks rather than as one edge -- which is what a
    # seven-rank edge in the zoo looked like. The Catmull-Rom tangent, the
    # direction from the previous waypoint to the next, joins them into one
    # curve. Its flow component is positive by construction, since consecutive
    # waypoints are on consecutive ranks, so monotonicity is untouched.
    tang = [axis] * len(path)
    for i in range(1, len(path) - 1):
        tang[i] = _unit(path[i + 1][0] - path[i - 1][0],
                        path[i + 1][1] - path[i - 1][1])
    if ends:
        tang[0], tang[-1] = ends
    out = [path[0]]
    for i, (p, q) in enumerate(zip(path, path[1:])):
        span = math.hypot(q[0] - p[0], q[1] - p[1])
        t0, t1 = tang[i], tang[i + 1]
        # NEVER DOUBLE BACK. Along the flow the cubic's derivative is
        #     y'(t)/3 = (1-t)^2 (P1-P0) + 2(1-t)t (P2-P1) + t^2 (P3-P2)
        # and with both tangents pointing downstream the outer terms are already
        # negative, so the whole thing keeps its sign as long as the middle one
        # does: k*(t0.flow + t1.flow) <= drop. Past that the curve turns back on
        # itself, which is what put edges on top of nodes they had no business
        # near. The bound is exact, not a fudge: at equality the derivative
        # touches zero and never crosses.
        if flow == "down":
            drop, f0, f1 = abs(q[1] - p[1]), max(0.0, -t0[1]), max(0.0, -t1[1])
        else:
            drop, f0, f1 = abs(q[0] - p[0]), max(0.0, t0[0]), max(0.0, t1[0])
        k = min(span * strength, drop / max(f0 + f1, 1e-9))
        c1 = (p[0] + t0[0] * k, p[1] + t0[1] * k)
        c2 = (q[0] - t1[0] * k, q[1] - t1[1] * k)
        for j in range(1, steps + 1):
            s = j / steps
            m = 1 - s
            out.append((m * m * m * p[0] + 3 * m * m * s * c1[0]
                        + 3 * m * s * s * c2[0] + s * s * s * q[0],
                        m * m * m * p[1] + 3 * m * m * s * c1[1]
                        + 3 * m * s * s * c2[1] + s * s * s * q[1]))
    return out


def _face_point(centre, half, toward, flow, inset=0.10):
    """Where an edge meets a box, on the face it is ARRIVING THROUGH.

    The corner problem was never the tangent. It was that the touch point came
    from the line of sight -- which for a shallow edge lands on the SIDE of the
    box -- while the direction of travel was vertical. A vertical arrival at a
    side is a graze by construction; the two were describing different edges.

    Pinning the touch point to the leading face instead makes them agree: the
    edge arrives perpendicular to the face it actually crosses. And it restores
    the curve, because a radial condition at both ends of a straight edge makes
    the tangents collinear and the cubic collapses back to the straight line it
    was meant to replace.
    """
    if flow == "down":
        face = centre[1] - half[1] if toward[1] < centre[1] else centre[1] + half[1]
        dy = toward[1] - centre[1]
        x = centre[0] + (toward[0] - centre[0]) * ((face - centre[1]) / dy) if dy else centre[0]
        lo, hi = centre[0] - half[0] + inset, centre[0] + half[0] - inset
        return (min(max(x, lo), hi), face)
    face = centre[0] + half[0] if toward[0] > centre[0] else centre[0] - half[0]
    dx = toward[0] - centre[0]
    y = centre[1] + (toward[1] - centre[1]) * ((face - centre[0]) / dx) if dx else centre[1]
    lo, hi = centre[1] - half[1] + inset, centre[1] + half[1] - inset
    return (face, min(max(y, lo), hi))


def _shallowness(pu, pv, flow, power):
    """How far across the flow this edge runs: 0 straight down, 1 straight across.

    The ACROSS-FLOW FRACTION of the chord, raised to `power`. No knee, because a
    threshold means every edge either side of it is treated identically and the
    treatment switches on abruptly -- a 44-degree edge and a 46-degree one got
    visibly different drawings for no reason in the graph. This is smooth
    everywhere and still near zero for an edge that mostly runs with the flow:
    at power 2 a 30-degree edge gets a quarter of the pull, not none and not
    half.
    """
    dx, dy = pv[0] - pu[0], pv[1] - pu[1]
    n = math.hypot(dx, dy)
    if not n:
        return 0.0
    across = abs(dx) / n if flow == "down" else abs(dy) / n
    return across ** power


def _lerp(p, q, s):
    return (p[0] + (q[0] - p[0]) * s, p[1] + (q[1] - p[1]) * s)


def _unit(dx, dy):
    n = math.hypot(dx, dy) or 1.0
    return (dx / n, dy / n)


def _longest(path):
    """Index of the longest leg of a polyline.  Annotations ride that one."""
    best, best_len = 0, -1.0
    for i in range(len(path) - 1):
        d = math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
        if d > best_len:
            best, best_len = i, d
    return best


def _draw_path(ax, path, colour, lw, alpha, arrow=True, dashed=False, zorder=1.5):
    """Draw a polyline, with the arrowhead on the final leg only.

    Bends come from the dummy nodes, so an edge crossing three levels is three
    legs that each stay inside their own rank gap instead of one line cutting
    across the rows between.
    """
    _C, FancyArrowPatch, _B, _P, _R = _patches()
    style_ = (0, (3.0, 2.2)) if dashed else "solid"
    if len(path) > 2:
        ax.plot([p[0] for p in path[:-1]], [p[1] for p in path[:-1]],
                color=colour, linewidth=lw, alpha=alpha, zorder=zorder,
                linestyle=style_, solid_capstyle="round")
    a, b = path[-2], path[-1]
    if arrow:
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11,
                                     color=colour, linewidth=lw, alpha=alpha,
                                     linestyle=style_, shrinkA=0, shrinkB=0,
                                     zorder=zorder))
    else:
        ax.plot([a[0], b[0]], [a[1], b[1]], color=colour, linewidth=lw,
                alpha=alpha, zorder=zorder, linestyle=style_,
                solid_capstyle="round")


def _arrowhead(ax, tip, direction, size, color, alpha=1.0, zorder=1.55):
    """A filled triangle at `tip`, pointing along `direction`, and NOTHING else.

    matplotlib's arrow patches draw a shaft as well as a point. Where the line
    into the tip is already being drawn by something else, that shaft lands on
    top of it, which is how a pair of fine parallel strands ended up with a
    single thick line running into their arrowhead.
    """
    Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle = _patches()
    ux, uy = direction
    n = math.hypot(ux, uy) or 1.0
    ux, uy = ux / n, uy / n
    px, py = -uy, ux
    ax.add_patch(Polygon(
        [tip,
         (tip[0] - ux * size + px * size * 0.42, tip[1] - uy * size + py * size * 0.42),
         (tip[0] - ux * size - px * size * 0.42, tip[1] - uy * size - py * size * 0.42)],
        closed=True, facecolor=color, edgecolor="none", alpha=alpha, zorder=zorder))


def _diamond(ax, tip, direction, size, color, filled=False):
    Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle = _patches()
    ux, uy = direction
    n = math.hypot(ux, uy) or 1.0
    ux, uy = ux / n, uy / n
    px, py = -uy, ux
    pts = [tip,
           (tip[0] - ux * size + px * size * 0.80, tip[1] - uy * size + py * size * 0.80),
           (tip[0] - ux * size * 2, tip[1] - uy * size * 2),
           (tip[0] - ux * size - px * size * 0.80, tip[1] - uy * size - py * size * 0.80)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color if filled else "white",
                         edgecolor=color, linewidth=1.1, zorder=2.5))


# ---- keeping labels off everything else -------------------------------
#
# Hand-picked offsets do not survive contact with a second graph: the one that
# clears the node on rain.json lands under a node on speeding-camera. Every
# free-floating label therefore proposes a set of positions and takes the one
# that collides least, scored against the boxes, the drawn lines, and the
# labels already placed.

def _overlap(r, s) -> float:
    w = min(r[2], s[2]) - max(r[0], s[0])
    h = min(r[3], s[3]) - max(r[1], s[1])
    return w * h if w > 0 and h > 0 else 0.0


def _crosses(r, p, q) -> bool:
    """Does segment p->q enter rect r?  Liang-Barsky, clipped to the rect."""
    t0, t1 = 0.0, 1.0
    dx, dy = q[0] - p[0], q[1] - p[1]
    for num, den in ((r[0] - p[0], dx), (p[0] - r[2], -dx),
                     (r[1] - p[1], dy), (p[1] - r[3], -dy)):
        if den == 0:
            if num > 0:
                return False
            continue
        t = num / den
        if den > 0:
            if t > t1:
                return False
            t0 = max(t0, t)
        else:
            if t < t0:
                return False
            t1 = min(t1, t)
    return t0 <= t1


def _best_spot(cands, w, h, rects, segs):
    """Pick the least-colliding of the proposed centres."""
    best, best_cost = cands[0][:2], None
    for cx, cy, bias in cands:
        r = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        cost = bias
        for other in rects:
            cost += 220.0 * _overlap(r, other)
        for p, q in segs:
            if _crosses(r, p, q):
                cost += 0.55
        if best_cost is None or cost < best_cost:
            best, best_cost = (cx, cy), cost
    return best


def _along(a, b, fractions, dists, bias0=0.0):
    """Candidate label centres beside the segment a->b."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / n, dx / n
    out = []
    for i, f in enumerate(fractions):
        px, py = a[0] + dx * f, a[1] + dy * f
        for j, d in enumerate(dists):
            for s in (1, -1):
                out.append((px + nx * d * s, py + ny * d * s,
                            bias0 + 0.09 * i + 0.11 * j))
    return out


#: Every switch the last render drew, recorded as drawn. A check that recomputes
#: the intended geometry is testing its own arithmetic, not the picture: both of
#: the previous two fixes here were silently no-ops, and a re-derivation passed
#: them anyway.
DRAWN_SWITCHES: list = []

#: What render actually PUT DOWN for the two node markers, as
#: (kind, node, left, centre_y, width, height) in inches. Recorded rather than
#: recomputed: a geometry check that re-derives the intended formula agrees
#: with itself even when the drawing disagrees with both, which is how two
#: silent no-op "fixes" once passed their own tests.
DRAWN_MARKS: list = []

#: Where each node ENDED UP, as (name, x, y, width, height) in inches. The
#: layout's own quality can only be measured from the finished drawing -- how
#: far apart two co-parents came to sit, how long an edge turned out to be --
#: and until this existed that meant reaching into private functions and
#: replaying half of render() to find out.
DRAWN_NODES: list = []

DUMMY_WIDTH = 0.10        # a bend point reserves this much of its rank

ANNOT_OFF = 0.055          # every annotation sits this far off its own line


def _annotate(ax, text, a, b, style, colour, alpha, rects, segs, *,
              frac=0.55, side=None):
    """Put `text` beside the segment a->b, always the same distance off it.

    The previous version let a solver choose freely among two dozen offsets, and
    the result read as loose text near a picture rather than a label ON a line:
    no two annotations shared a distance, a side or a size. The distance and the
    size are fixed here; only the position ALONG the line moves, and only to get
    out of something's way.
    """
    size = style.fontsize - 2.6
    w = text_width(text, size) + 0.10
    h = size * LINEH_FACTOR / 72.0 + 0.06
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / n, dx / n
    sides = (side,) if side else (1, -1)
    cands = []
    for si, s in enumerate(sides):
        for fi, f in enumerate((frac, frac - 0.13, frac + 0.13, frac - 0.24, frac + 0.24)):
            px, py = a[0] + dx * f, a[1] + dy * f
            cands.append((px + nx * ANNOT_OFF * s + nx * w / 2 * s,
                          py + ny * ANNOT_OFF * s + ny * w / 2 * s,
                          0.14 * fi + 0.9 * si))
    cx, cy = _best_spot(cands, w, h, rects, segs)
    ax.text(cx, cy, text, fontsize=size, color=colour, alpha=alpha,
            ha="center", va="center", zorder=5.0)
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


# ---- the probability bar ----------------------------------------------

#: The family almost every node has, which therefore goes UNMARKED. A bubble on
#: every node is clutter that says nothing, and the coloured edges running into
#: an additive node already imply it. Only a node that combines its parents some
#: OTHER way is genuinely ambiguous, so only that one is marked.
FAMILY_ASSUMED = "+"


def _family(cpd):
    """How this node combines its parents, as a glyph.

    Three answers Alex wants apart -- conjunctive, disjunctive, independent --
    plus the counted forms, which are neither and say so with their own
    threshold. Definitional-ness is a SEPARATE axis and keeps the face tint: a
    definition is a logical And or Or, and an ordinary node is noisy or
    independent, so a node can be both definitional and conjunctive.
    """
    op = getattr(cpd, "operator", None)
    if op == "and":
        return "\u2227"
    if op == "or":
        return "\u2228"
    if op in ("at_least", "exactly", "at_most"):
        sign = {"at_least": "\u2265", "exactly": "=", "at_most": "\u2264"}[op]
        return f"{sign}{getattr(cpd, 'k', '')}"
    name, mod = type(cpd).__name__, type(cpd).__module__
    if mod.endswith("noisy"):
        return "\u2227" if name == "And" else "\u2228" if name == "Or" else None
    if name == "IndependentEvidence":
        return FAMILY_ASSUMED   # additive in log-odds, which is independent
    return None


def _weight_colour(bits, scale, name=RAMP, floor=RAMP_FLOOR):
    """Where this edge's weight sits on the ramp: red attacks, green supports.

    The quantity is signed with a meaningful zero -- a conditional log-odds ratio
    in bits -- so the ramp runs over the SIGN with the neutral colour in the
    middle. A ramp over |weight| would throw away the one thing colour is best
    placed to show.

    `floor` exists because RdYlGn's middle is #feffbe, luminance 0.97, which is
    white for drawing purposes: a near-zero edge would simply disappear, and the
    generator's default weights start at 0.5 bits, so that is not a corner case.
    Anything lighter is darkened toward its own hue until it reaches the floor,
    which keeps the ramp's order and hue and only removes the invisibility. Set
    `ramp_floor=1.0` for the colormap untouched.
    """
    import matplotlib as mpl
    import matplotlib.colors as mc
    s = max(-1.0, min(1.0, (bits or 0.0) / max(scale, 1e-9)))
    r, g, b = mpl.colormaps[name]((s + 1.0) / 2.0)[:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    if floor < 1.0 and lum > floor:
        k = floor / max(lum, 1e-9)
        r, g, b = r * k, g * k, b * k
    return mc.to_hex((r, g, b))


def _slice_colors(states, style, probs=None):
    """Grey for a binary node, tab10 beyond it.

    Binary is the two-state case of one mechanism, not a different drawing. The
    only reason it stays grey is that two greys read as one filled quantity,
    which is what a probability is, where two hues read as two categories.
    """
    import matplotlib as mpl
    if len(states) == 2 and style.bar_colors == "ramp" and probs:
        # The bar speaks the SAME language as the edges: hue is direction and
        # saturation is strength, read off one ramp. "valence" gives every node
        # a flat saturated block whatever it believes, so a node at 0.80 FALSE
        # paints a big red bar that reads like strong negative evidence -- it
        # borrows the edges' colour for a different quantity. Here the belief
        # drives the colour, so an undecided node comes out grey and only a
        # confident one takes on hue.
        p = min(max(probs[1], 1e-6), 1 - 1e-6)
        bits = math.log2(p / (1 - p))
        return [BAR_TRACK, _weight_colour(bits, style.weight_scale,
                                          style.ramp, style.ramp_floor)]
    if len(states) == 2 and style.bar_colors == "valence":
        # the ramp's own ends, so a bar and an edge agree about what green means
        return [_weight_colour(-style.weight_scale, style.weight_scale,
                               style.ramp, style.ramp_floor),
                _weight_colour(style.weight_scale, style.weight_scale,
                               style.ramp, style.ramp_floor)]
    if len(states) == 2 and style.bar_colors == "grey":
        return [BAR_TRACK, BAR_FILL]
    tab = mpl.colormaps["tab10"].colors
    return [tab[i % 10] for i in range(len(states))]


def _ink_on(color):
    """Black or white, whichever survives on that fill."""
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(color)
    return "#17202a" if (0.299 * r + 0.587 * g + 0.114 * b) > 0.62 else "#ffffff"


def _readable(color):
    """The same hue, darkened until it can be read as text on white.

    The state name takes its own slice's colour, so the row under the bar is a
    key rather than a caption. A pale slice would be an illegible name, so the
    colour is walked toward black until it carries.
    """
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(color)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    if lum > 0.45:
        k = 0.45 / max(lum, 1e-6)
        r, g, b = r * k, g * k, b * k
    return mc.to_hex((r, g, b))


def _bar_block(style) -> float:
    """Vertical room a bar and its key need, in inches."""
    key = (style.fontsize - 2.4) * LINEH_FACTOR / 72.0
    bar = style.fontsize * LINEH_FACTOR / 72.0 * 0.86
    return key + bar + 0.05


def _bar(ax, x, y, w, h, probs, states, style, al=1.0):
    """One stacked bar: a slice per state, its share on it, its name under it.

    This is the multi-state answer as well as the binary one. A three-state node
    used to print three rows of `state  0.42`, which is a table rather than a
    picture, and it grew a row for every state the variable gained.
    """
    Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle = _patches()
    nsize = style.fontsize - 2.4
    nlineh = nsize * LINEH_FACTOR / 72.0
    bh = style.fontsize * LINEH_FACTOR / 72.0 * 0.86
    bw = w - 2 * PADX
    bx = x - bw / 2
    base = y - h / 2 + PADY * 0.45             # sits low in the node, as asked
    by = base + nlineh
    colors = _slice_colors(states, style, probs)

    ax.add_patch(Rectangle((bx, by), bw, bh, facecolor=BAR_TRACK, edgecolor="none",
                           alpha=al, zorder=4.1))
    run = 0.0
    cuts = []
    for p in probs:
        cuts.append((run, run + p))
        run += p

    def _fits(text, lo, hi):
        return text_width(text, nsize) + 0.07 < bw * (hi - lo)

    # WHEN ONLY ONE NUMBER FITS, IT SAYS WHICH STATE IT IS. A slice too narrow
    # for its own number leaves a lone figure floating in the middle of a wide
    # bar, and the reader has to work out which slice it belongs to -- the key
    # underneath names both ends, so the number is the ambiguous part. Naming
    # the state only here keeps the compact form everywhere it is already
    # unambiguous, which is most nodes; anchoring every number to one state
    # would pay the width on all of them to fix a few.
    shown = [i for i, (lo, hi) in enumerate(cuts) if _fits(f"{probs[i]:.2f}", lo, hi)]
    solo = shown[0] if len(shown) == 1 else None

    for i, ((lo, hi), p, col) in enumerate(zip(cuts, probs, colors)):
        ax.add_patch(Rectangle((bx + bw * lo, by), bw * (hi - lo), bh, facecolor=col,
                               edgecolor="none", alpha=al, zorder=4.2))
        if i not in shown:
            continue
        label = f"{p:.2f}"
        if i == solo and _fits(f"{label} {states[i]}", lo, hi):
            label = f"{label} {states[i]}"
        ax.text(bx + bw * (lo + hi) / 2, by + bh / 2, label, fontsize=nsize,
                color=_ink_on(col), ha="center", va="center", alpha=al, zorder=4.4)

    # The key under the bar: ends anchored to the bar's ends, the rest under
    # their own slice -- then pushed apart, because a 9% slice puts its name on
    # top of its neighbour's.
    widths = [text_width(str(s), nsize) for s in states]
    want = []
    for i, (lo, hi) in enumerate(cuts):
        if i == 0:
            want.append(bx + widths[0] / 2)
        elif i == len(cuts) - 1:
            want.append(bx + bw - widths[-1] / 2)
        else:
            want.append(bx + bw * (lo + hi) / 2)
    mins = [widths[i] / 2 + widths[i + 1] / 2 + 0.10 for i in range(len(widths) - 1)]
    places = _pava(want, [1.0] * len(want), mins)
    shift = max(0.0, (bx + widths[0] / 2) - places[0])
    shift -= max(0.0, places[-1] - (bx + bw - widths[-1] / 2))
    for px, st, col in zip(places, states, colors):
        ax.text(px + shift, base + nlineh / 2, str(st), fontsize=nsize,
                color=_readable(col), ha="center", va="center", alpha=al, zorder=4.4)


# ---- the evidence badge ------------------------------------------------

def _badge_text(b, style):
    """What the chip says.  The sign is the whole content.

    An instrument that fires does one thing: it moves the belief, one way, by
    some number of bits. Which OUTCOME it reported is not that -- reporting
    `False` can raise the posterior -- so the chevron follows the sign of the
    weight and never the name of the outcome.
    """
    bits = b.get("bits")
    pol = b.get("polarity")
    if pol is None:
        if style.idle_badge == "off":
            return None, None
        glyph, colour = "○", GHOST
        if style.idle_badge == "ring" or b.get("up") is None:
            return glyph, colour
        # before it fires there is no single number: show both outcomes, in the
        # same false-then-true order the bar underneath uses.
        return f"{glyph} {b['down']:+.1f}/{b['up']:+.1f} {style.bits_word}", colour
    up = pol == "true"
    glyph = "▲" if up else "▼"
    colour = TRUE_C if up else FALSE_C
    name = ""
    if style.badge_outcome and b.get("outcome") is not None:
        name = f"{b['outcome']} "
    if bits is None:
        return (name + glyph).strip(), colour
    return f"{name}{glyph} {abs(bits):.1f} {style.bits_word}", colour


def _badge_box(b, style):
    text, _ = _badge_text(b, style)
    if text is None:
        return 0.0, 0.0
    if style.badge == "dial":
        return 0.30, 0.30
    f = style.fontsize - 1.6
    return text_width(text, f) + 0.26, f * LINEH_FACTOR / 72.0 + 0.20


def _badge(ax, bx, by, b, style, alpha=1.0):
    """Evidence this way, this strongly.  Never a truth value."""
    Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle = _patches()
    text, colour = _badge_text(b, style)
    if text is None:
        return
    f = style.fontsize - 1.6
    if style.badge == "dial":
        r = 0.115
        ax.add_patch(Circle((bx - r, by), r, facecolor="white", edgecolor=colour,
                            linewidth=1.1, zorder=6, alpha=alpha))
        # saturates where the RAMP saturates. It was a hard-coded 8 while the
        # ramp and the legend used weight_scale, so a dial and the edge colour
        # beside it described the same quantity on two different scales.
        frac = min(1.0, abs(b.get("bits") or 0.0) / max(style.weight_scale, 1e-9))
        th = [math.pi / 2 - 2 * math.pi * frac * k / 24 for k in range(25)]
        ax.plot([bx - r + r * 0.62 * math.cos(a) for a in th],
                [by + r * 0.62 * math.sin(a) for a in th],
                color=colour, linewidth=2.4, zorder=6.1, alpha=alpha,
                solid_capstyle="round")
        ax.text(bx - r, by, text[0], ha="center", va="center",
                fontsize=f - 2, color=colour, zorder=6.2, alpha=alpha)
        return
    style_box = ("rarrow,pad=0.26" if style.badge == "arrowtag"
                 else "round,pad=0.30")
    # the fill is OPAQUE even on a faded node: a translucent chip let the
    # node's dashed outline run straight through the number.
    ax.text(bx, by, text, ha="right", va="center", fontsize=f,
            color=("white" if style.badge == "arrowtag" else colour), alpha=alpha,
            zorder=6,
            bbox=dict(boxstyle=style_box,
                      facecolor=(colour if style.badge == "arrowtag" else "white"),
                      edgecolor=colour, linewidth=1.0, alpha=1.0))


# ---------------------------------------------------------------- render

#: the public spelling of each knob -> the field it sets.  The outward names
#: say what the reader sees; the inner ones say how it is drawn.
_ARGUMENTS = {
    "flow": "flow",
    "routing": "routing",              # "direct" | "curve"
    "curve": "curve",                  # 0 is a straight line, 1 is a hard S
    "attach": "attach",                # "auto" | "face" | "ray"
    "bias": "bias",                    # exponent on the across-flow fraction
    "probabilities": "show_prob",      # "bar" | "number" | "none"
    "instruments": "idle_badge",       # "ring" | "weights" | "off"
    "gate": "gate_glyph",              # "switch" | "valve" | "tee" | "tap"
    "annotations": "annotations",      # label every edge that HAS a weight
    "hypothesis": "hypothesis",        # "thick" | "blue" | "none"
    "legend": "legend",
    # The typography knobs keep their own names on purpose. Everywhere else the
    # outward word says what the reader sees and the inner one says how it is
    # drawn, but these four have no such split -- and a caller composing panels
    # at several scales needs exactly these and nothing else. Leaving them out
    # forced that caller down to the dataclass and into writing half a call in
    # each vocabulary.
    "fontsize": "fontsize",
    "wrap": "wrap",                    # target label width, inches
    "gap": "gap",                      # least space between boxes in a rank
    "rank_gap": "rank_gap",            # least space between ranks
    "family": "family",                # show the node-family glyph
    "weights_as_colour": "weight_colour",
    "weight_scale": "weight_scale",     # bits at which the ramp saturates
    "ramp": "ramp",                     # any matplotlib colormap name
    "ramp_floor": "ramp_floor",         # 1.0 for the colormap untouched
    "colours": "bar_colors",
    "outcomes": "badge_outcome",
    "constitutive": "constitutive",     # shape: see Style.constitutive
    "constitutive_colour": "constitutive_colour",   # "neutral" | "green" | any
}
_VALUES = {("idle_badge", "weights"): "number"}


def _style_from(style, kwargs):
    """Turn keyword arguments into a Style, so callers never see the dataclass.

    EVERY `Style` FIELD IS REACHABLE UNDER ITS OWN NAME. Only the names in
    `_ARGUMENTS` used to be, which left eleven of the thirty-five settable in a
    dataclass the docs tell you not to touch and in no other way, and six more
    answering to a keyword spelled differently from the field. Whatever you can
    read off `Style`, you can pass. `_ARGUMENTS` is now a set of extra friendly
    spellings on top of that rather than the only way in, so the failure where
    a field and its keyword drift apart cannot recur: the field name always
    works.
    """
    import dataclasses
    fields = dataclasses.asdict(style or Style())
    for name, value in kwargs.items():
        field = _ARGUMENTS.get(name, name if name in fields else None)
        if field is None:
            near = difflib.get_close_matches(
                name, list(fields) + list(_ARGUMENTS), n=1)
            hint = f"; did you mean {near[0]!r}?" if near else ""
            raise TypeError(
                f"render() got an unexpected keyword argument {name!r}{hint}")
        fields[field] = _VALUES.get((field, value), value)
    return Style(**fields)


def render(graph, observations=None, *, styles=None, style=None, ax=None,
           title=None, dpi=None, **kwargs):
    """Draw the graph.  Returns the matplotlib axes.

    `styles` is a plain dict of node id -> a small presentation record, built by
    whoever is drawing::

        graph.render(styles={"v0": {"presence": "hidden"},
                             "v1": {"presence": "revealed",
                                    "polarity": "true", "bits": 4.2}})

    `presence` is "revealed" (the default) or "hidden"; `polarity` is which way
    belief moved -- "true", "false" or None -- and a node carrying real virtual
    evidence fills its own in, from the SIGN of the weight rather than from the
    name of the outcome, because an instrument can be anti-correlated.

    The dict is the whole seam. This module reads no node metadata: the format
    calls that container opaque, and a renderer agreeing key names with one
    caller's harness is exactly the project-specific knowledge the library is
    meant not to have.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:   # pragma: no cover - depends on the environment
        raise ImportError(
            "render() needs matplotlib (pip install 'probability-flow[viz]'). "
            "to_text() works without it."
        ) from e
    Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle = _patches()
    from .variable import Definition
    # `dpi` is not a Style knob. The whole layout is in INCHES and the axes fills
    # the figure, so dpi changes only how many pixels that becomes -- the drawing
    # is identical at 100 and at 600.
    style = _style_from(style, kwargs) if kwargs else (style or Style())
    styles = styles or {}
    DRAWN_SWITCHES.clear()
    DRAWN_MARKS.clear()
    DRAWN_NODES.clear()
    scene, box, pos, rows, top, bends = layout(graph, observations, styles, style)

    heading = _heading(graph, title)

    bx0 = min(pos[id(v)][0] - box[id(v)][0] / 2 for v in scene.nodes)
    bx1 = max(pos[id(v)][0] + box[id(v)][0] / 2 for v in scene.nodes)
    by0 = min(pos[id(v)][1] - box[id(v)][1] / 2 for v in scene.nodes)
    by1 = max(pos[id(v)][1] + box[id(v)][1] / 2 for v in scene.nodes)
    for v in scene.nodes:
        if id(v) in scene.badges:
            bw, bh = _badge_box(scene.badges[id(v)], style)
            if bw:
                # the chip can take any of the four corners, so reserve for it
                # at the bottom too -- otherwise it falls off a legend-less plate
                by1 = max(by1, pos[id(v)][1] + box[id(v)][1] / 2 + bh / 2 + 0.04)
                by0 = min(by0, pos[id(v)][1] - box[id(v)][1] / 2 - bh / 2 - 0.04)

    # THE TITLE WRAPS TO THE DRAWING, like the legend. It was one line at any
    # length, drawn centred inside an axes whose width the drawing had already
    # fixed, so a long one ran off both sides and was silently clipped -- a
    # graph's own `name` is the default heading, and names are sentences. The
    # legend's sibling bug widened the figure instead; this one hid text.
    head_size = style.fontsize + 3.0
    head_lineh = head_size * LINEH_FACTOR / 72.0
    head_lines = (wrap_to_width(heading, head_size, max(bx1 - bx0, 3.2))
                  if heading else [])
    head_w = max((text_width(ln, head_size) for ln in head_lines), default=0.0)
    title_h = len(head_lines) * head_lineh
    head_h = title_h + 0.22 if head_lines else 0.0
    if scene.no_belief and style.show_prob != "none":
        head_h += (style.fontsize - 1.8) * LINEH_FACTOR / 72.0 + 0.10
    used = {k for _u, _v, k, d in scene.edges if d or not style.hide_inert_gate_edge}
    legend_on = dict(causal="causal" in used, constit="constitutive" in used,
                     gate=bool(scene.gates),
                     ramp=style.weight_colour, family=style.family,
                     badge=any(_badge_text(b, style)[0] for b in scene.badges.values()))
    # the legend wraps to the drawing's own width rather than setting it
    leg_rows, leg_w, leg_h = (
        _legend_plan(style, max(bx1 - bx0 - 0.30, 3.2), **legend_on)
        if style.legend else ([], 0.0, 0.0))
    x0 = bx0 - 0.34
    # a single word longer than the drawing cannot be wrapped, so the figure
    # gives way rather than clipping it
    x1 = max(bx1 + 0.34, x0 + 0.34 + leg_w + 0.30, x0 + 0.34 + head_w + 0.34)
    y0, y1 = by0 - 0.30 - leg_h, by1 + 0.26 + head_h

    if ax is None:
        fig = plt.figure(figsize=(x1 - x0, y1 - y0),
                         **({"dpi": dpi} if dpi else {}))
        ax = fig.add_axes([0, 0, 1, 1])
    elif dpi:
        ax.figure.set_dpi(dpi)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    # ONE DATA UNIT IS ONE INCH IN BOTH DIRECTIONS, ALWAYS. When render owns the
    # figure this already holds, because figsize is the layout extent. When a
    # caller passes `ax`, it does not: the axes keeps aspect "auto" and
    # matplotlib scales each direction independently to fill whatever cell it
    # was given. Measured in a gridspec, that was a 7.6x vertical stretch -- and
    # it fails SILENTLY, because text is drawn in points and does not stretch
    # with the boxes, so the result reads as a deliberate style rather than a
    # bug. Every length in this module is in inches; without this line that
    # premise is false for exactly the callers who compose figures.
    # GROW BEFORE FITTING. `set_aspect` shrinks the axes box to the data's
    # aspect, so reading the box afterwards reports the already-fitted size.
    # Measured against that, the width here looked 2.7x short when it was only
    # 1.2x short, which asked for a 59 inch figure, hit the cap, and landed 0.2%
    # under, which is enough to ellipsise the longest line in every box.
    if style.grow_figure:
        fig = ax.figure
        fw, fh = fig.get_size_inches()
        cell = ax.get_position()
        cw, ch = cell.width * fw, cell.height * fh
        want_w = min(fw * max(1.0, (x1 - x0) / max(cw, 1e-9)), MAX_FIGURE_IN)
        want_h = min(fh * max(1.0, (y1 - y0) / max(ch, 1e-9)), MAX_FIGURE_IN)
        if want_w > fw + 1e-9 or want_h > fh + 1e-9:
            fig.set_size_inches(want_w, want_h)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    # ...AND ONE POINT IS ONE POINT, which equal aspect does not buy. It stops
    # the drawing being STRETCHED; it does not stop it being SHRUNK, and text
    # does not shrink with it. So every size in points takes the factor the
    # geometry took, down to a floor past which labels truncate instead.
    _scale = min(1.0, _axes_scale(ax, x1 - x0, y1 - y0))
    if _scale >= FIT_TOL:
        # within a whisker of exact. Subplot packing lands a fraction of a
        # percent short routinely, and neither scaling nor truncating for that
        # is right: it would ellipsise the longest line of every box on a
        # figure that visibly fits.
        _scale = 1.0
    else:
        import dataclasses
        import warnings
        wanted = style.fontsize * _scale
        style = dataclasses.replace(
            style, fontsize=max(wanted, style.min_fontsize))
        if wanted < style.min_fontsize:
            where = ("even after enlarging the figure to the "
                     f"{MAX_FIGURE_IN:g} inch limit" if style.grow_figure
                     else "and grow_figure is off")
            warnings.warn(
                f"this graph lays out at {x1 - x0:.1f} x {y1 - y0:.1f} inches, "
                f"which does not fit the axes {where}. Text is held at "
                f"{style.min_fontsize:g}pt and labels are truncated. Render it "
                f"on its own and place the image.", stacklevel=2)
    # the heading takes the same factor as everything else. Its WRAP was
    # computed at the unscaled size, so the lines come out narrower than they
    # need to be rather than wider, which is the safe direction.
    head_drawn = (head_size if _scale >= 1.0
                  else max(head_size * _scale, style.min_fontsize))
    for i, line in enumerate(head_lines):
        ax.text((x0 + x1) / 2, y1 - 0.20 - i * head_lineh, line,
                fontsize=head_drawn, color=INK, ha="center", va="top")
    if scene.no_belief and style.show_prob != "none":
        ax.text((x0 + x1) / 2, y1 - 0.20 - title_h, scene.no_belief,
                fontsize=style.fontsize - 1.8, color="#8a929a", ha="center", va="top")

    # WHAT WE WERE TOLD, as against what was inferred. A node pinned by an
    # observation and one the engine computes at 1.00 were drawn identically --
    # ten of twenty-nine nodes sat at 1.00 in a real graph and could not be told
    # apart, while the README promised "observed variables highlighted".
    told = set(_observed_states(graph, observations))

    def presence(v):
        return (styles.get(getattr(v, "id", None)) or {}).get("presence", "revealed")

    def fade(v):
        p = presence(v)
        if p == "hidden":
            return style.ghost_alpha
        if p == "frontier":
            return style.ghost_alpha
        return 1.0

    # obstacles a free label has to stay off: every node, then every line drawn,
    # then every label already placed.
    rects = [(pos[id(v)][0] - box[id(v)][0] / 2, pos[id(v)][1] - box[id(v)][1] / 2,
              pos[id(v)][0] + box[id(v)][0] / 2, pos[id(v)][1] + box[id(v)][1] / 2)
             for v in scene.nodes]
    segs, pending = [], []
    # a switch redraws the edge it modulates, so the ordinary loop must not
    # also draw it -- that left a third arrow running straight past the pole.
    gated_edges = {(id(m), id(tg)) for _s, m, tg, _b, _g in scene.gates}
    switching = style.gate_glyph == "switch"

    # ---- edges
    seg = {}
    for u, v, kind, drawn in scene.edges:
        pu, pv = pos[id(u)], pos[id(v)]
        mid = bends.get((id(u), id(v))) or []
        # Clip against the FIRST and LAST waypoints, not against each other: on a
        # bent edge they are different directions, and clipping toward the far
        # node puts the arrowhead on the wrong part of the border. Clipping the
        # last leg toward the target's CENTRE is also what keeps arrowheads
        # pointing into the node rather than grazing it.
        hu = (box[id(u)][0] / 2, box[id(u)][1] / 2)
        hv = (box[id(v)][0] / 2, box[id(v)][1] / 2)
        # A GATED EDGE KEEPS ITS LAST LEG STRAIGHT and curves everything before
        # it. The switch is built along that leg -- pole, contacts and both
        # throws are measured off its direction -- so it has to be a real
        # segment and not one Bezier sample. Excluding the whole edge from
        # curving was the cheap way to guarantee that, and it cost every gated
        # edge that crossed a level a pair of hard corners while every edge
        # beside it ran smooth. On dive-16 one of them left the drawing, ran
        # down the right margin and turned back in.
        gated_here = switching and (id(u), id(v)) in gated_edges
        curving = style.routing == "curve" and not (gated_here and not mid)
        ta = mid[0] if mid else pv
        tb = mid[-1] if mid else pu
        if not curving:
            a, b = _clip(pu, ta, hu), _clip(pv, tb, hv)
            path = [a, *mid, b]
        else:
            s = {"face": 1.0, "ray": 0.0}.get(
                style.attach, _shallowness(pu, pv, style.flow, style.bias))
            a = _lerp(_clip(pu, ta, hu), _face_point(pu, hu, ta, style.flow), s)
            b = _lerp(_clip(pv, tb, hv), _face_point(pv, hv, tb, style.flow), s)
            axis = (0.0, -1.0) if style.flow == "down" else (1.0, 0.0)
            head = _unit(*_lerp(_unit(a[0] - pu[0], a[1] - pu[1]), axis, s))
            if gated_here:
                # stop at the last dummy and aim the curve straight at the
                # child, so the leg the switch sits on joins it smoothly
                path = [*_curved([a, *mid], style.flow, style.curve, ends=(
                    head, _unit(b[0] - mid[-1][0], b[1] - mid[-1][1]))), b]
            else:
                path = _curved([a, *mid, b], style.flow, style.curve, ends=(
                    head, _unit(*_lerp(_unit(pv[0] - b[0], pv[1] - b[1]), axis, s))))
        seg[(id(u), id(v))] = path
        if not drawn and style.hide_inert_gate_edge:
            continue
        if switching and (id(u), id(v)) in gated_edges:
            continue                      # the switch draws this one
        al = min(fade(u), fade(v))
        ghosted = al < 1.0
        for i in range(len(path) - 1):
            segs.append((path[i], path[i + 1]))
        a, b = path[-2], path[-1]
        if kind == "constitutive":
            col = GHOST if ghosted else _constit_colour(style)
            if style.constitutive == "arrow":
                _draw_path(ax, path, col, 1.25, al)
            elif style.constitutive in _STRANDS:
                # FINE PARALLEL LINES, reading as "=" -- identity rather than
                # influence, which is what constitution is. Blue used to carry
                # this and the weight ramp has taken blue, so the shape carries
                # it now; hue is a second channel on top rather than a
                # replacement, because the two are independent questions.
                offs, dots = _STRANDS[style.constitutive]
                for s in offs:
                    strand = _offset(path, CONSTIT_GAP * s)
                    ax.plot([p[0] for p in strand], [p[1] for p in strand],
                            color=col, linewidth=0.54 if len(offs) > 1 else 0.95,
                            alpha=al, zorder=1.5, solid_capstyle="round",
                            linestyle=CONSTIT_DOTS if dots else "solid",
                            dash_capstyle="round")
                # A BARE HEAD, NO SHAFT. FancyArrowPatch draws the segment as
                # well as the point, and that single line ran down the middle
                # of the strands into the tip, which is exactly the "two lines"
                # reading the pair is trying not to have.
                _arrowhead(ax, b, (b[0] - path[-2][0], b[1] - path[-2][1]),
                           0.105, col, al, zorder=1.55)
            elif style.constitutive == "brace":
                for lw, aa, z in ((3.2, al * 0.35, 1.4), (1.0, al, 1.5)):
                    ax.plot([p[0] for p in path], [p[1] for p in path], color=col,
                            linewidth=lw, alpha=aa, zorder=z, solid_capstyle="round")
            else:
                ax.plot([p[0] for p in path], [p[1] for p in path], color=col,
                        linewidth=1.15, alpha=al, zorder=1.5)
                _diamond(ax, b, (b[0] - a[0], b[1] - a[1]), 0.088, col)
        else:
            col = GHOST if ghosted else CAUSAL
            if style.weight_colour and not ghosted:
                # only edges that CARRY a weight: a table has no single number
                # for an edge, so colouring it would invent one
                try:
                    bits = _weight_bits(graph._cpd(v), u)
                except Exception:
                    bits = None
                if bits is not None:
                    col = _weight_colour(bits, style.weight_scale,
                                         style.ramp, style.ramp_floor)
            _draw_path(ax, path, col, 1.25, al)

    # a gated edge carries its own weight only when it is NOT drawn as a switch:
    # the switch gives each branch its own arrow to label.
    for u, v, kind, drawn in scene.edges:
        if kind != "causal" or not drawn:
            continue
        if (id(u), id(v)) in gated_edges and switching:
            continue
        if not (style.annotations or (id(u), id(v)) in gated_edges):
            continue
        try:
            bits = _weight_bits(graph._cpd(v), u)
        except Exception:
            bits = None
        if bits is None:
            # a table CPD has no single number for an edge, and a constitutive
            # edge has no weight at all -- neither gets an empty label
            continue
        path = seg[(id(u), id(v))]
        i = _longest(path)
        al = min(fade(u), fade(v))
        # the label takes its own edge's colour, as a gate's throw labels do.
        # With one label on the page that is decoration; with thirty it is what
        # tells you which line a number belongs to.
        col = GHOST if al < 1.0 else CAUSAL
        if style.weight_colour and al >= 1.0:
            col = _weight_colour(bits, style.weight_scale,
                                 style.ramp, style.ramp_floor)
        pending.append((f"{bits:+.1f}", path[i], path[i + 1], col, al, 0.55, None))

    # ---- gates
    for src, mod, tgt, base, gated in scene.gates:
        path = seg[(id(mod), id(tgt))]
        # The switch goes on the leg that ENTERS the child, so its two throws
        # land on that node however many ranks the edge crossed to get there.
        lead, a, b = path[:-2], path[-2], path[-1]
        ps = pos[id(src)]
        hs_ = (box[id(src)][0] / 2, box[id(src)][1] / 2)
        al = min(fade(src), fade(tgt))
        dx, dy = b[0] - a[0], b[1] - a[1]
        n = math.hypot(dx, dy) or 1.0
        ux, uy = dx / n, dy / n
        nx, ny = -uy, ux
        gcol = GHOST if al < 1.0 else GATE
        ccol = GHOST if al < 1.0 else CAUSAL

        if style.gate_glyph == "switch" and base is not None and gated is not None:
            # A multiplexer, drawn as one: the edge runs into a pole, and two
            # throws leave it. Which one is live is what the gate decides, so
            # the gate's arrow lands on the POLE and not on either branch.
            # A switch with a TRACK rather than two positions. A gate is not
            # all-or-nothing: the child's weight for this edge is the base and
            # the gated weight mixed by how much the gate is believed, and that
            # mixture is linear in P(gate). So the blade rests anywhere on an
            # arc, and its angle IS the credence -- the picture and the
            # arithmetic are the same interpolation.
            # THE SWITCH IS A FIXED SIZE, not a fraction of the edge. As a
            # fraction it grew with the edge, and on dive-16's longest edge the
            # blade and the gap between the contacts came out grotesque. So: take
            # the arm as given, subtract it, and split what is left between the
            # lead-in and the run-out. On a short edge the arm gives way rather
            # than crowding both ends out.
            arm = min(style.switch_arm, n * 0.42)
            frac = (n - arm) * style.switch_bias / n
            # Clear the gate source's FAR side, not its near one. Using the near
            # edge let the pole sit level with the TOP of the gate's own box, so
            # the dashed line left that box and travelled UP to reach the pole --
            # the exact thing this clamp exists to prevent.
            if style.flow == "down" and dy:
                need = (ps[1] - box[id(src)][1] / 2 - a[1]) / dy
            else:
                need = (ps[0] + box[id(src)][0] / 2 - a[0]) / dx if dx else frac
            frac = min(max(frac, need), max(0.05, (n - arm) / n - 0.04))
            pole = (a[0] + dx * frac, a[1] + dy * frac)
            toward = 1.0 if ((ps[0] - pole[0]) * nx + (ps[1] - pole[1]) * ny) > 0 else -1.0
            full = math.radians(style.switch_angle) * toward

            def _at(angle):
                cx_, sx_ = math.cos(angle), math.sin(angle)
                return (pole[0] + (ux * cx_ - uy * sx_) * arm,
                        pole[1] + (ux * sx_ + uy * cx_) * arm)

            t_base, t_gate = _at(0.0), _at(full)
            DRAWN_SWITCHES.append({
                "gate": src.name, "edge": n, "arm": arm, "pole": pole,
                "contacts": (t_base, t_gate),
                "gate_box": (ps[1] - box[id(src)][1] / 2, ps[1] + box[id(src)][1] / 2),
            })
            p_gate = None
            if scene.belief is not None and src.is_binary:
                try:
                    p_gate = float(scene.belief[src].probabilities[1])
                except Exception:
                    p_gate = None
            rest = full * (1.0 if p_gate is None else p_gate)

            # past the contacts the two throws run PARALLEL, both along the
            # edge's own direction
            pc = pos[id(tgt)]
            hcx, hcy = box[id(tgt)][0] / 2 - 0.09, box[id(tgt)][1] / 2
            if style.flow == "down":
                facev = pc[1] + hcy if uy < 0 else pc[1] - hcy
                def _run(p):
                    k = (facev - p[1]) / uy if uy else 0.0
                    return (min(max(p[0] + ux * k, pc[0] - hcx), pc[0] + hcx), facev)
            else:
                facev = pc[0] - hcx if ux > 0 else pc[0] + hcx
                def _run(p):
                    k = (facev - p[0]) / ux if ux else 0.0
                    return (facev, min(max(p[1] + uy * k, pc[1] - hcy), pc[1] + hcy))
            b_base, b_gate = _run(t_base), _run(t_gate)

            run_in = [*lead, a, pole]
            ax.plot([p[0] for p in run_in], [p[1] for p in run_in], color=ccol,
                    linewidth=1.25, alpha=al, zorder=1.5, solid_capstyle="round")
            for i in range(len(run_in) - 1):
                segs.append((run_in[i], run_in[i + 1]))
            if style.switch_track:
                steps = [_at(full * i / 16) for i in range(17)]
                ax.plot([p[0] for p in steps], [p[1] for p in steps], color=ccol,
                        linewidth=0.9, alpha=al * 0.55, zorder=1.4,
                        solid_capstyle="round")
            # The blade is bare and runs UNDER the two contacts, so that when it
            # rests on one you see it land there rather than cover it.
            blade = _at(rest)
            # THE SAME GREY AS THE LINE INTO IT. The blade is part of the edge's
            # own run, not part of the gate's apparatus: purple is for what the
            # gate contributes, which is the dashed line and the pole it lands
            # on.
            ax.plot([pole[0], blade[0]], [pole[1], blade[1]], color=ccol,
                    linewidth=1.25, alpha=al, zorder=1.6, solid_capstyle="round")
            # Each throw is a CAUSAL edge carrying a weight, so each takes the
            # ramp for its own bits. These two were the last edges in the
            # drawing still painted a flat colour, and that made the gate the
            # one place you could not read strength off the picture -- which is
            # backwards, since swinging the strength is the whole point of a
            # gate. Purple stays on the gate's own apparatus: the dashed line,
            # the pole it lands on, and the blade whose angle is the credence.
            # The run-in before the pole stays neutral on purpose: upstream of
            # the switch the edge has no single weight yet.
            def _throw_colour(bits):
                if not style.weight_colour or al < 1.0:
                    return GHOST if al < 1.0 else CAUSAL
                return _weight_colour(bits, style.weight_scale,
                                      style.ramp, style.ramp_floor)

            for side, term, end, bits in ((-toward, t_base, b_base, base),
                                          (toward, t_gate, b_gate, gated)):
                col = _throw_colour(bits)
                ax.add_patch(FancyArrowPatch(term, end, arrowstyle="-|>",
                                             mutation_scale=11, color=col,
                                             linewidth=1.25, alpha=al,
                                             shrinkA=0, shrinkB=0, zorder=1.5))
                segs.append((term, end))
                pending.append((f"{bits:+.1f}", term, end, col, al, 0.52, side))
            for pt, colr in ((t_base, _throw_colour(base)),
                             (t_gate, _throw_colour(gated))):
                ax.add_patch(Circle(pt, 0.021, facecolor="white", edgecolor=colr,
                                    linewidth=1.1, alpha=al, zorder=2.6))
            ax.add_patch(Circle(pole, 0.030, facecolor="white", edgecolor=gcol,
                                linewidth=1.3, alpha=al, zorder=2.6))
            gs = _clip(ps, pole, hs_)
            ax.add_patch(FancyArrowPatch(gs, pole, arrowstyle="-|>", mutation_scale=11,
                                         color=gcol, linewidth=1.15, alpha=al,
                                         linestyle=(0, (3.0, 2.2)),
                                         shrinkA=0, shrinkB=0.030 * 72, zorder=2.0))
            segs.append((gs, pole))
            continue

        at = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        s = _clip(ps, at, hs_)
        ax.plot([s[0], at[0]], [s[1], at[1]], color=gcol, linewidth=1.1,
                linestyle=(0, (3.2, 2.2)), alpha=al, zorder=2.0)
        segs.append((s, at))
        if style.gate_glyph == "tee":
            ax.plot([at[0] - nx * 0.085, at[0] + nx * 0.085],
                    [at[1] - ny * 0.085, at[1] + ny * 0.085],
                    color=gcol, linewidth=2.4, alpha=al, zorder=2.6)
        elif style.gate_glyph == "tap":
            ax.add_patch(Polygon([(at[0] - .062, at[1] - .062), (at[0] + .062, at[1] - .062),
                                  (at[0] + .062, at[1] + .062), (at[0] - .062, at[1] + .062)],
                                 closed=True, facecolor="white", edgecolor=gcol,
                                 linewidth=1.5, alpha=al, zorder=2.6))
        else:
            ax.add_patch(Circle(at, 0.062, facecolor="white", edgecolor=gcol,
                                linewidth=1.5, alpha=al, zorder=2.6))
        if style.gate_label != "none" and base is not None and gated is not None:
            if style.gate_label == "becomes":
                text = f"⇒ {gated:+.1f} {style.bits_word}"
            elif style.gate_label == "delta":
                text = f"{gated - base:+.1f} {style.bits_word}"
            else:
                text = f"{base:+.1f} → {gated:+.1f} {style.bits_word}"
            pending.append((text, s, at, gcol, al, 0.58, None))

    # ---- every annotation, same size and same distance off its own line
    for text, pa, pb, colour, al, frac, side in pending:
        rects.append(_annotate(ax, text, pa, pb, style, colour, al, rects, segs,
                               frac=frac, side=side))

    # ---- nodes
    bar_on = style.show_prob == "bar" and scene.belief is not None
    block = _bar_block(style) if bar_on else 0.0
    for v in scene.nodes:
        x, y = pos[id(v)]
        w, h, lines = box[id(v)]
        DRAWN_NODES.append((v.name, x, y, w, h))
        pres = presence(v)
        al = fade(v)
        defn = isinstance(v, Definition)
        face = DEF_FACE if defn else NODE_FACE
        edge = NODE_EDGE if pres == "revealed" else GHOST
        lw, ls = 1.0, "solid"
        if pres != "revealed":
            ls = (0, (2.4, 2.0))
        if id(v) in told and pres == "revealed":
            edge, lw = OBSERVED, 2.0
        if style.hypothesis != "none" and graph.hypothesis is v:
            if style.hypothesis == "thick":
                lw = 2.4
                if id(v) not in told:      # colour says told, weight says claim
                    edge = INK if pres == "revealed" else GHOST
            else:
                lw, edge = 2.0, (CLAIM if pres == "revealed" else GHOST)
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    boxstyle="round,pad=0.0,rounding_size=0.09",
                                    facecolor=face, edgecolor=edge, linewidth=lw,
                                    linestyle=ls, alpha=al, zorder=3))
        if pres == "frontier" and style.frontier:
            ax.add_patch(FancyBboxPatch((x - w / 2 - 0.058, y - h / 2 - 0.058),
                                        w + 0.116, h + 0.116,
                                        boxstyle="round,pad=0.0,rounding_size=0.13",
                                        facecolor="none", edgecolor=FRONTIER,
                                        linewidth=1.9, zorder=3.4))

        shown = _fit_lines(lines, _scale * (w - 2 * PADX),
                           _scale * (h - block - 2 * PADY), style.fontsize)
        ax.text(x, y + block / 2, "\n".join(shown), ha="center", va="center",
                fontsize=style.fontsize,
                color=INK if pres == "revealed" else "#7a838d",
                alpha=al, zorder=4, linespacing=1.25)
        if bar_on:
            _bar(ax, x, y, w, h, scene.belief[v].probabilities, v.states, style, al)
        if style.family:
            try:
                glyph = _family(graph._cpd(v))
            except Exception:
                glyph = None
            if glyph == FAMILY_ASSUMED:
                glyph = None
            if glyph:
                # a bubble, so it reads as a marker on the node rather than as
                # a stray character in the label. Rounded hard enough that a
                # single glyph is a circle and a threshold like ">=2" is a pill.
                # THE NODE'S OWN BORDER COLOUR, so the two read as one object
                # rather than as a marker stuck on. That also carries observed
                # and hypothesis nodes for free, whose borders are not slate.
                gcol2 = edge
                gs2 = style.fontsize - 1.4
                gh = 0.15
                # ONE GLYPH IS A CIRCLE, and a circle's width is its height.
                # Deciding that by MEASURED width made a single glyph a pill as
                # soon as the circle shrank below the glyph's own box, and it
                # also threw the overhang out, because the centre was placed
                # from a width the drawn shape did not have.
                single = len(glyph) == 1
                gw = gh if single else max(text_width(glyph, gs2) + 0.10, gh)
                # SYMMETRIC WITH THE BADGE. The badge's outer edge sits 0.02
                # beyond the border, and this sat 0.03 inside it, so one marker
                # overhung its corner while the other was tucked in.
                cx2 = x - w / 2 - 0.02 + gw / 2
                # LEVEL WITH THE BADGE. The badge sits 0.02 OUTSIDE the border
                # and this sat 0.02 inside it, so the two markers on one node
                # were 0.04in apart vertically and read as misaligned, which
                # they were.
                cy2 = y + h / 2 + 0.02
                if single:
                    ax.add_patch(Circle((cx2, cy2), gh / 2, facecolor="white",
                                        edgecolor=gcol2, linewidth=0.9,
                                        alpha=al, zorder=4.5))
                else:
                    ax.add_patch(FancyBboxPatch(
                        (cx2 - gw / 2, cy2 - gh / 2), gw, gh,
                        boxstyle="round,pad=0.0,rounding_size=%f" % (gh / 2),
                        facecolor="white", edgecolor=gcol2, linewidth=0.9,
                        alpha=al, zorder=4.5))
                ax.text(cx2, cy2, glyph, fontsize=gs2, color=gcol2,
                        ha="center", va="center", alpha=al, zorder=4.6,
                        fontweight="bold")
                DRAWN_MARKS.append(("bubble", v.name, cx2 - gw / 2, cy2, gw, gh))

        if id(v) in scene.badges:
            bw, bh = _badge_box(scene.badges[id(v)], style)
            if bw:
                # THE RIGHT HAND SIDE, ALWAYS. The chip used to take whichever
                # of the four corners was emptiest, which is how it ended up
                # sharing the top left with the family bubble. Two markers that
                # both float have to be kept apart by luck; two markers with a
                # side each never collide. So the bubble owns the left and the
                # chip owns the right, and the only choice left is top or
                # bottom -- which is free, since nothing else hangs off the
                # right. Top is preferred: the bar's key lives along the bottom.
                # Flush with the side and sitting ON the border, so it reads as
                # attached to the node; floating it clear looked like a stray
                # label.
                cands = []
                for i, sy in enumerate((1, -1)):
                    cands.append((x + (w / 2 + 0.02) - bw / 2,
                                  y + sy * (h / 2 + 0.02), 0.9 * i))
                cx, cy = _best_spot(cands, bw, bh, rects, segs)
                # the LEFT edge, as the record's own docstring says and as the
                # bubble already recorded. This said `cx`, which is the centre,
                # so the two kinds of mark meant different things in one list.
                DRAWN_MARKS.append(("badge", v.name, cx - bw / 2, cy, bw, bh))
                _badge(ax, cx + bw / 2, cy, scene.badges[id(v)], style, al)

    if style.legend:
        _legend(ax, x0 + 0.34, y0 + 0.28, style, leg_rows)
    return ax


LEGEND_LABELS = [("ramp", ""),
                 ("family", ""),
                 ("causal", "causes"),
                 ("constit", "is part of what it means"),
                 ("gate", "sets how much that edge carries"),
                 ("badge", "evidence, and how strong")]


RAMP_W = 1.05       # the weight colour bar, inches


def _legend_entries(style, **on):
    """Every entry that is switched on: key, glyph width, label, total width."""
    f = style.fontsize - 2.2
    lead = {"gate": 0.62 if style.gate_glyph == "switch" else 0.52,
            "ramp": RAMP_W + 0.10, "family": 0.63}
    label = {"ramp": "bits this edge carries, signed",
             "family": "and / or, otherwise independent"}
    out = []
    for key, lab in LEGEND_LABELS:
        if on.get(key):
            lab = label.get(key, lab)
            ld = lead.get(key, 0.52)
            out.append((key, ld, lab, ld + text_width(lab, f) + 0.46))
    return out


def _legend_plan(style, avail, **on):
    """Pack the entries into rows no wider than `avail`, and say how wide and
    how tall the result is.

    The legend used to be ONE row however many entries were on, and it set the
    figure's width through `x1`. With all six on, speeding-camera came out
    twice as wide as its own drawing, which then sat in the left half of a sea
    of white. The DRAWING sets the width now; the legend wraps underneath it.
    """
    rows, row, used, widest = [], [], 0.0, 0.0
    for item in _legend_entries(style, **on):
        if row and used + item[3] - 0.46 > avail:
            rows.append(row)
            widest, row, used = max(widest, used - 0.46), [], 0.0
        row.append(item)
        used += item[3]
    if row:
        rows.append(row)
        widest = max(widest, used - 0.46)
    return rows, widest, (0.32 + 0.46 * len(rows) if rows else 0.0)


def _legend(ax, x, y, style, rows):
    """The entries as planned, laid out by measured width so they never collide."""
    Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle = _patches()
    f = style.fontsize - 2.2

    def _bar(cx, cy):
        from matplotlib.patches import Rectangle
        n = 28
        for i in range(n):
            s = -1 + 2 * i / (n - 1)
            ax.add_patch(Rectangle((cx + RAMP_W * i / n, cy - 0.045),
                                   RAMP_W / n + 0.004, 0.09,
                                   facecolor=_weight_colour(
                                       s * style.weight_scale,
                                       style.weight_scale, style.ramp,
                                       style.ramp_floor),
                                   edgecolor="none"))
        ax.text(cx, cy - 0.11, f"-{style.weight_scale:g}", fontsize=f - 1.2,
                color="#55606b", ha="center", va="top")
        ax.text(cx + RAMP_W, cy - 0.11, f"+{style.weight_scale:g}",
                fontsize=f - 1.2, color="#55606b", ha="center", va="top")

    def _fam(cx, cy):
        for i, gl in enumerate(("\u2227", "\u2228")):
            ax.add_patch(FancyBboxPatch((cx + 0.23 * i - 0.10, cy - 0.10), 0.20, 0.20,
                                        boxstyle="round,pad=0.0,rounding_size=0.10",
                                        facecolor="white", edgecolor="#6c767f",
                                        linewidth=0.9))
            ax.text(cx + 0.23 * i, cy, gl, fontsize=f, color="#6c767f",
                    ha="center", va="center")

    def _causal(cx, cy):
        ax.add_patch(FancyArrowPatch((cx, cy), (cx + 0.42, cy), arrowstyle="-|>",
                                     mutation_scale=10, color=CAUSAL, linewidth=1.25,
                                     shrinkA=0, shrinkB=0))

    def _constit(cx, cy):
        if style.constitutive == "arrow":
            ax.add_patch(FancyArrowPatch((cx, cy), (cx + 0.42, cy), arrowstyle="-|>",
                                         mutation_scale=10, color=_constit_colour(style),
                                         linewidth=1.25, shrinkA=0, shrinkB=0))
            return
        ccol = _constit_colour(style)
        if style.constitutive in _STRANDS:
            offs, dots = _STRANDS[style.constitutive]
            for s in offs:
                ax.plot([cx, cx + 0.34], [cy + 0.030 * s, cy + 0.030 * s],
                        color=ccol, linewidth=0.85 if len(offs) > 1 else 1.2,
                        linestyle=CONSTIT_DOTS if dots else "solid",
                        dash_capstyle="round")
            ax.add_patch(FancyArrowPatch((cx + 0.34, cy), (cx + 0.44, cy),
                                         arrowstyle="-|>", mutation_scale=10,
                                         color=ccol, linewidth=0.9,
                                         shrinkA=0, shrinkB=0))
            return
        ax.plot([cx, cx + 0.42], [cy, cy], color=CONSTIT, linewidth=1.15)
        if style.constitutive != "brace":
            _diamond(ax, (cx + 0.42, cy), (1, 0), 0.088, CONSTIT)

    def _gate(cx, cy):
        """Whatever the gate is actually drawn as -- the legend had kept the
        orange valve long after the drawing moved to a grey pole."""
        if style.gate_glyph == "switch":
            ax.plot([cx + 0.10, cx + 0.22], [cy + 0.11, cy], color=CAUSAL,
                    linewidth=1.15)
            ax.plot([cx + 0.22, cx + 0.33], [cy, cy - 0.10], color=CAUSAL,
                    linewidth=1.15)
            ax.plot([cx + 0.22, cx + 0.34], [cy, cy - 0.055], color=CAUSAL,
                    linewidth=0.8, alpha=0.55)
            ax.add_patch(Circle((cx + 0.22, cy), 0.030, facecolor="white",
                                edgecolor=CAUSAL, linewidth=1.2))
            ax.add_patch(FancyArrowPatch((cx + 0.46, cy + 0.12), (cx + 0.26, cy + 0.02),
                                         arrowstyle="-|>", mutation_scale=9,
                                         color=GATE, linewidth=1.05,
                                         linestyle=(0, (2.6, 1.9)),
                                         shrinkA=0, shrinkB=2.2))
            return
        ax.plot([cx, cx + 0.42], [cy, cy], color=GATE, linewidth=1.1,
                linestyle=(0, (3.2, 2.2)))
        ax.add_patch(Circle((cx + 0.42, cy), 0.062, facecolor="white",
                            edgecolor=GATE, linewidth=1.5))

    def _chip(cx, cy):
        ax.text(cx + 0.42, cy, f"▲ n {style.bits_word}", ha="right", va="center",
                fontsize=f - 0.4, color=TRUE_C,
                bbox=dict(boxstyle="round,pad=0.28", facecolor="white",
                          edgecolor=TRUE_C, linewidth=1.0))

    glyph = {"ramp": _bar, "family": _fam, "causal": _causal,
             "constit": _constit, "gate": _gate, "badge": _chip}
    # bottom-up, so the first row sits highest and the last ends just above `y`
    for r, row in enumerate(rows):
        row_y = y + 0.30 + 0.46 * (len(rows) - 1 - r)
        cursor = x
        for key, lead, label, width in row:
            glyph[key](cursor, row_y)
            ax.text(cursor + lead, row_y, label, fontsize=f, va="center",
                    color="#55606b")
            cursor += width
