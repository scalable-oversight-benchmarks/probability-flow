"""Build `figures/zoo.png` — fifteen generated graphs, three sizes, one grid.

⚠ THE COMMITTED FIGURE IS PINNED TO AN UNPUSHED RENDERER (2026-10-07).
`figures/zoo.png` was built against `probability_flow/viz.py` carrying the
`render` seat's uncommitted curve work: curve routing as the default, face
attachment, the monotonicity bound. On `origin/causal-graphs` the default is still
`routing="direct"` and those helpers do not exist, so running this script on a
clean checkout today produces a DIFFERENT figure — straight edges, and a different
packing, because every panel's size here is derived from its rendered aspect.
Regenerate once that work is pushed, so the builder and the artifact agree.

(The seats share this checkout, so an import reflects whatever anyone has dirty.
What is pushed comes from `git show origin/<branch>:<path>`, not from importing.)

    uv run python notebook/build_zoo.py

The point is the VARIETY OF STRUCTURE, so the numbers are turned off and the
topology is what is left: cause cones, effect cones, loopy structures where H
sits inside an undirected cycle, colliders, confounders and shared parents.
"""

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import probability_flow as pf
from probability_flow.generate import generate, GraphSpec, StructureSpec
from probability_flow.viz import Style

S = StructureSpec

#: Five shapes per tier, deliberately different from each other. `n` edges run
#: into H and `m` out of it, so (1,1) is loopy, (n,0) a cause cone, (0,m) an
#: effect cone.
TIERS = [
    ("small", [
        ("cause cone",      (S(2, 0, 5),)),
        ("effect cone",     (S(0, 2, 5),)),
        ("loopy",           (S(1, 1, 5),)),
        ("two structures",  (S(1, 0, 3), S(0, 1, 2))),
        ("three, one each", (S(1, 0, 2), S(0, 1, 2), S(1, 1, 2))),
    ]),
    ("intermediate", [
        ("one loopy",       (S(2, 2, 13),)),
        ("cause-heavy",     (S(3, 0, 8), S(1, 0, 5))),
        ("effect-heavy",    (S(0, 3, 8), S(0, 1, 5))),
        ("balanced pair",   (S(2, 1, 7), S(1, 2, 6))),
        ("four structures", (S(1, 0, 4), S(0, 1, 3), S(1, 1, 3), S(2, 0, 3))),
    ]),
    ("large", [
        ("one big loopy",   (S(3, 3, 31),)),
        ("deep cause cone", (S(4, 0, 20), S(0, 2, 11))),
        ("wide effect cone",(S(0, 4, 20), S(2, 0, 11))),
        ("three large",     (S(2, 1, 12), S(1, 2, 10), S(1, 0, 9))),
        ("five structures", (S(1, 1, 8), S(2, 0, 7), S(0, 2, 6), S(1, 0, 5), S(0, 1, 5))),
    ]),
]

#: Growth differs by tier only in how much cycling there is: a big structure can
#: afford more shares before it stops being readable.
GROWTH = {"small":        dict(share_prob=0.15, gate_prob=0.25),
          "intermediate": dict(share_prob=0.20, gate_prob=0.30),
          "large":        dict(share_prob=0.22, gate_prob=0.30)}

def style_for(tier):
    """Typography only. Everything else is left at the renderer's defaults,
    which since the #11 work are already what this figure wants: curved edges,
    causation strictly down, legend off, virtual evidence as a badge rather than
    a node, and gates drawn as a switch on the edge they modulate."""
    return Style(
        fontsize={"small": 7.0, "intermediate": 5.6, "large": 4.2}[tier],
        wrap=0.50,
        gap=0.10,
        rank_gap={"small": 0.46, "intermediate": 0.38, "large": 0.30}[tier],
    )


# Height ratios track how deep each tier's graphs actually get, so the panels
# are not letterboxed inside cells that are taller than their content.
# --------------------------------------------------------------------------
# Composition.
#
# `render` sizes its OWN figure to the layout, in inches, so standalone output is
# undistorted by construction. Hand it an `ax` instead and it only sets the data
# limits: the axes keeps `aspect="auto"`, so the drawing is stretched to fill
# whatever box it was given. A 32-node graph measured 9.91 x 4.41 inches of
# layout squeezed into a 3.47 x 11.81 cell came out stretched 7.6x vertically --
# boxes distorted, text not, because text is drawn in points.
#
# Natural aspects here run from 0.27 to 1.65, so no uniform grid can hold them.
# Each panel is therefore rendered standalone and packed at its own aspect: a row
# gets whatever height makes its panels fill the width.
# --------------------------------------------------------------------------

import io

PANELS = []
for row, (tier, shapes) in enumerate(TIERS):
    for col, (label, structures) in enumerate(shapes):
        spec = GraphSpec(structures=structures,
                         conjunction_prob=0.12, disjunction_prob=0.12,
                         **GROWTH[tier])
        graph = generate(spec, seed=row * 5 + col)
        real = sum(1 for v in graph.variables if not isinstance(v, pf.Evidence))
        free = sum(1 for v in graph.variables if not v.is_observed)
        # the method, not the module function; posteriors are on, which on a
        # 32-free-variable graph needs the elimination engine behind it
        ax = graph.render(style=style_for(tier), probabilities="bar",
                          hypothesis="thick",
                          title=f"{label} · {real} nodes")
        buf = io.BytesIO()
        ax.figure.savefig(buf, format="png", dpi=190,
                          bbox_inches="tight", facecolor="white")
        plt.close(ax.figure)
        buf.seek(0)
        image = plt.imread(buf)
        PANELS.append((row, image, image.shape[1] / image.shape[0]))
        print(f"  {tier:13} {label:18} {real:3} nodes, {free:3} free")

WIDTH = 26.0          # inches
GAP = 0.18            # between panels, inches
TITLE = 0.60

# Rows are (panel indices, height cap in inches). Normalising every row to the
# same WIDTH alone does the wrong thing: the small graphs are narrow, so five of
# them only fill 26in if they are 10in tall, while five wide 32-node graphs end up
# 4in tall. So each tier gets a height budget, and the large tier is split over
# two rows of three and two so its panels are big enough to read. A row that comes
# out narrower than WIDTH is centred.
# Caps measured against what each row would need to fill WIDTH on its own:
# small would want 12.3in (its graphs are narrow), intermediate 6.5, and the
# large tier 9.2 once it is split. Small is deliberately held well under its
# fill height -- six-node graphs ought to look smaller than thirty-two-node
# ones, and the tiering should be visible in the figure.
ROWS = [(range(0, 5), 6.0),       # small          (would fill at 12.3)
        (range(5, 10), 6.4),      # intermediate   (would fill at  6.5)
        (range(10, 13), 9.0),     # large, three   (would fill at  9.2)
        (range(13, 15), 9.0)]     # large, two     (would fill at  9.5)

plans = []
for indices, cap in ROWS:
    panels = [PANELS[i] for i in indices]
    span = sum(aspect for _, _, aspect in panels)
    gaps = GAP * (len(panels) - 1)
    height = min(cap, (WIDTH - gaps) / span)
    plans.append((panels, height, height * span + gaps))

total = sum(h for _, h, _ in plans) + GAP * (len(plans) - 1) + TITLE

fig = plt.figure(figsize=(WIDTH, total))
y = total - TITLE
for panels, height, used in plans:
    y -= height
    x = (WIDTH - used) / 2.0          # centre a row that does not fill the width
    for _, image, aspect in panels:
        w = height * aspect
        axis = fig.add_axes([x / WIDTH, y / total, w / WIDTH, height / total])
        axis.imshow(image)
        axis.axis("off")
        x += w + GAP
    y -= GAP

fig.suptitle("A zoo of generated causal graphs — H is the heavy box, a switch on "
             "an edge is a gate, chips are virtual evidence",
             fontsize=20, y=1 - (TITLE * 0.40) / total)

out = pathlib.Path(__file__).parent.parent / "figures" / "zoo.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
print(f"wrote {out}")
