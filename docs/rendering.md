# Drawing a causal graph

**The visual language below is what `probability_flow/viz.py` implements.**
Everything here is a keyword argument to `graph.render()`, and the defaults are
the settled ones, so the shortest correct call is
`graph.render()`.

`to_text()` is the other renderer and it has no dependencies. `render()` needs
matplotlib, which is why nothing in this module is imported at module scope —
a dependency-free install must still be able to call `to_text()`.

---

## 1. The visual language

Nine things are drawn, and each one is drawn by exactly one channel. That is the
whole design: a reader who learns nine marks can read any graph in the zoo, and
no mark has to be disambiguated by another.

| What | How it is drawn |
| --- | --- |
| A **causal edge** | A single arrow, coloured by the weight it carries |
| A **constitutive edge** | Two fine parallel strands, reading as `=`, with one arrowhead |
| The **weight on an edge**, in bits | Its colour, on a signed ramp: blue is positive, red negative, grey zero |
| A **gate** | A dashed purple arrow landing on a pole, and a switch with two throws |
| **Virtual evidence** | A chip on the node's **right**, `▲ n bits` or `▼ n bits` |
| The **node family** (and / or / independent) | A bubble on the node's **left** |
| A **probability** | A two-grey bar across the bottom of the box |
| The **hypothesis** | A thick border |
| An **observed** variable | An amber border |

Two readings need a word more.

**The bar names its state when only one number fits.** A slice too narrow for its
own figure leaves a lone number floating in the middle of a wide bar, and the
key underneath names both ends, so the number is the ambiguous part — it reads
`0.99 true` there and a bare `0.99` everywhere else. Naming the state only in
that case keeps the compact form on every node that is already unambiguous,
which is most of them.

**`annotations=True` puts each edge's weight beside it**, not only a gate's two
throws. Off by default, because the ramp already carries sign and magnitude as
colour: the number is a precision affordance rather than the only channel, and
turning every one on is how a drawing becomes cluttered. An edge with no weight
never collects an empty label — a constitutive edge has none, and a table CPD
has no single number for an edge. Each label takes its own edge's colour, which
is decoration with one label on the page and the thing that tells you which line
a number belongs to with thirty.

Two of these were argued about long enough to be worth recording.

### Why blue means positive and not "definitional"

Blue used to mean a constitutive edge. It now means a positive weight, and the
reason is not taste.

An edge's weight is a **signed** quantity in bits with a meaningful zero, so it
needs a diverging colour map — one hue at each end and something neutral in the
middle. Every diverging map is pale in the middle by construction, and a pale
line on a white page is not drawn at all; the generator's weights start at 0.5
bits, so a whole band of real edges would simply vanish. `ramp_floor` therefore
darkens anything paler than a threshold toward its own hue.

That is what rules out the red-yellow-green maps. **Darkening yellow gives
olive** — there is nowhere else for yellow to go — and the middle of the ramp,
where most real weights live, comes out a muddy brown. **Darkening grey gives
grey.** `coolwarm_r` has an achromatic middle, so the floor costs it nothing but
lightness, and grey is the right reading anyway: an edge carrying zero bits says
nothing, and neutral is what nothing looks like.

Green also carried a judgement the model does not make. Blue has less valence
attached to it and reads closer to "true" than to "good".

So constitutive edges lost their hue and now carry their meaning in **shape**.
The strands are offset along the path's own normal *per point*, not once for the
whole line, so they stay parallel through a bend instead of pinching at it.

### Why the probability bar stays grey

A bar and an edge encode **different quantities**. The edge's blue is a weight
in bits; a bar's blue would be a belief. One hue across both invites the eye to
compare two things that are not comparable, and with saturated red/blue it
actively misleads: a node at 0.80 *False* paints a wide red bar that reads like
strong negative evidence, when all it means is that the node is probably false.

Two greys read as one filled quantity, which is what a probability is.
`colours="ramp"` and `colours="valence"` exist if you want the other readings;
`colours="tab10"` is automatic for a node with more than two states, where the
slices really are categories.

---

## 2. How the layout is produced

Four stages, in the Sugiyama manner, and it is worth knowing which of them
optimises anything:

1. **Layer assignment** — as-late-as-possible by default (`layering="alap"`).
   No objective function; it is a rule.
2. **Ordering within a layer** — crossing reduction by repeated sweeps.
   Heuristic. A sweep only replaces the current arrangement when it beats the
   crossing count, so the *initial* arrangement matters; it is sorted by branch
   before the sweeps start, or the unsorted baseline can survive them.
3. **x-coordinates** — exact. Isotonic projection (PAVA) gives the analytic
   minimiser of squared displacement from each node's preferred position subject
   to a hard minimum separation. This stage is not a heuristic.
4. **Routing** — a cubic Bézier per leg, with interior tangents in Catmull-Rom
   form. The curvature is bounded by the exact Bernstein condition for
   monotonicity along the flow axis, so a drawn edge never doubles back.

`flow="down"` is the default and the house style; `flow="right"` is the knob.
Causation runs one way and only one way — there is no left-flowing or upward
edge in any drawing this module produces.

**Which one to reach for is a property of the graph, not a preference.** The two
stages that set the figure's size are the layering and the widest level, and
`"right"` simply swaps which of them becomes width. So count two numbers:

- **depth** — how many levels the graph has
- **widest** — how many nodes sit on its busiest level

If `depth ≥ widest`, the graph is deep and narrow, it comes out tall under
`"down"`, and `"right"` fits a slide better. If `depth < widest` — an extremely
wide fan-in is the clearest case — it is already wide and `"down"` wins.

Measured over every document to hand, as how large the figure renders on a
16:9 slide (bigger is better, 1.00 means it fits at full size):

| graph | depth | widest | `down` | `right` | fills more |
| --- | ---: | ---: | --- | --- | --- |
| speeding-camera | 3 | 3 | 6.1 × 5.8 | 7.5 × 4.5 | **right** (1.67 v 1.29) |
| dive-16 | 6 | 4 | 8.5 × 9.6 | 14.0 × 6.0 | **right** (0.95 v 0.78) |
| KIC-9 | 7 | 5 | 11.7 × 19.2 | 17.9 × 11.5 | **right** (0.65 v 0.39) |
| forgery-30 | 7 | 9 | 18.5 × 11.3 | 15.9 × 12.0 | **down** (0.66 v 0.63) |
| diversion-21 | 5 | 10 | 20.8 × 6.9 | 10.7 × 12.1 | **down** (0.64 v 0.62) |
| twelve-angry-men | 6 | 13 | 29.3 × 12.8 | 16.5 × 20.4 | **down** (0.45 v 0.37) |

Six for six on `depth ≥ widest`, which is a rule drawn from six graphs rather
than a law — but the mechanism behind it is not a coincidence, and the two
closest calls (forgery-30 and diversion-21) are the two nearest the boundary.
A seventh graph that breaks it is worth adding to this table.

The default stays `"down"`, and that is what a figure arrives as unless someone
looked at these two numbers and decided otherwise.

**What goes at the top.** An explicit `title=` always wins. Otherwise the
document's own `name`, but only when it reads like one — generators produce
handles like `generated/17`, and that above a picture tells a reader nothing
about it. The fallback is the **hypothesis proposition**, which is the one piece
of text a causal graph is guaranteed to be about. The guard runs both ways: a
hypothesis called `H` is no more a title than `generated/3`, so when neither
reads as one the name stands. The rule is deliberately crude — a handle has no
whitespace — because anything cleverer would have to recognise the shapes
generators happen to emit today, and the renderer is not allowed to look inside
`metadata` to ask who wrote the document. The real fix is upstream, in whatever
writes the file.

**Attachment** is a smooth bias rather than a rule. `bias` is an exponent on the
across-flow fraction of the edge: an edge that runs mostly along the flow
attaches to the leading face, one that runs mostly across it attaches radially,
and everything between interpolates. A hard switch at some angle produced
spaghetti at the boundary.

**Nothing made of text sets the figure's geometry.** The drawing sets it; the
legend wraps to it and so does the title. Both got that wrong once, in opposite
directions — see §7, which is the hazard behind it.

A **gated edge is the one exception to curving.** Its final leg is straight,
because the switch is built along that leg — the pole, both contacts and both
throws are measured off its direction, so it has to be a real segment and not one
Bézier sample. Everything before that leg curves normally.

---

## 3. The gate

A gate modulates an **edge**, not a node, and it is drawn onto the edge it gates:
a single-pole double-throw switch, sitting about 60% of the way along.

The gate's own arrow lands on the **pole**, not on either branch — which branch
is live is what the gate decides. The two throws leave the pole at a narrow angle
(`switch_angle`, 15° by default) and then run parallel into the child, each with
its own arrowhead and its own label. The blade rests anywhere on the arc between
them, and **its angle is the credence**: a gate is not all-or-nothing, the
child's weight is the base and gated weights mixed by how far the gate is
believed, and that mixture is linear in `P(gate)`, so the picture and the
arithmetic are the same interpolation.

Each throw is coloured by **its own** weight on the same ramp as every other
edge, so you can read the swing directly — a gate that takes an edge from +0.6
to +8.8 bits shows a pale throw and a deep blue one. Purple is reserved for the
gate's own apparatus: the dashed line, the pole, and the blade. The lead-in
before the pole stays neutral on purpose, because upstream of the switch the
edge has no single weight yet.

The switch is a **fixed size in inches**, not a fraction of the edge. As a
fraction it grew with the edge and came out grotesque on long ones.

---

## 4. The two node markers

**The family bubble owns the left and the evidence chip owns the right.** The
chip used to take whichever of the four corners was emptiest, which is how it
could end up sharing the top left with the bubble. Two markers that both float
have to be kept apart by luck; two markers with a side each never collide. The
chip still chooses top or bottom, and prefers top — the bar's key lives along
the bottom edge.

Virtual evidence renders as a chip **on its parent**, never as a node of its own:
a variable carries at most one instrument, so there is nothing a separate node
would say that the chip does not.

The chip's weight is **signed and not symmetric**. An instrument reporting
*true* and the same instrument reporting *false* carry two different weights
that are not reciprocals. The marks on the woman's nose in `twelve-angry-men`
are `p_if=0.60, p_if_not=0.10`: seeing them is **+2.6 bits** that she needs
glasses, not seeing them only **−1.2**. So the chip shows the weight for the
report that was actually made, and showing the positive report's weight under
whichever chevron the observation called for was a real bug once.

---

## 5. Styling from outside the library

`render(graph, styles=None)` takes a **plain dict** keyed by node, not a callback
and not metadata. probability-flow has a standing promise to ascribe no meaning
to the `metadata` container, so the renderer must never read it to discover how
to draw something; `_branches()` derives its grouping from the graph's structure
(connected components after deleting the hypothesis) for the same reason.

Anything the caller's own game knows — which nodes are revealed, which are on the
frontier — reaches the renderer through that dict and is never a concept inside
this library.

---

## 6. Known weaknesses

Recorded in issue #33, and none of them is a correctness problem:

- **Co-parents of the same node are not kept adjacent.** Across the six
  documents in this tree and in `assets/causal-graphs`, 38 co-parent groups
  share a level and **10 of them (26%) are non-contiguous** — so the two halves
  of a collider can end up separated by an unrelated node. The ordering stage
  minimises crossings and nothing else. (Measure it yourself from
  `viz.DRAWN_NODES`, which is why that record exists.)
- **Block permutation is not exhaustive.** The largest per-branch block across
  the zoo is 9 and most are 5 or fewer, so enumerating them is affordable and
  would beat the sweeps; it is not implemented.
- **Long constitutive edges are not shortened.** A definitional parent several
  levels above its child draws a double line across the whole figure.

---

## 7. One hazard, which has produced three bugs

**Every length in this module is in inches. Text is drawn in points.** Nothing
in a layout computed in inches ever notices what text actually did, so when the
two disagree the drawing does not look broken — it looks deliberate. That is the
shared root of three separate bugs, and it is worth knowing as a class rather
than as three fixes:

- **A caller's `ax=` stretched the drawing 7.6× vertically.** The axes keeps
  aspect `auto` and matplotlib scales each direction independently to fill
  whatever cell it was given. The boxes distorted; the text stayed upright, so
  the result read as a style. Fixed by `ax.set_aspect("equal", adjustable="box")`
  — without which "one data unit is one inch in both directions" is false for
  exactly the callers who compose figures.
- **The legend set the figure's width.** With six entries on, speeding-camera
  came out about twice as wide as its own drawing, which then sat in the left
  half of a sea of white.
- **The title ran off both sides and was clipped.** Silent in the worst way: an
  oversized figure announces itself, but clipped text looks like a title that
  was always short, and a reader has no way to know a sentence was there.

The rule that falls out of all three: **nothing made of text sets the figure's
geometry.** The drawing sets it, and text wraps to fit. The single exception is
a word too long to wrap, where clipping would be worse.

When adding anything that draws text — a new annotation, a caption, a key —
measure it with `text_width` and decide what gives way. Do not assume it fits.

---

## 8. Testing a drawing

Geometry tests read `viz.DRAWN_SWITCHES`, `viz.DRAWN_MARKS` and
`viz.DRAWN_NODES` — records of what
`render` actually put on the axes — rather than recomputing what the placement
code intended. This is not a stylistic preference. A check that re-derives the
intended formula agrees with itself even when the drawing disagrees with both,
and two separate no-op "fixes" once passed their own tests that way.

Every test in `tests/test_viz_layout.py` is a bug that shipped once. When adding
one, confirm it **fails** against the old behaviour before trusting it.
