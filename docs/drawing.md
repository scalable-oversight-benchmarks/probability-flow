# Drawing a graph

Two renderers, and the one you want depends on who is reading.

`to_text(graph)` prints the structure, every CPD row and the current beliefs. It
needs nothing beyond the standard library, and it is usually the fastest way to
see what state a graph is actually in.

```python
from probability_flow import to_text
print(to_text(g))
```

`render(graph)` draws it. Causes sit above effects, observed variables are marked,
and a gate is drawn as a switch wired into the edge it modulates rather than as an
arrow of its own. It needs matplotlib, which is the library's only optional
dependency:

```bash
pip install "probability-flow[viz]"
```

```python
from probability_flow import render
render(g)                       # returns a matplotlib figure
```

Everything below is a keyword to `render`. The defaults are the settled ones, so
the shortest correct call is `render(g)`.

!!! note "This page is being filled in by the author of the renderer"

    The inventory below is generated from `Style` and is accurate: every keyword,
    its default, and the renderer's own shorthand for what it selects. What is
    missing is the part that needs the person who made these choices, which is
    **when you would reach for each one**. A test holds the page to the code, so
    a keyword cannot be added without appearing here.

## Layout

How nodes are placed and how edges get from one to another.

| Keyword | Default | Selects |
| --- | --- | --- |
| `flow` | `"down"` | `"down"` or `"right"` |
| `layering` | `"alap"` | `"alap"` packs toward effects, `"asap"` toward causes |
| `routing` | `"curve"` | `"curve"` or `"direct"` |
| `curve` | `0.5` | an upper bound on the pull of a curve |
| `attach` | `"auto"` | `"auto"`, `"face"` always, `"ray"` never |
| `bias` | `2.0` | exponent on the across-flow fraction |
| `wrap` | `1.55` | target label width, inches |
| `gap` | `0.26` | minimum gap between boxes, inches |
| `rank_gap` | `0.45` | clear air between layers, inches |
| `fontsize` | `9.0` | points |

*To fill in: when `flow="right"` beats the default, and what a graph has to look
like before `rank_gap` or `wrap` need touching.*

## Edges

| Keyword | Default | Selects |
| --- | --- | --- |
| `constitutive` | `"double"` | `double`, `triple`, `dotted`, `double-dotted` |
| `constitutive_colour` | `"neutral"` | |
| `weight_colour` | `True` | colour a causal edge by its **signed** weight |
| `weight_scale` | `4.0` | bits at which the ramp saturates |
| `ramp` | `"coolwarm_r"` | reversed, so positive is blue and negative red |
| `ramp_floor` | `0.62` | cap on luminance |
| `annotations` | `False` | print each edge's weight beside it |
| `bits_word` | `"bits"` | `"bits"` or `"b"` |

The weight ramp is over the **sign** rather than the magnitude, because a weight
is a conditional log-odds ratio with a meaningful zero, and a ramp over the
absolute value would throw away the one thing colour is best placed to show.

*To fill in: when to raise `weight_scale` above 4 bits, and whether
`annotations` is ever right on a graph bigger than a dozen nodes.*

## Gates

A gate replaces the weight of the edge it modulates, so it is a multiplexer
rather than an attenuator. It is drawn as a switch on that edge, and a gate
source that carries no weight of its own gets no arrow to the child at all.

| Keyword | Default | Selects |
| --- | --- | --- |
| `gate_glyph` | `"switch"` | `"switch"` pole and two throws, `"valve"`, `"tee"`, `"tap"` |
| `gate_label` | `"becomes"` | `"becomes"`, `"switch"`, `"delta"`, `"none"` |
| `switch_angle` | `15.0` | degrees between the two throws |
| `switch_arm` | `0.35` | pole to contact, inches, a fixed size |
| `switch_bias` | `0.5` | share of the leftover run given to the lead-in |
| `switch_track` | `True` | an arc the blade can rest anywhere on |
| `hide_inert_gate_edge` | `True` | hide the arrow for a gate that carries no weight |

*To fill in: which glyph reads best for an undercutter versus a strengthener,
and what `gate_label` should say when a gate reverses an edge's sign.*

## Nodes and belief

| Keyword | Default | Selects |
| --- | --- | --- |
| `show_prob` | `"bar"` | `"bar"`, `"number"`, `"none"` |
| `bar_colors` | `"grey"` | `"grey"`, `"ramp"`, `"valence"`, `"tab10"` |
| `badge` | `"chip"` | `"chip"`, `"arrowtag"`, `"dial"` |
| `idle_badge` | `"ring"` | `"ring"`, `"number"`, `"off"` |
| `badge_outcome` | `False` | name the outcome on the chip as well |
| `family` | `True` | mark conjunctive, disjunctive and independent nodes |
| `hypothesis` | `"thick"` | `"thick"`, `"blue"`, `"none"` |
| `ghost_alpha` | `0.45` | how far an unrevealed node fades |
| `frontier` | `False` | the amber ring |
| `legend` | `False` | |

A badge is virtual evidence folded onto the node it is about. Node family and
definitional-ness are separate channels, because they are independent axes: a
definition is a logical `And` or `Or`, an ordinary node is noisy or independent,
and a node can be both.

*To fill in: when a `dial` badge beats a `chip`, what `bar_colors="valence"`
is for, and whether `legend` is worth turning on for a reader who has never seen
one of these drawings.*

## How big a graph can this draw

*To fill in, and it is the question a reader asks first.* The target is roughly 20
to 30 nodes. The 51-node worked document has not been rendered and nobody has
looked at what it does, so what happens past the target is currently unknown
rather than documented.
