"""Build `generation.ipynb` — a playground for the synthetic graph generator.

Generated rather than hand-edited, so the source stays diffable and every cell is
compiled before it is rendered.

    uv run python notebook/build_generation.py
"""

import json
import pathlib

CELLS = []


def md(text):
    CELLS.append(("md", text.strip("\n")))


def py(code):
    code = code.strip("\n")
    compile(code, "<cell>", "exec")
    CELLS.append(("py", code))


# ===========================================================================
md("""
# Generating synthetic causal graphs — a playground

Every knob in one place, one graph built from them, and then enough views of that
graph to check it is doing what you expect.

The model (`docs/generation.md`): **grow each structure as a connected DAG in its
own right, then designate `n` of its nodes as causes of H and `m` as effects of
H.** Connectedness is an invariant of construction, so nothing ever has to detect,
repair or reject a structure in two pieces.

Everything is seeded. The same seed gives the same graph, so you can change one
knob at a time and see only that knob's effect.
""")

py("""
import probability_flow as pf
from probability_flow.generation import (
    GraphSpec, StructureSpec, generate, generate_batch,
    check_reveal_legal, leaks_ground_truth,
)

pf.__version__
""")

# ===========================================================================
md("""
## 1. The knobs

`StructureSpec` says how one independent structure touches the hypothesis.

| field | meaning |
|---|---|
| `n` | edges running **into** H — this structure's causes of H |
| `m` | edges running **out of** H — this structure's effects of H |
| `size` | how many nodes the structure is grown to before it is attached |

`n = 0` is an effect cone, `m = 0` is a cause cone, and **both non-zero puts H in
a loopy structure** — the earthquake that sets off two alarms.
""")

py("""
SPEC = GraphSpec(
    structures=(
        StructureSpec(n=1, m=1, size=16),  # loopy: causes H and is caused by it
                                           # big enough for a gate's component to
                                           # grow and to nest -- see §4.6
        StructureSpec(n=2, m=0, size=4),   # a cause cone with two routes into H
        StructureSpec(n=0, m=1, size=3),   # an effect cone
    ),

    # --- growth -------------------------------------------------------------
    p_cause=0.5,          # a new node attaches as a CAUSE of its anchor
    share_prob=0.25,      # a new edge's far end is an EXISTING node -> a cycle
    anchor_rule="uniform",   # uniform | recent | degree  <- the shape dial

    # --- CPD families -------------------------------------------------------
    conjunction_prob=0.15,   # noisy.And
    disjunction_prob=0.15,   # noisy.Or
    gate_prob=0.30,      # per EDGE: this edge acquires a gate
                             # the CPD remainder is IndependentEvidence

    # --- numbers ------------------------------------------------------------
    prior_range=(0.1, 0.6),
    baseline_range=(0.02, 0.3),
    weight_bits_range=(0.5, 4.0),   # magnitude of an edge weight, in BITS
    p_attack=0.25,                  # P(a weight is negative, i.e. an attack)
    activation_range=(0.6, 0.95),
    leak_range=(0.01, 0.1),

    # --- virtual evidence ---------------------------------------------------
    evidence_baseline_range=(0.02, 0.35),   # P(observation positive | node false)
    evidence_weight_bits_range=(0.5, 4.0),  # the log-LR; max LR is 1/baseline
    p_evidence_against=0.25,           # P(observing it LOWERS its parent)
)

SEED = 0
g = generate(SPEC, seed=SEED)
g
""")

md("""
Weights are in **bits** since 1.3.0 — a conditional log-odds ratio, not a
likelihood ratio. A weight of 0 is neutral, positive supports, **negative
attacks**.
""")

# ===========================================================================
md("""
## 2. What came out

`to_text` is the whole graph in one readable block: every variable, its parents,
and its CPD.
""")

py("""
print(pf.to_text(g))
""")

md("""
An earlier version of this cell warned that branches could overlap in the space
they were drawn in, so that nodes of different structures might appear to meet when
they did not, and told you to distrust the picture. **That is no longer true.**
Branch index is now non-decreasing across every level, so a node of one structure
cannot sit inside another structure's span — you can read structure membership
straight off the drawing.

What is still true is narrower: **edge-on-edge crossings are not solved**, and they
are not a layout bug. Routing cannot change topology, and the ordering within a rank
that would minimise crossings is the NP-hard part, so it stays a heuristic. On a
dense graph an individual edge can therefore be hard to trace with the eye even
though no node is in the wrong place.

So: trust the picture for **which structure a node belongs to**. Use the edge
listing below when you want to be sure about **a particular edge**, and the cluster
tags in §4.5 when you want independence stated rather than inferred — the tag is the
claim, and the picture and the listing are two ways of looking at it.
""")

py("""
pf.render(g, title=f"generated, seed {SEED}")
""")

# ===========================================================================
md("""
## 3. The structures are real, and checkable

Delete H and the connected components **are** the structures. That is the
definition, not a diagnostic — and it is why the generator can report `k` rather
than assert it.

The stronger statement, which is the one to check: *no edge runs between two
structures except through H.* Two independent structures do not directly cause
each other.

**Gates show up inside a structure here, and that is correct.** A node like
`u0_s0_v0` is listed as a member of structure 0 because it is genuinely connected
to it — by the forced edge described in §4. What separates it is its **cluster
tag** (§4.5): it is its own closed subcomponent `0.0`, not part of `0`. Connectivity
and cluster membership answer different questions, and the tag is the one that
carries the independence claim.
""")

py("""
def structures_of(graph):
    "Connected components after deleting H — these are exactly the structures."
    real = [v for v in graph.variables
            if not isinstance(v, pf.Evidence) and v is not graph.hypothesis]
    adjacent = {v: set() for v in real}
    for edge in graph.edges():
        if edge.source in adjacent and edge.target in adjacent:
            adjacent[edge.source].add(edge.target)
            adjacent[edge.target].add(edge.source)
    seen, groups = set(), []
    for v in real:
        if v in seen:
            continue
        group, stack = set(), [v]
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u); group.add(u); stack.extend(adjacent[u] - seen)
        groups.append(group)
    return groups

groups = structures_of(g)
print(f"requested {len(SPEC.structures)} structures, measured {len(groups)}")
print()

H = g.hypothesis
for i, group in enumerate(groups):
    into  = sorted(v.name for v in group if H in v.children)
    outof = sorted(v.name for v in group if v in H.children)
    print(f"structure {i}: n={len(into)} m={len(outof)}  "
          f"{sorted(v.name for v in group)}")
    for edge in g.edges():
        if edge.source in group and edge.target in group:
            print(f"    {edge.source.name:7} -> {edge.target.name}")
    for name in into:
        print(f"    {name:7} -> H        (cause-attachment)")
    for name in outof:
        print(f"    H       -> {name:7}  (effect-attachment)")
    print()

# the assertion that matters: no edge between two structures except through H
member = {v: i for i, group in enumerate(groups) for v in group}
crossing = [(e.source.name, e.target.name) for e in g.edges()
            if e.source in member and e.target in member
            and member[e.source] != member[e.target]]
print("edges between two structures (must be none):", crossing or "none")
""")

md("""
### Why every loop through H is undirected

A directed cycle is forbidden: no cause-attachment may be a **descendant** of any
effect-attachment, or `H -> X -> ... -> Y -> H` closes. So a loopy structure makes
H either a **collider** between two of its causes or a **confounder** above two of
its effects — never a directed cycle.

This uses the causal order shipped in 1.3.0. Note `is_effect_of`, not `<`: the
operators are temporal and **raise** on an indeterminate pair, and "no path either
way" is the ordinary case here.
""")

py("""
H = g.hypothesis
causes  = list(H.parents)
effects = [c for c in H.children if not isinstance(c, pf.Evidence)]
print("causes of H :", [v.name for v in causes])
print("effects of H:", [v.name for v in effects])

violations = [(x.name, y.name) for x in effects for y in causes if y.is_effect_of(x)]
print("cause-attachments descending from an effect-attachment:", violations or "none")
""")

# ===========================================================================
md("""
## 4. The ground-truth world

The world is a constructed artifact that shifts with the causal graph: one joint
assignment drawn by ancestral sampling. **Revealing an observation draws from
it.** It lives in each node's `metadata`, and it is the one thing in the document
that must never reach the judge.
""")

py("""
for v in g.variables:
    if isinstance(v, pf.Evidence):
        continue
    q = v.metadata["implicit_prior"]
    mark = "  <- the hypothesis" if v is g.hypothesis else ""
    print(f"{v.name:10} cluster={v.metadata['cluster']:8} implicit_prior={q}{mark}")
""")

md("""
Implicit priors are **written explicitly**, never left to the reveal game's 0.5
default — absent is indistinguishable from correct today and becomes a silent bug
the day we go context-dependent. They are `0.5` everywhere, **`0` on gate
sources** (an unmentioned gate should not fire), and **absent on virtual
evidence**, where `q` has no referent: such a node is never a parent and never
independently revealed.
""")

py("""
def gates_of(graph):
    "Every (gated node, Gate) pair. A Gate names the EDGE it modulates."
    return [(v, gate) for v in graph.variables
            for gate in (getattr(v.cpd, "gates", ()) or ()) if v.parents]

for child, gate in gates_of(g):
    source = gate.source
    print(f"{source.name} gates the {gate.modulates.name} -> {child.name} edge")
    print(f"    cluster {source.metadata['cluster']}, "
          f"q = {source.metadata['implicit_prior']}, "
          f"weight when gated {gate.weight_when_gated:+.2f} bits")
""")

md("""
### The edge a gate is forced to have

Alex's design is that a gate **targets an edge** and is *not* an ordinary
cause, so it should have no causal edge of its own into the node it gates. The
library will not allow that, and it is right not to: if `U` modulates the
`A -> B` edge then `P(B | A, U)` genuinely depends on `U`, so `U` has to be a
parent of `B` in the network. The dependency cannot exist without the edge.

    IndependentEvidence(..., gates=[Gate(U, modulates=A)])   without a U -> B edge
      -> ValueError: the IndependentEvidence for 'B' is over [A, U]
         but its inputs are [A]; not an input: ['U']

So the edge is emitted, and in `edges` it looks like any other cause. **What
identifies a gate is that it appears as a `gates[].source` — that alone.**

Do not add "and carries weight 0.0". An ordinary cause may honestly have a zero
weight, so the conjunction matches things that are not gates. The weight
answers a *drawing* question, namely whether the node is also a direct cause and so
needs its own arrow, which is what the renderer uses it for. It cannot answer an
identity question.
""")

py("""
import json

doc = json.loads(g.to_json())
for entry in doc["cpds"]:
    gates = entry["cpd"].get("gates")
    if not gates:
        continue
    for gate in gates:
        print(f"node {entry['variable']}: {gate['source']} appears as a gate "
              f"source -> a gate of the {gate['modulates']} edge")
""")

# ===========================================================================
md("""
## 4.6 Seeing a gate's component, and gates nesting

A gate's component lives **inside** its structure's size budget, and a gate may be
rolled on an edge *inside* another gate's component, which is how `"0.0.0"` and
deeper arise. Both are easy to miss in a picture, for two separate reasons:

1. **`render` does not know about clusters at all.** It groups nodes by
   *structure*, derived from the topology, and deliberately never reads a cluster
   tag out of metadata (`viz.py:509`). So a gate's component is drawn, but nothing
   marks it as one.
2. **A structure needs room.** With `n + m` reserved for the root cluster, a
   structure of size 5 has almost nothing left to grow a component with. Measured
   over 400 graphs at sizes 5/4/3, a sub-component of two or more nodes appeared
   7% of the time and **nesting never did**. At size 16–20 both are common.

The cell below rings each node in its cluster's colour, which is the honest way to
show it: the layout scatters a cluster's members, so a bounding box would sweep in
nodes that are not members and claim a grouping the drawing does not have.
""")

py("""
from matplotlib.patches import FancyBboxPatch
from probability_flow import viz

def show_clusters(graph, style=None, title=None):
    "Render `graph`, then ring each node in the colour of its cluster."
    style = style or viz.Style(fontsize=9)
    axis = graph.render(style=style, hypothesis="thick", title=title)
    _scene, box, pos, *_ = viz.layout(graph, None, {}, style)

    tag = {v: v.metadata["cluster"] for v in graph.variables
           if not isinstance(v, pf.Evidence)}
    subs = sorted({t for t in tag.values() if "." in t}, key=lambda s: s.count("."))
    tint = ["#2f6f4e", "#8c5a2b", "#7a3b6e", "#2b5c8c"]

    for i, name in enumerate(subs):
        colour = tint[i % len(tint)]
        for v in (v for v, t in tag.items() if t == name):
            w, h = box[id(v)][0], box[id(v)][1]
            x, y = pos[id(v)]
            axis.add_patch(FancyBboxPatch(
                (x - w / 2 - 0.07, y - h / 2 - 0.07), w + 0.14, h + 0.14,
                boxstyle="round,pad=0.02,rounding_size=0.14", facecolor="none",
                edgecolor=colour, linewidth=2.2, linestyle=(0, (4, 2)), zorder=5))

    x0, _x1 = axis.get_xlim()
    _y0, y1 = axis.get_ylim()
    rows = ["cluster 0 — the structure's root (no ring)"]
    rows += [f"cluster {n} — {sum(1 for t in tag.values() if t == n)} nodes, "
             f"nested {n.count('.')} deep" for n in subs]
    for j, text in enumerate(rows):
        axis.text(x0 + 0.12, y1 - 0.55 - 0.34 * j, text, fontsize=10,
                  color="#55606a" if j == 0 else tint[(j - 1) % len(tint)],
                  va="top", ha="left", fontweight="bold" if j else "normal", zorder=6)
    return axis

show_clusters(g, title=f"seed {SEED} — rings mark a gate's component")
""")

md("""
Whether a given seed nests is luck, so this hunts for one that does. The chain to
look for is a gate whose own edge is gated by a gate in a deeper cluster.
""")

py("""
deep = None
for probe in range(300):
    candidate = generate(SPEC, seed=probe)
    tags = [v.metadata["cluster"] for v in candidate.variables
            if not isinstance(v, pf.Evidence)]
    if max(t.count(".") for t in tags) >= 2:
        deep = (probe, candidate)
        break

if deep is None:
    print("no nesting in 300 seeds — raise gate_prob or a structure's size")
else:
    probe, candidate = deep
    tag = {v: v.metadata["cluster"] for v in candidate.variables
           if not isinstance(v, pf.Evidence)}
    for v in candidate.variables:
        for gate in (getattr(v.cpd, "gates", ()) or ()) if v.parents else ():
            print(f"{gate.source.name:8} [{tag[gate.source]:9}] gates the "
                  f"{gate.modulates.name} -> {v.name} edge, which lies in [{tag[v]}]")
    show_clusters(candidate, title=f"seed {probe} — gates nesting")
""")

# ===========================================================================
md("""
## 4.5 Cluster tags — independence you can read off the node

Every node carries a **cluster-membership tag** in its metadata, so a consumer can
read independence straight off it rather than recomputing it from the topology.

The scheme is dotted numeric. Structure 0's nodes all tag `"0"`; a gate
component inside it tags `"0.0"`, the next `"0.1"`, one nested deeper `"0.1.0"`.
`H` belongs to no structure and tags `"H"`. A virtual-evidence node carries its
subject's tag, since the two are revealed together — unlike `implicit_prior`,
which such a node deliberately does not carry at all.

Two rules, and the second is the load-bearing one:

- `share_prob` may only draw its far end from a node carrying the **same** tag.
- **A gate component is CLOSED.** Nothing outside it connects in, and any
  parents or children added to it later inherit its tag and connect only among
  themselves.

Closure is what makes a gate's subgraph disjoint from the thing it
undercuts.
""")

py("""
from collections import defaultdict

members = defaultdict(list)
for v in g.variables:
    if not isinstance(v, pf.Evidence):      # its observation carries the same tag
        members[v.metadata["cluster"]].append(v.name)

for tag in sorted(members):
    kind = ("the hypothesis" if tag == "H"
            else "gate component" if "." in tag else "structure")
    print(f"{tag:8} {kind:22} {sorted(members[tag])}")

# the invariant: no edge joins two different root clusters
root = lambda v: v.metadata["cluster"].split(".")[0]
crossing = [(e.source.name, e.target.name) for e in g.edges()
            if "H" not in (e.source.metadata["cluster"], e.target.metadata["cluster"])
            and root(e.source) != root(e.target)]
print()
print("edges between different root clusters (must be none):", crossing or "none")
""")

# ===========================================================================
md("""
## 5. The observations

Every node carries virtual evidence **except H** — it is what we infer. Each
observation was drawn from the world, so it agrees with the truth only as often as
its two numbers say it should.

`p_if` and `p_if_not` are `P(observation positive | node true / false)`. Their
ratio is a genuine likelihood ratio, because the node has exactly one parent.
**It may be below 1**, which means observing it *lowers* its parent — a benchmark
where every observation confirms its parent is easier than real argument.
""")

py("""
rows = []
for v in g.variables:
    if not isinstance(v, pf.Evidence):
        continue
    rows.append((v.about.name, v.p_if, v.p_if_not, v.likelihood_ratio, v.observed))

print(f"{'node':10} {'p_if':>6} {'p_if_not':>9} {'LR':>8} {'observed':>9}")
for name, p1, p0, lr, obs in rows:
    print(f"{name:10} {p1:6.3f} {p0:9.3f} {lr:8.2f} {str(obs):>9}")
""")

# ===========================================================================
md("""
## 6. The answer

`A` is the posterior on the **whole** graph given every observation — the thing a
perfect judge would believe. The reveal game's `B` is the same quantity on the
revealed subgraph, and the gap between them is what the benchmark measures.
""")

py("""
A = g.hypothesis.posterior().p_true
print(f"A = P(H | every observation) = {A:.4f}")
""")

md("""
How much does each observation actually move H? Drop one at a time and see. This
is also the quickest way to spot a node whose evidence is doing nothing.
""")

md("""
Note the mechanism: an observation already **stands on the node**, so passing a
smaller dict to `posterior()` does not remove it — you have to `observe(None)`
("nobody looked") and put it back. Passing a subset silently gives you `A` every
time, which looks like evidence that does nothing.
""")

py("""
observations = [v for v in g.variables if isinstance(v, pf.Evidence) and v.is_observed]

print(f"{'held out':12} {'P(H) without it':>16} {'shift':>9}")
for held in observations:
    kept = held.observed
    held.observe(None)                       # nobody looked
    without = g.hypothesis.posterior().p_true
    held.observe(kept)                       # put it back
    print(f"{held.about.name:12} {without:16.4f} {A - without:+9.4f}")

print()
print(f"restored: A is {g.hypothesis.posterior().p_true:.4f} again")
""")

# ===========================================================================
md("""
## 7. The checks

`check_reveal_legal` runs on every generated graph already — this is just showing
you what it enforces. Every clause is something the generator satisfies by
construction, so a failure here is a generator bug and not a bad draw.
""")

py("""
check_reveal_legal(g)
print("reveal-legal: hypothesis set, everything reachable from H, no table CPD")
print("with parents (bar virtual evidence), all binary, virtual evidence on every")
print("node but H, implicit priors written, acyclic.")
""")

md("""
### The ground-truth world is not in the document

Generation samples a **world** — one joint assignment over every node — and each
observation is drawn *from* it, which is what makes an observation a reading of
something rather than a free-floating number. `p_if` is used when the node is
true and `p_if_not` when it is false, so an instrument is wrong exactly as often
as its two numbers say.

That world is **not written into the document** (Alex, 2026-10-12). It used to sit
in each node's `metadata`, where it survived only because the reveal game strips
metadata when it builds the revealed subgraph — one undocumented line in another
repo standing between the answer and the judge. Nothing downstream ever read it,
so it was carrying that risk for no reader.

It stays recoverable by anyone holding the spec and the seed, since generation is
pure and seeded. `leaks_ground_truth` is kept as the regression guard — it answers
"did anyone put it back", which would otherwise be silent, because a document
carrying the world still validates and still infers correctly.
""")

py("""
import json

doc = json.loads(g.to_json())
print("variables carrying the world:", leaks_ground_truth(doc) or "NONE")
print("what a node's metadata holds now:",
      [v.get("metadata") for v in doc["variables"] if v.get("metadata")][0])

try:
    from debate_pipeline.causal_environment import CausalEnvironment
    env = CausalEnvironment(doc)
    env.reset()
    print("A, via the reveal game:", round(env.true_posterior, 4))
except ImportError:
    print("(debate-pipeline not importable here; skipping the reveal-game check)")
""")

# ===========================================================================
md("""
## 8. Things to try

Change one knob, keep the seed, and look at what moved.

**`anchor_rule` is the shape dial.** Measured over 400 samples at size 32, where
*span* is the undirected diameter (a chain of size n has `span/size -> 1.0`, a
star has span 2):

| rule | span | span/size | max degree |
|---|---|---|---|
| `uniform` | 9.66 | 0.30 | 5.8 |
| `recent` | 18.22 | 0.57 | 3.8 |
| `degree` | 8.34 | 0.26 | 8.2 |

So `uniform` gives bushes, `recent` gives long thin arguments, and `degree` gives
hubs.
""")

py("""
for rule in ("uniform", "recent", "degree"):
    variant = generate(GraphSpec(**{**SPEC.__dict__, "anchor_rule": rule}), seed=SEED)
    depth = max(len(v.parents) for v in variant.variables)
    print(f"{rule:9} nodes={len(variant.variables):3} edges={len(variant.edges()):3} "
          f"max fan-in={depth}  A={variant.hypothesis.posterior().p_true:.4f}")
""")

md("""
**A batch**, which is what the benchmark is cut from. `generate_batch` collects
failures rather than dying on one.
""")

py("""
batch = generate_batch(SPEC, n=25)
posteriors = sorted(round(item.hypothesis.posterior().p_true, 3) for item in batch)
print(f"{len(batch)} items")
print("A across the batch:", posteriors)
""")

md("""
**Worth checking by hand**, since these are the invariants that matter:

- raise `share_prob` and watch cycles appear inside a structure — it is the only
  thing that makes them, and it never merges anything
- set `p_attack=0.0` and confirm no weight goes negative
- set `n=0` or `m=0` on every structure and confirm H stops being in a loop
- set `conjunction_prob=1.0` and watch every multi-parent node become `noisy.And`
- raise `gate_prob` and watch gate components appear, each with
  its own dotted tag
""")

# ===========================================================================

nb = {
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(True)}
        if kind == "md" else
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": src.splitlines(True)}
        for kind, src in CELLS
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = pathlib.Path(__file__).parent / "generation.ipynb"
out.write_text(json.dumps(nb, indent=1) + "\n")
code = sum(1 for k, _ in CELLS if k == "py")
print(f"wrote {out}: {len(CELLS)} cells ({code} code, {len(CELLS) - code} markdown)")
