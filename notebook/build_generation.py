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
from probability_flow.generate import (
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
        StructureSpec(n=1, m=1, size=5),   # loopy: causes H and is caused by it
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
    gate_prob=0.35,          # a co-parent modulates another parent's edge
                             # the remainder is IndependentEvidence

    # --- numbers ------------------------------------------------------------
    prior_range=(0.1, 0.6),
    baseline_range=(0.02, 0.3),
    weight_bits_range=(0.5, 4.0),   # magnitude of an edge weight, in BITS
    p_attack=0.25,                  # P(a weight is negative, i.e. an attack)
    activation_range=(0.6, 0.95),
    leak_range=(0.01, 0.1),

    # --- virtual evidence ---------------------------------------------------
    evidence_fpr_range=(0.02, 0.35),   # P(observation positive | node false)
    evidence_bits_range=(0.5, 4.0),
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
`render` lays out badly on a graph this size (issue #11). On a graph with several
structures the branches can also overlap in the space they are drawn in, so lines
that belong to different structures may appear to meet when they do not.

Treat the picture as a way to see the shape, and the edge listing in the next
section as the thing to check a structure count against.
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
    truth = v.metadata["ground_truth"]
    q = v.metadata["implicit_prior"]
    mark = "  <- the hypothesis" if v is g.hypothesis else ""
    print(f"{v.name:10} ground_truth={str(truth):5} implicit_prior={q}{mark}")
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
    return [(v, gate) for v in graph.variables
            for gate in (getattr(v.cpd, "gates", ()) or ())]

def show_gates(graph, label):
    found = gates_of(graph)
    sources = {v.name for v in graph.variables
               if not isinstance(v, pf.Evidence)
               and graph is not None
               and v.metadata.get("implicit_prior") == 0.0}
    print(f"{label}: {len(found)} gate(s); sources at q=0: {sources or 'none'}")
    for child, gate in found:
        print(f"    on {child.name}: {gate}")

show_gates(g, f"seed {SEED}")

# A gate needs a node with two parents that also drew IndependentEvidence, so
# whether one appears is seed-dependent. Find a seed that has one.
if not gates_of(g):
    for probe in range(1, 40):
        other = generate(SPEC, seed=probe)
        if gates_of(other):
            show_gates(other, f"seed {probe}")
            break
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
    truth = v.about.metadata["ground_truth"]
    rows.append((v.about.name, v.p_if, v.p_if_not, v.likelihood_ratio,
                 truth, v.observed))

print(f"{'node':10} {'p_if':>6} {'p_if_not':>9} {'LR':>8}  {'truth':>6} {'observed':>9}")
for name, p1, p0, lr, truth, obs in rows:
    flag = "" if (lr > 1) == (obs == truth) else "   <- misleading here"
    print(f"{name:10} {p1:6.3f} {p0:9.3f} {lr:8.2f}  {str(truth):>6} {str(obs):>9}{flag}")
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
print(f"ground truth for H          = {g.hypothesis.metadata['ground_truth']}")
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
And the leak test. The world lives in node metadata, and the reveal game strips
metadata when it builds the revealed subgraph — so it does not reach the judge.
That strip is one line in another repo and nothing documents it as load-bearing.
**This is the test that fires the day it changes.**
""")

py("""
import json

doc = json.loads(g.to_json())
print("variables carrying the world in the full document:",
      len(leaks_ground_truth(doc)))

try:
    from debate_pipeline.causal_environment import CausalEnvironment
    env = CausalEnvironment(doc)
    env.reset()
    revealed = [env._project_variable(v, set(env.revealed)) for v in doc["variables"]]
    survived = leaks_ground_truth({"variables": revealed})
    print("carrying it into the revealed subgraph:", survived or "NONE")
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
- raise `gate_prob` with structures big enough to give nodes two parents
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
